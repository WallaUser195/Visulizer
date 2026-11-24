//! Analysis thread: drains the capture ring buffer and maintains shared history that views read.
//!
//! Phase 0 keeps a history of per-block summaries (min/max/sum of squares for L, R, and mid).
//! Waveforms and meters are built from these, and each view applies its own time window and
//! ballistics. Later phases add FFT frames, pitch, onsets, etc. alongside.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender, unbounded};
use parking_lot::Mutex;

/// Samples per summary block. 32 samples is about 0.67 ms at 48 kHz.
pub const BLOCK: usize = 32;
/// How much history to keep.
pub const HISTORY_SECS: f64 = 65.0;

pub const CH_L: usize = 0;
pub const CH_R: usize = 1;
pub const CH_MID: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub sumsq: [f32; 3],
}

impl Block {
    const EMPTY: Block = Block { min: [f32::MAX; 3], max: [f32::MIN; 3], sumsq: [0.0; 3] };

    #[inline]
    pub fn peak(&self, ch: usize) -> f32 {
        self.max[ch].abs().max(self.min[ch].abs())
    }
}

pub struct AnalysisShared {
    pub rate: u32,
    /// Total number of blocks ever pushed (absolute index of the next block).
    pub total: u64,
    /// Bumped when history is reset (e.g. sample-rate change), so views can drop cached state.
    pub generation: u64,
    ring: Vec<Block>,
}

impl AnalysisShared {
    pub fn new() -> Self {
        AnalysisShared { rate: 0, total: 0, generation: 0, ring: Vec::new() }
    }

    pub fn blocks_per_sec(&self) -> f64 {
        self.rate as f64 / BLOCK as f64
    }

    /// Oldest block index still in history.
    pub fn oldest(&self) -> u64 {
        self.total.saturating_sub(self.ring.len() as u64)
    }

    /// Iterate blocks in `[from, to)`, clamped to what's available.
    pub fn range(&self, from: u64, to: u64) -> impl Iterator<Item = &Block> {
        let from = from.max(self.oldest());
        let to = to.min(self.total);
        let len = self.ring.len() as u64;
        (from..to.max(from)).map(move |i| &self.ring[(i % len) as usize])
    }

    fn reset(&mut self, rate: u32) {
        let cap = ((rate as f64 / BLOCK as f64) * HISTORY_SECS).ceil() as usize;
        self.rate = rate;
        self.total = 0;
        self.generation += 1;
        self.ring = vec![Block::EMPTY; cap.max(1)];
    }

    fn push(&mut self, b: Block) {
        let len = self.ring.len() as u64;
        self.ring[(self.total % len) as usize] = b;
        self.total += 1;
    }
}

pub enum AnalysisMsg {
    NewStream { consumer: rtrb::Consumer<f32>, rate: Arc<AtomicU32> },
    Quit,
}

pub struct Analysis {
    pub shared: Arc<Mutex<AnalysisShared>>,
    pub tx: Sender<AnalysisMsg>,
    thread: Option<JoinHandle<()>>,
}

impl Analysis {
    pub fn start() -> Self {
        let shared = Arc::new(Mutex::new(AnalysisShared::new()));
        let (tx, rx) = unbounded();
        let thread = {
            let shared = shared.clone();
            std::thread::Builder::new().name("analysis".into()).spawn(move || run(rx, shared)).expect("spawn analysis")
        };
        Analysis { shared, tx, thread: Some(thread) }
    }
}

impl Drop for Analysis {
    fn drop(&mut self) {
        let _ = self.tx.send(AnalysisMsg::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Accum {
    n: usize,
    b: Block,
}

impl Accum {
    fn new() -> Self {
        Accum { n: 0, b: Block::EMPTY }
    }

    #[inline]
    fn add(&mut self, l: f32, r: f32) -> Option<Block> {
        let m = 0.5 * (l + r);
        for (c, v) in [l, r, m].into_iter().enumerate() {
            self.b.min[c] = self.b.min[c].min(v);
            self.b.max[c] = self.b.max[c].max(v);
            self.b.sumsq[c] += v * v;
        }
        self.n += 1;
        if self.n == BLOCK {
            let out = self.b;
            *self = Accum::new();
            Some(out)
        } else {
            None
        }
    }
}

fn run(rx: Receiver<AnalysisMsg>, shared: Arc<Mutex<AnalysisShared>>) {
    let mut input: Option<(rtrb::Consumer<f32>, Arc<AtomicU32>)> = None;
    let mut acc = Accum::new();
    let mut pending: Vec<Block> = Vec::with_capacity(8192);
    let mut carry: Option<f32> = None;

    loop {
        while let Ok(msg) = rx.try_recv() {
            match msg {
                AnalysisMsg::NewStream { consumer, rate } => {
                    input = Some((consumer, rate));
                    acc = Accum::new();
                    carry = None;
                }
                AnalysisMsg::Quit => return,
            }
        }

        if let Some((consumer, rate)) = &mut input {
            let rate = rate.load(Ordering::Acquire);
            let n = consumer.slots();
            if n > 0
                && let Ok(chunk) = consumer.read_chunk(n)
            {
                if rate == 0 {
                    chunk.commit_all(); // format not negotiated yet; discard
                } else {
                    if shared.lock().rate != rate {
                        shared.lock().reset(rate);
                        acc = Accum::new();
                    }
                    let (a, b) = chunk.as_slices();
                    for &v in a.iter().chain(b.iter()) {
                        match carry.take() {
                            None => carry = Some(v),
                            Some(l) => {
                                if let Some(block) = acc.add(l, v) {
                                    pending.push(block);
                                }
                            }
                        }
                    }
                    chunk.commit_all();
                    if !pending.is_empty() {
                        let mut s = shared.lock();
                        for b in pending.drain(..) {
                            s.push(b);
                        }
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}
