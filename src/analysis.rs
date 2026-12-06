//! Analysis thread: drains the capture ring buffer and maintains shared history that views read.
//!
//! - Block summaries (min/max/sum of squares for L, R, mid per 32 samples): waveform, meters.
//! - Raw stereo sample history (a few seconds): spectrum, spectrogram, scope, vectorscope.
//! - EBU R128 loudness (momentary/short-term/integrated/LRA/true peak) with a history: loudness view.
//!
//! Views do their own per-view processing (FFT sizes, ballistics, …) on top of this. Work that
//! must see every sample (loudness integration) or is heavy (later: pitch, beats, ML) lives here.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender, unbounded};
use ebur128::{EbuR128, Mode};
use parking_lot::Mutex;

/// Samples per summary block. 32 samples is about 0.67 ms at 48 kHz.
pub const BLOCK: usize = 32;
/// How much block history to keep.
pub const HISTORY_SECS: f64 = 65.0;
/// Raw sample history length in frames (power of two). About 22 s at 48 kHz (room for
/// Deep mode's delay plus analysis windows).
pub const RAW_FRAMES: usize = 1 << 20;
/// Loudness values are published at this rate (Hz), and the history is kept at this resolution.
pub const LOUDNESS_RATE: f64 = 10.0;
/// One hour of loudness history.
const LOUDNESS_HISTORY: usize = 36_000;

pub const CH_L: usize = 0;
pub const CH_R: usize = 1;
pub const CH_MID: usize = 2;

/// LUFS value used for "no signal" (EBU R128 gates everything below -70 LUFS).
pub const LUFS_FLOOR: f32 = -70.0;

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

#[derive(Clone, Debug)]
pub struct Loudness {
    /// LUFS (EBU R128), clamped to `LUFS_FLOOR`.
    pub momentary: f32,
    pub short_term: f32,
    pub integrated: f32,
    /// Loudness range, LU.
    pub range: f32,
    /// True peak over the last publish interval, dBTP, per channel.
    pub true_peak_now: [f32; 2],
    /// Highest true peak since the last reset, dBTP.
    pub true_peak_max: [f32; 2],
    /// (momentary, short-term) at `LOUDNESS_RATE` Hz, newest last.
    pub history: VecDeque<(f32, f32)>,
    /// Increments on every reset (manual or automatic).
    pub resets: u64,
    /// Seconds since the last reset.
    pub since_reset: f64,
}

impl Default for Loudness {
    fn default() -> Self {
        Loudness {
            momentary: LUFS_FLOOR,
            short_term: LUFS_FLOOR,
            integrated: LUFS_FLOOR,
            range: 0.0,
            true_peak_now: [-120.0; 2],
            true_peak_max: [-120.0; 2],
            history: VecDeque::new(),
            resets: 0,
            since_reset: 0.0,
        }
    }
}

impl Loudness {
    /// Copy of the current values without the (large) history.
    pub fn clone_summary(&self) -> Loudness {
        Loudness {
            momentary: self.momentary,
            short_term: self.short_term,
            integrated: self.integrated,
            range: self.range,
            true_peak_now: self.true_peak_now,
            true_peak_max: self.true_peak_max,
            history: VecDeque::new(),
            resets: self.resets,
            since_reset: self.since_reset,
        }
    }
}

/// Requests from views to the analysis thread.
#[derive(Clone, Debug, Default)]
pub struct LoudnessControl {
    pub reset_requested: bool,
    /// Reset integrated loudness after this much silence (seconds), e.g. between songs. 0 = never.
    pub auto_reset_silence_secs: f32,
}

/// Settings for the global loudness-based auto gain (written by the app from config).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AutoGainConfig {
    /// Songs at this loudness get 0 dB; louder songs are turned down, quieter ones up.
    pub target_lufs: f32,
    /// How quickly the gain moves (seconds).
    pub speed_secs: f32,
    /// Largest boost or cut (dB).
    pub max_db: f32,
    /// Follow short-term loudness (last 3 s) instead of the whole song so far.
    pub follow_short_term: bool,
}

impl Default for AutoGainConfig {
    fn default() -> Self {
        AutoGainConfig { target_lufs: -14.0, speed_secs: 2.0, max_db: 18.0, follow_short_term: false }
    }
}

pub struct AnalysisShared {
    /// Current global auto gain in dB (see `AutoGainConfig`).
    pub auto_gain_db: f32,
    /// Deep mode: how far behind the newest audio the listener is. Views show "now" =
    /// newest − delay, so they line up with what's heard.
    pub delay_frames: u64,
    pub auto_gain_cfg: AutoGainConfig,
    pub rate: u32,
    /// Total number of blocks ever pushed (absolute index of the next block).
    pub total: u64,
    /// Total number of raw frames ever pushed.
    pub frames: u64,
    /// Bumped when history is reset (e.g. sample-rate change), so views can drop cached state.
    pub generation: u64,
    pub loudness: Loudness,
    pub loudness_ctl: LoudnessControl,
    /// Onsets, drums, tempo, chroma, key, pitch.
    pub music: crate::music::MusicShared,
    /// Set by the now-playing watcher when the song changes; handled by the analysis thread.
    pub track_change: Option<crate::nowplaying::Track>,
    /// Deep mode model results (stems, vocal pitch, notes, beats).
    pub deep: crate::ml::DeepShared,
    /// Deep mode: the stem to hear instead of the mix (set by the Stems view; the app passes
    /// it on to the audio routing).
    pub hear: Option<usize>,
    /// File / Study: a view asks the app to play from this file frame (e.g. a chart click).
    pub seek_request: Option<u64>,
    /// Deep mode: captured audio is forwarded to the model worker through this.
    pub ml_tx: Option<crossbeam_channel::Sender<(u64, Vec<[f32; 2]>)>>,
    /// Remembered loudness of the current song (from the track cache), used by auto gain
    /// until enough of the song has been measured.
    pub lufs_hint: Option<f32>,
    ring: Vec<Block>,
    raw: Vec<[f32; 2]>,
}

impl AnalysisShared {
    pub fn new() -> Self {
        AnalysisShared {
            auto_gain_db: 0.0,
            delay_frames: 0,
            auto_gain_cfg: AutoGainConfig::default(),
            rate: 0,
            total: 0,
            frames: 0,
            generation: 0,
            loudness: Loudness::default(),
            loudness_ctl: LoudnessControl::default(),
            music: Default::default(),
            track_change: None,
            deep: Default::default(),
            hear: None,
            seek_request: None,
            ml_tx: None,
            lufs_hint: None,
            ring: Vec::new(),
            raw: vec![[0.0; 2]; RAW_FRAMES],
        }
    }

    /// Whether Deep mode's (or file mode's) model results cover frame `f`.
    pub fn deep_at(&self, f: u64) -> bool {
        (self.delay_frames > 0 || self.deep.file.is_some()) && self.deep.covers(f)
    }

    /// The frame being heard right now (newest frame, minus Deep mode's delay).
    pub fn now_frame(&self) -> u64 {
        self.frames.saturating_sub(self.delay_frames)
    }

    /// The block being heard right now.
    pub fn now_block(&self) -> u64 {
        self.total.saturating_sub(self.delay_frames / BLOCK as u64)
    }

    /// The music analysis hop being heard right now (fractional).
    pub fn now_hop(&self) -> f64 {
        self.music.now_hops(self.now_frame())
    }

    /// Loudness history entries up to now (skipping ones that are still "in the future").
    pub fn loudness_history_now(&self) -> impl Iterator<Item = &(f32, f32)> {
        let lag = (self.delay_frames as f64 / self.rate.max(1) as f64 * LOUDNESS_RATE) as usize;
        let h = &self.loudness.history;
        h.iter().take(h.len().saturating_sub(lag))
    }

    /// Like `copy_frames`, but from a Deep mode stem when `stem` is given and stems cover the
    /// range (falls back to the mix otherwise).
    pub fn copy_frames_from(&self, stem: Option<usize>, from: u64, to: u64, out: &mut Vec<[f32; 2]>) -> u64 {
        match stem {
            Some(s) if self.deep.covers(to.saturating_sub(1)) => {
                let from = from.max(self.oldest_frame());
                self.deep.copy_stem(s, from, to, out);
                from
            }
            _ => self.copy_frames(from, to, out),
        }
    }

    /// `copy_recent` from a stem (see `copy_frames_from`).
    pub fn copy_recent_from(&self, stem: Option<usize>, n: usize, out: &mut Vec<[f32; 2]>) -> u64 {
        let now = self.now_frame();
        self.copy_frames_from(stem, now.saturating_sub(n as u64), now, out)
    }

    /// Append the `n` frames ending at now to `out`. Returns the index of the first frame copied.
    pub fn copy_recent(&self, n: usize, out: &mut Vec<[f32; 2]>) -> u64 {
        let now = self.now_frame();
        self.copy_frames(now.saturating_sub(n as u64), now, out)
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

    /// Oldest raw frame index still in history.
    pub fn oldest_frame(&self) -> u64 {
        self.frames.saturating_sub(RAW_FRAMES as u64)
    }

    /// Append raw frames `[from, to)` (clamped to what's available) to `out`.
    /// Returns the index of the first frame actually copied.
    pub fn copy_frames(&self, from: u64, to: u64, out: &mut Vec<[f32; 2]>) -> u64 {
        let from = from.max(self.oldest_frame());
        let to = to.min(self.frames).max(from);
        let mask = RAW_FRAMES as u64 - 1;
        let (a, b) = ((from & mask) as usize, (to & mask) as usize);
        if to - from == 0 {
            return from;
        }
        if a < b {
            out.extend_from_slice(&self.raw[a..b]);
        } else {
            out.extend_from_slice(&self.raw[a..]);
            out.extend_from_slice(&self.raw[..b]);
        }
        from
    }


    fn reset(&mut self, rate: u32) {
        let cap = ((rate as f64 / BLOCK as f64) * HISTORY_SECS).ceil() as usize;
        self.rate = rate;
        self.total = 0;
        self.frames = 0;
        self.generation += 1;
        self.ring = vec![Block::EMPTY; cap.max(1)];
        self.raw.iter_mut().for_each(|f| *f = [0.0; 2]);
        self.loudness = Loudness::default();
    }

    /// File mode: empty history that continues at file frame `frame` (a multiple of BLOCK).
    fn reset_at(&mut self, rate: u32, frame: u64) {
        self.reset(rate);
        self.frames = frame;
        self.total = frame / BLOCK as u64;
    }

    fn push_block(&mut self, b: Block) {
        let len = self.ring.len() as u64;
        self.ring[(self.total % len) as usize] = b;
        self.total += 1;
    }

    fn push_frames(&mut self, frames: &[[f32; 2]]) {
        let mask = RAW_FRAMES as u64 - 1;
        for f in frames {
            self.raw[(self.frames & mask) as usize] = *f;
            self.frames += 1;
        }
    }
}

pub enum AnalysisMsg {
    /// A new capture stream. `base` is set to the analysis frame index of the stream's first
    /// frame once it arrives (lets Deep mode line its delay line up with analysis results).
    /// `file`: file mode playback starting at that file position.
    NewStream { consumer: rtrb::Consumer<f32>, rate: Arc<AtomicU32>, base: Arc<std::sync::atomic::AtomicU64>, file: Option<FileStart> },
    Quit,
}

/// File mode: a playback stream starts at `start` (a file frame) of `track`.
pub struct FileStart {
    pub track: Arc<crate::filemode::FileTrack>,
    pub start: u64,
}

/// File mode: history rebuilt from the file before the playback position after a seek.
const PREROLL_SECS: f64 = 8.0;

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

fn db(x: f64) -> f32 {
    (20.0 * x.max(1e-6).log10()) as f32
}

fn lufs(v: Result<f64, ebur128::Error>) -> f32 {
    v.ok().filter(|x| x.is_finite()).map_or(LUFS_FLOOR, |x| (x as f32).max(LUFS_FLOOR))
}

/// Loudness measurement state, owned by the analysis thread.
struct LoudnessMeter {
    ebu: EbuR128,
    rate: u32,
    frames_since_publish: usize,
    tp_window: [f64; 2],
    silent_secs: f64,
}

impl LoudnessMeter {
    fn new(rate: u32) -> Option<Self> {
        let mode = Mode::I | Mode::LRA | Mode::TRUE_PEAK | Mode::HISTOGRAM;
        EbuR128::new(2, rate, mode)
            .map_err(|e| log::warn!("loudness meter unavailable: {e:?}"))
            .ok()
            .map(|ebu| LoudnessMeter { ebu, rate, frames_since_publish: 0, tp_window: [0.0; 2], silent_secs: 0.0 })
    }

    fn feed(&mut self, interleaved: &[f32], shared: &Mutex<AnalysisShared>) {
        if interleaved.is_empty() || self.ebu.add_frames_f32(interleaved).is_err() {
            return;
        }
        for (c, tp) in self.tp_window.iter_mut().enumerate() {
            *tp = tp.max(self.ebu.prev_true_peak(c as u32).unwrap_or(0.0));
        }
        self.frames_since_publish += interleaved.len() / 2;
        let interval = (self.rate as f64 / LOUDNESS_RATE) as usize;
        if self.frames_since_publish < interval {
            return;
        }
        let dt = self.frames_since_publish as f64 / self.rate as f64;
        self.frames_since_publish = 0;

        let momentary = lufs(self.ebu.loudness_momentary());
        let short_term = lufs(self.ebu.loudness_shortterm());
        let mut s = shared.lock();

        // Silence between tracks → start a fresh integrated measurement when audio resumes.
        let ctl = std::mem::take(&mut s.loudness_ctl.reset_requested);
        let auto = s.loudness_ctl.auto_reset_silence_secs as f64;
        if momentary <= LUFS_FLOOR + 0.5 {
            self.silent_secs += dt;
        } else {
            let was_silent_long = auto > 0.0 && self.silent_secs >= auto;
            self.silent_secs = 0.0;
            if was_silent_long {
                self.reset(&mut s.loudness);
            }
        }
        if ctl {
            self.reset(&mut s.loudness);
        }

        let l = &mut s.loudness;
        l.momentary = momentary;
        l.short_term = short_term;
        l.integrated = lufs(self.ebu.loudness_global());
        l.range = self.ebu.loudness_range().unwrap_or(0.0) as f32;
        l.since_reset += dt;
        for c in 0..2 {
            l.true_peak_now[c] = db(self.tp_window[c]);
            l.true_peak_max[c] = l.true_peak_max[c].max(l.true_peak_now[c]);
        }
        self.tp_window = [0.0; 2];
        if l.history.len() >= LOUDNESS_HISTORY {
            l.history.pop_front();
        }
        l.history.push_back((momentary, short_term));

        // Auto gain: per song (integrated, once there's enough of it) or following short-term.
        // Holds its value through silence so pauses don't pump the visuals up.
        let (integrated, since) = (l.integrated, l.since_reset);
        let cfg = s.auto_gain_cfg.clone();
        let early = since < 20.0 || integrated <= LUFS_FLOOR + 1.0;
        let basis = match (cfg.follow_short_term, early, s.lufs_hint) {
            (true, _, _) => short_term,
            (false, true, Some(hint)) => hint, // remembered from last time this song played
            (false, true, None) if since < 6.0 || integrated <= LUFS_FLOOR + 1.0 => short_term,
            _ => integrated,
        };
        if momentary > -50.0 && basis > LUFS_FLOOR + 1.0 {
            let want = (cfg.target_lufs - basis).clamp(-cfg.max_db, cfg.max_db);
            let k = 1.0 - (-(dt as f32) / cfg.speed_secs.max(0.1)).exp();
            s.auto_gain_db += (want - s.auto_gain_db) * k;
        }
    }

    fn reset(&mut self, l: &mut Loudness) {
        self.ebu.reset();
        l.integrated = LUFS_FLOOR;
        l.range = 0.0;
        l.true_peak_max = [-120.0; 2];
        l.resets += 1;
        l.since_reset = 0.0;
    }
}

/// Song changed: remember what we learned about the previous song, then start fresh (or from
/// what we remember about the new one).
fn on_track_change(
    shared: &Mutex<AnalysisShared>,
    cache: &mut crate::trackcache::TrackCache,
    previous: Option<&crate::nowplaying::Track>,
    next: &crate::nowplaying::Track,
    music: Option<&mut crate::music::MusicAnalyzer>,
) {
    let mut s = shared.lock();
    if let Some(prev) = previous {
        let l = &s.loudness;
        let t = &s.music.tempo;
        let stats = crate::trackcache::TrackStats {
            title: prev.title.clone(),
            artist: prev.artist.clone(),
            bpm: (t.locked && t.confidence > 0.25).then_some(t.bpm),
            tempo_confidence: t.confidence,
            key_tonic: s.music.key.filter(|k| k.confidence > 0.1).map(|k| k.tonic),
            key_minor: s.music.key.is_some_and(|k| k.minor),
            key_confidence: s.music.key.map_or(0.0, |k| k.confidence),
            lufs: (l.since_reset > 30.0 && l.integrated > LUFS_FLOOR + 1.0).then_some(l.integrated),
            listened_secs: l.since_reset as f32,
        };
        cache.record(&prev.id, stats);
        cache.save();
    }
    let seed = cache.get(&next.id).cloned();
    s.deep.tempo = Default::default();
    s.loudness_ctl.reset_requested = true;
    s.lufs_hint = seed.as_ref().and_then(|st| st.lufs);
    if let Some(lufs) = s.lufs_hint {
        let cfg = &s.auto_gain_cfg;
        s.auto_gain_db = (cfg.target_lufs - lufs).clamp(-cfg.max_db, cfg.max_db);
    }
    if let Some(m) = music {
        m.reset_song(&mut s.music, seed.as_ref());
    }
    if seed.is_some() {
        log::info!("remembered: {} — {:?}", next.title, seed);
    }
}

/// Everything that turns incoming frames into shared history and analysis.
struct Pipeline {
    acc: Accum,
    blocks: Vec<Block>,
    loud: Option<LoudnessMeter>,
    music: Option<crate::music::MusicAnalyzer>,
    /// File mode: drum hits from the file's drum stem.
    drums: Option<crate::music::MusicAnalyzer>,
    file: Option<Arc<crate::filemode::FileTrack>>,
    stream_base: Option<Arc<std::sync::atomic::AtomicU64>>,
}

impl Pipeline {
    /// Add frames to history and run the analyzers on them (`loudness`: also the loudness
    /// meter; off for file mode's rebuilt history, which was already measured).
    fn ingest(&mut self, shared: &Mutex<AnalysisShared>, frames: &[[f32; 2]], loudness: bool) {
        for f in frames {
            if let Some(block) = self.acc.add(f[0], f[1]) {
                self.blocks.push(block);
            }
        }
        let start = {
            let mut s = shared.lock();
            for b in self.blocks.drain(..) {
                s.push_block(b);
            }
            let start = s.frames;
            if let Some(b) = self.stream_base.take() {
                b.store(start, Ordering::Release);
            }
            s.push_frames(frames);
            if let Some(tx) = &s.ml_tx {
                let _ = tx.try_send((start, frames.to_vec()));
            }
            start
        };
        if loudness && let Some(l) = &mut self.loud {
            l.feed(frames.as_flattened(), shared);
        }
        if let Some(m) = &mut self.music {
            m.feed(frames, &mut |f: &mut dyn FnMut(&mut crate::music::MusicShared)| f(&mut shared.lock().music));
        }
        if let (Some(d), Some(t)) = (&mut self.drums, &self.file) {
            let drum: Vec<[f32; 2]> = (start..start + frames.len() as u64)
                .map(|f| {
                    let v = t.stem(crate::ml::STEM_DRUMS, f);
                    [v, v]
                })
                .collect();
            d.feed(&drum, &mut |f: &mut dyn FnMut(&mut crate::music::MusicShared)| f(&mut shared.lock().deep.drums));
        }
    }

    /// File mode: start over at `fs.start`, with the history just before it rebuilt from the
    /// file and the analyzers seeded with what's known about the whole song. The history is
    /// built aside and swapped in at once, so views jump straight to the new position instead
    /// of showing it fill up.
    fn start_file(&mut self, shared: &Mutex<AnalysisShared>, fs: FileStart, rate: u32) {
        let track = fs.track;
        let start = fs.start.min(track.len());
        let p0 = ((start as f64 - PREROLL_SECS * rate as f64).max(0.0) as u64) / BLOCK as u64 * BLOCK as u64;
        let staging = Mutex::new(AnalysisShared::new());
        {
            let mut st = staging.lock();
            st.reset_at(rate, p0);
            let s = shared.lock();
            st.music.notes_enabled = s.music.notes_enabled;
            st.music.key_override = s.music.key_override;
            st.music.drum_sensitivity = s.music.drum_sensitivity;
            st.music.kick_strictness = s.music.kick_strictness;
            drop(s);
            let st = &mut *st;
            let mut m = crate::music::MusicAnalyzer::new(rate, p0, &mut st.music);
            m.reset_song(&mut st.music, Some(&track.seed));
            self.music = Some(m);
            self.drums = Some(crate::music::MusicAnalyzer::new_drums_only(rate, p0, &mut st.deep.drums));
        }
        if self.loud.is_none() {
            self.loud = LoudnessMeter::new(rate);
        }
        self.acc = Accum::new();
        self.file = Some(track.clone());
        for chunk in track.audio[p0 as usize..start as usize].chunks(4096) {
            self.ingest(&staging, chunk, false);
        }
        let mut st = staging.into_inner();
        let mut s = shared.lock();
        if s.deep.file.as_ref().is_none_or(|t| !Arc::ptr_eq(t, &track)) {
            s.deep.load_file(track.clone());
            s.lufs_hint = track.seed.lufs;
            if let Some(lufs) = s.lufs_hint {
                let cfg = &s.auto_gain_cfg;
                s.auto_gain_db = (cfg.target_lufs - lufs).clamp(-cfg.max_db, cfg.max_db);
            }
        }
        s.rate = st.rate;
        s.total = st.total;
        s.frames = st.frames;
        s.generation += 1;
        std::mem::swap(&mut s.ring, &mut st.ring);
        std::mem::swap(&mut s.raw, &mut st.raw);
        std::mem::swap(&mut s.music, &mut st.music);
        std::mem::swap(&mut s.deep.drums, &mut st.deep.drums);
    }
}

fn run(rx: Receiver<AnalysisMsg>, shared: Arc<Mutex<AnalysisShared>>) {
    let mut input: Option<(rtrb::Consumer<f32>, Arc<AtomicU32>)> = None;
    let mut p = Pipeline { acc: Accum::new(), blocks: Vec::with_capacity(8192), loud: None, music: None, drums: None, file: None, stream_base: None };
    let mut frames: Vec<[f32; 2]> = Vec::with_capacity(1 << 16);
    let mut carry: Option<f32> = None;
    let mut cache = crate::trackcache::TrackCache::load();
    let mut current_track: Option<crate::nowplaying::Track> = None;

    loop {
        while let Ok(msg) = rx.try_recv() {
            match msg {
                AnalysisMsg::NewStream { consumer, rate, base, file } => {
                    let r = rate.load(Ordering::Acquire);
                    input = Some((consumer, rate));
                    p.stream_base = Some(base);
                    p.acc = Accum::new();
                    carry = None;
                    match file {
                        Some(fs) => p.start_file(&shared, fs, r),
                        None => {
                            if p.file.take().is_some() {
                                // Leaving file mode: start fresh on the next audio.
                                p.drums = None;
                                let mut s = shared.lock();
                                s.rate = 0;
                                s.deep = Default::default();
                                s.lufs_hint = None;
                            }
                        }
                    }
                }
                AnalysisMsg::Quit => return,
            }
        }

        let change = shared.lock().track_change.take();
        if let Some(track) = change {
            on_track_change(&shared, &mut cache, current_track.as_ref(), &track, p.music.as_mut());
            current_track = Some(track);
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
                        p.acc = Accum::new();
                        p.loud = LoudnessMeter::new(rate);
                        p.music = Some(crate::music::MusicAnalyzer::new(rate, 0, &mut shared.lock().music));
                    }
                    let (a, b) = chunk.as_slices();
                    for &v in a.iter().chain(b.iter()) {
                        match carry.take() {
                            None => carry = Some(v),
                            Some(l) => frames.push([l, v]),
                        }
                    }
                    chunk.commit_all();
                    if !frames.is_empty() {
                        p.ingest(&shared, &frames, true);
                        frames.clear();
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_ring_wraps() {
        let mut s = AnalysisShared::new();
        s.reset(48_000);
        let n = RAW_FRAMES + 100;
        let frames: Vec<[f32; 2]> = (0..n).map(|i| [i as f32, 0.0]).collect();
        s.push_frames(&frames);
        let mut out = Vec::new();
        let first = s.copy_recent(10, &mut out);
        assert_eq!(first, n as u64 - 10);
        assert_eq!(out.iter().map(|f| f[0] as usize).collect::<Vec<_>>(), (n - 10..n).collect::<Vec<_>>());
        out.clear();
        // Asking for more than is kept clamps to the oldest available frame.
        let first = s.copy_frames(0, 5, &mut out);
        assert_eq!(first, s.oldest_frame());
        assert!(out.is_empty());
    }
}
