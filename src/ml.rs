//! Deep mode's model worker: a Python process (ml/worker.py, in the venv at
//! ~/.local/share/visualizer/venv) that separates stems and runs the trained models. We feed it
//! the undelayed audio and store its results, labelled by absolute frame, for views to read at
//! "now" (the delayed position being heard).

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Sender, bounded};
use parking_lot::Mutex;

use crate::analysis::AnalysisShared;
use crate::music::{MusicAnalyzer, MusicShared};

const WORKER_SRC: &str = include_str!("../ml/worker.py");
// Stem order as sent by the worker: Demucs htdemucs gives drums, bass, other, vocals;
// htdemucs_6s adds guitar and piano after those (so the first four indices are shared).
pub const STEM_DRUMS: usize = 0;
pub const STEM_BASS: usize = 1;
pub const STEM_OTHER: usize = 2;
pub const STEM_VOCALS: usize = 3;
pub const STEM_GUITAR: usize = 4;
pub const STEM_PIANO: usize = 5;
pub const MAX_STEMS: usize = 6;
/// Separation models offered in settings: (Demucs name, label).
pub const MODELS: [(&str, &str); 2] = [
    ("htdemucs_6s", "6 stems (adds guitar, piano)"),
    ("htdemucs", "4 stems (lighter)"),
];
const STEM_RING: usize = 1 << 20; // ~22 s at 48 kHz
/// Frames per stem summary block (min/max), for drawing.
pub const STEM_BLOCK: u64 = 256;
const STEM_BLOCKS: usize = STEM_RING / STEM_BLOCK as usize;
const KEEP_FRAMES: u64 = 48_000 * 60;

#[derive(Clone, Copy, Debug)]
pub struct DeepNote {
    pub midi: i32,
    pub start: u64,
    pub end: u64,
    pub amp: f32,
    /// Which stem the note was found in (STEM_BASS, STEM_OTHER, STEM_VOCALS, STEM_GUITAR or
    /// STEM_PIANO).
    pub stem: usize,
}

/// Committed tempo from the beat model's output. The model sometimes switches between
/// counting quarter and eighth notes; downbeats (bar starts) are steadier, so the tempo comes
/// from bar length ÷ beats per bar, and a different tempo has to persist to take over.
#[derive(Clone, Debug, Default)]
pub struct DeepTempo {
    /// Beat period in frames (0 = not locked yet).
    pub period: f64,
    pub beats_per_bar: u32,
    pub locked: bool,
    candidate: f64,
    streak: u32,
}

impl DeepTempo {
    pub fn bpm(&self) -> f32 {
        if self.period > 0.0 { crate::music::snap_bpm((60.0 * crate::audio::DEEP_RATE as f64 / self.period) as f32) } else { 0.0 }
    }

    /// File mode: the tempo of the whole song at once (medians over every beat and bar, so a
    /// section where the model marks only every other bar can't pull it to half time).
    pub fn from_whole(beats: &[(u64, bool)]) -> DeepTempo {
        let median = |mut v: Vec<u64>| -> Option<f64> {
            if v.is_empty() {
                return None;
            }
            v.sort_unstable();
            Some(v[v.len() / 2] as f64)
        };
        let Some(ibi) = median(beats.windows(2).map(|w| w[1].0 - w[0].0).collect()) else { return DeepTempo::default() };
        let downs: Vec<u64> = beats.iter().filter(|b| b.1).map(|b| b.0).collect();
        let bar = median(downs.windows(2).map(|w| w[1] - w[0]).collect());
        let mut bpb = bar.map_or(4, |b| ((b / ibi).round() as u32).clamp(2, 8));
        if bpb == 8 {
            bpb = 4; // downbeats marked every other bar
        }
        let mut period = ibi;
        let rate = crate::audio::DEEP_RATE as f64;
        while 60.0 * rate / period > 180.0 {
            period *= 2.0;
        }
        while 60.0 * rate / period < 60.0 {
            period /= 2.0;
        }
        DeepTempo { period, beats_per_bar: bpb, locked: true, ..Default::default() }
    }

    fn update(&mut self, beats: &[(u64, bool)]) {
        let Some(&(newest, _)) = beats.last() else { return };
        let rate = crate::audio::DEEP_RATE as u64;
        let median = |mut v: Vec<u64>| -> Option<f64> {
            if v.is_empty() {
                return None;
            }
            v.sort_unstable();
            Some(v[v.len() / 2] as f64)
        };
        let recent: Vec<u64> = beats.iter().filter(|b| b.0 + 8 * rate >= newest).map(|b| b.0).collect();
        let Some(ibi) = median(recent.windows(2).map(|w| w[1] - w[0]).collect()) else { return };
        let downs: Vec<u64> = beats.iter().filter(|b| b.1 && b.0 + 16 * rate >= newest).map(|b| b.0).collect();
        let bar = median(downs.windows(2).map(|w| w[1] - w[0]).collect());
        // Candidate beat period: bar ÷ (committed) beats per bar when bars are known.
        let bpb = if self.locked && self.beats_per_bar > 0 {
            self.beats_per_bar
        } else {
            bar.map_or(4, |b| ((b / ibi).round() as u32).clamp(2, 8))
        };
        let mut period = bar.map_or(ibi, |b| b / bpb as f64);
        // Keep within 60–180 BPM: very fast readings are shown at half time.
        let rate_f = crate::audio::DEEP_RATE as f64;
        while 60.0 * rate_f / period > 180.0 {
            period *= 2.0;
        }
        while 60.0 * rate_f / period < 60.0 {
            period /= 2.0;
        }
        let near = |a: f64, b: f64, tol: f64| (a / b - 1.0).abs() < tol;
        if !self.locked {
            if self.candidate > 0.0 && near(period, self.candidate, 0.04) {
                self.streak += 1;
            } else {
                (self.candidate, self.streak) = (period, 1);
            }
            if self.streak >= 2 {
                (self.period, self.beats_per_bar, self.locked, self.streak) = (period, bpb, true, 0);
            }
        } else if near(period, self.period, 0.04) {
            self.period += (period - self.period) * 0.25;
            self.streak = 0;
        } else {
            // Half/double/triplet changes are usually the model wavering: need ~10 s of them.
            let ratio = period / self.period;
            let related = [2.0, 0.5, 1.5, 2.0 / 3.0, 3.0, 1.0 / 3.0].iter().any(|r| near(ratio, *r, 0.06));
            let needed = if related { 5 } else { 3 };
            if near(period, self.candidate, 0.04) {
                self.streak += 1;
            } else {
                (self.candidate, self.streak) = (period, 1);
            }
            if self.streak >= needed {
                self.period = period;
                self.beats_per_bar = bar.map_or(self.beats_per_bar, |b| ((b / period).round() as u32).clamp(2, 8));
                self.streak = 0;
            }
        }
    }
}

/// Results from the worker, by absolute frame.
#[derive(Default)]
pub struct DeepShared {
    pub running: bool,
    pub status: String,
    /// Model time per 2 s region (seconds).
    pub load: f32,
    /// How many stems the running model gives (4 or 6; see STEM_*).
    pub stem_count: usize,
    stems: Vec<[f32; MAX_STEMS]>,
    /// Per-block (min, max) of each stem, indexed by absolute frame / STEM_BLOCK.
    blocks: Vec<[[f32; 2]; MAX_STEMS]>,
    /// Stems are valid for frames `[stems_from, stems_end)`.
    pub stems_from: u64,
    pub stems_end: u64,
    /// Vocal pitch every 10 ms: (frame, f0 Hz or 0, confidence).
    pub vocals: VecDeque<(u64, f32, f32)>,
    /// Bass pitch every 10 ms (from the bass stem), same layout.
    pub bass: VecDeque<(u64, f32, f32)>,
    pub notes: Vec<DeepNote>,
    /// (frame, is downbeat)
    pub beats: Vec<(u64, bool)>,
    pub tempo: DeepTempo,
    /// Musical analysis (onsets, drum hits) of the drum stem alone.
    pub drums: MusicShared,
    /// File mode: results for the whole file (analysis frames = file frames).
    pub file: Option<Arc<crate::filemode::FileTrack>>,
    /// Study mode: beats and bars after the user's corrections (beats and tempo follow it).
    pub grid: Option<Arc<crate::study::Grid>>,
}

impl DeepShared {
    /// Whether results cover frame `f` (so views should use them).
    pub fn covers(&self, f: u64) -> bool {
        self.running && f >= self.stems_from && f < self.stems_end
    }


    /// File mode: take every result from an analyzed file. Frames are file positions.
    pub fn load_file(&mut self, track: Arc<crate::filemode::FileTrack>) {
        let tempo = DeepTempo::from_whole(&track.beats);
        *self = DeepShared {
            running: true,
            status: "File".into(),
            stem_count: track.stem_count,
            stems_from: 0,
            stems_end: track.len(),
            vocals: track.vocals.iter().copied().collect(),
            bass: track.bass.iter().copied().collect(),
            notes: track.notes.clone(),
            beats: track.beats.clone(),
            tempo,
            file: Some(track),
            ..Default::default()
        };
    }

    /// Study mode: use the corrected beat grid for beats, bars and tempo.
    pub fn apply_grid(&mut self, grid: Arc<crate::study::Grid>) {
        self.beats = grid.beats.iter().enumerate().map(|(i, &b)| (b, grid.is_downbeat(i))).collect();
        let bpm = grid.bpm();
        self.tempo = DeepTempo {
            period: if bpm > 0.0 { 60.0 * crate::audio::DEEP_RATE as f64 / bpm as f64 } else { 0.0 },
            beats_per_bar: grid.beats_per_bar,
            locked: bpm > 0.0,
            ..Default::default()
        };
        self.grid = Some(grid);
    }

    /// Append one stem's audio for frames `[from, to)` to `out` as stereo (zeros where missing).
    pub fn copy_stem(&self, stem: usize, from: u64, to: u64, out: &mut Vec<[f32; 2]>) {
        if let Some(t) = &self.file {
            out.extend((from..to).map(|f| {
                let v = t.stem(stem, f);
                [v, v]
            }));
            return;
        }
        out.extend((from..to).map(|f| {
            let v = if !self.stems.is_empty() && f >= self.stems_from && f < self.stems_end {
                self.stems[(f % STEM_RING as u64) as usize][stem]
            } else {
                0.0
            };
            [v, v]
        }));
    }

    /// (min, max) of a stem for the block containing frame `block * STEM_BLOCK`.
    pub fn stem_block(&self, stem: usize, block: u64) -> [f32; 2] {
        let f = block * STEM_BLOCK;
        if let Some(t) = &self.file {
            return t.stem_block(stem, block);
        }
        if self.blocks.is_empty() || f < self.stems_from || f >= self.stems_end {
            return [0.0; 2];
        }
        self.blocks[(block % STEM_BLOCKS as u64) as usize][stem]
    }

    /// `data` holds `count` stems of `frames` samples each, in STEM_* order.
    fn put_stems(&mut self, start: u64, frames: usize, count: usize, data: &[f32]) {
        let count = count.min(MAX_STEMS);
        self.stem_count = count;
        if self.stems.is_empty() {
            self.stems = vec![[0.0; MAX_STEMS]; STEM_RING];
            self.blocks = vec![[[0.0; 2]; MAX_STEMS]; STEM_BLOCKS];
        }
        if start != self.stems_end || self.stems_end == 0 {
            self.stems_from = start;
        }
        for i in 0..frames {
            let f = start + i as u64;
            let mut v = [0.0; MAX_STEMS];
            for (s, x) in v.iter_mut().enumerate().take(count) {
                *x = data[s * frames + i];
            }
            self.stems[(f % STEM_RING as u64) as usize] = v;
            let b = &mut self.blocks[((f / STEM_BLOCK) % STEM_BLOCKS as u64) as usize];
            for s in 0..MAX_STEMS {
                if f % STEM_BLOCK == 0 {
                    b[s] = [v[s], v[s]];
                } else {
                    b[s] = [b[s][0].min(v[s]), b[s][1].max(v[s])];
                }
            }
        }
        self.stems_end = start + frames as u64;
        self.stems_from = self.stems_from.max(self.stems_end.saturating_sub(STEM_RING as u64));
    }
}

pub fn data_dir() -> PathBuf {
    dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("visualizer")
}

/// The venv's Python and the worker script (written out fresh from the binary).
pub fn worker_script() -> Result<(PathBuf, PathBuf)> {
    let dir = data_dir();
    let python = dir.join("venv/bin/python");
    if !python.exists() {
        bail!("models not installed (expected {})", python.display());
    }
    let script = dir.join("worker.py");
    std::fs::write(&script, WORKER_SRC).context("writing worker.py")?;
    Ok((python, script))
}

/// Read one worker message (`<u32 len><json><u32 len><payload>`); None at end of stream.
pub fn read_message(r: &mut impl Read) -> Option<(serde_json::Value, Vec<u8>)> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    let mut j = vec![0u8; u32::from_le_bytes(b) as usize];
    r.read_exact(&mut j).ok()?;
    r.read_exact(&mut b).ok()?;
    let mut payload = vec![0u8; u32::from_le_bytes(b) as usize];
    r.read_exact(&mut payload).ok()?;
    Some((serde_json::from_slice(&j).unwrap_or_default(), payload))
}

pub struct Worker {
    child: Child,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    /// Start the worker and connect it to the analysis (which forwards captured audio).
    /// `model` is a Demucs model name (see MODELS).
    pub fn start(shared: Arc<Mutex<AnalysisShared>>, model: &str) -> Result<Worker> {
        let (python, script) = worker_script()?;
        let mut child = Command::new(&python)
            .arg("-u")
            .arg(&script)
            .arg(model)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("starting the model worker")?;

        let (tx, rx): (Sender<(u64, Vec<[f32; 2]>)>, Receiver<_>) = bounded(4096);
        let mut stdin = child.stdin.take().expect("piped");
        std::thread::Builder::new().name("ml-writer".into()).spawn(move || {
            for (start, frames) in rx {
                let mut buf = Vec::with_capacity(16 + frames.len() * 8);
                buf.extend_from_slice(&start.to_le_bytes());
                buf.extend_from_slice(&(frames.len() as u32).to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                for f in &frames {
                    buf.extend_from_slice(&f[0].to_le_bytes());
                    buf.extend_from_slice(&f[1].to_le_bytes());
                }
                if stdin.write_all(&buf).is_err() {
                    break;
                }
            }
        })?;

        let stdout = child.stdout.take().expect("piped");
        let reader_shared = shared.clone();
        std::thread::Builder::new().name("ml-reader".into()).spawn(move || read_results(stdout, reader_shared))?;

        let stderr = child.stderr.take().expect("piped");
        std::thread::Builder::new().name("ml-log".into()).spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(|l| l.ok()) {
                // Skip download progress bars and library warnings' continuation lines.
                if line.contains("%|") || line.trim().is_empty() {
                    continue;
                }
                log::info!("{line}");
            }
        })?;

        let mut s = shared.lock();
        s.deep = DeepShared { status: "Starting models…".into(), ..Default::default() };
        s.ml_tx = Some(tx);
        Ok(Worker { child })
    }
}

fn read_results(stdout: impl Read, shared: Arc<Mutex<AnalysisShared>>) {
    let mut r = BufReader::new(stdout);
    let mut drums: Option<(MusicAnalyzer, u64)> = None; // analyzer, next expected frame
    while let Some((msg, payload)) = read_message(&mut r) {
        let num = |k: &str| msg.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
        let floats = |k: &str| -> Vec<f32> {
            msg.get(k).and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default()
        };
        match msg.get("type").and_then(|t| t.as_str()).unwrap_or("") {
            "status" => {
                let mut s = shared.lock();
                s.deep.status = msg.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string();
                if let Some(ready) = msg.get("ready").and_then(|r| r.as_bool()) {
                    s.deep.running = ready;
                }
            }
            "timing" => shared.lock().deep.load = msg.get("total").and_then(|t| t.as_f64()).unwrap_or(0.0) as f32,
            "stems" => {
                let (start, frames) = (num("start"), num("frames") as usize);
                let count = msg.get("names").and_then(|n| n.as_array()).map_or(4, |n| n.len());
                let data: Vec<f32> = payload.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                if count < 4 || data.len() < frames * count {
                    continue;
                }
                shared.lock().deep.put_stems(start, frames, count, &data);
                // Drum hits from the drum stem alone: no bass or vocals to confuse them.
                if drums.as_ref().is_none_or(|d| d.1 != start) {
                    let mut s = shared.lock();
                    drums = Some((MusicAnalyzer::new_drums_only(crate::audio::DEEP_RATE, start, &mut s.deep.drums), start));
                }
                if let Some((a, next)) = drums.as_mut() {
                    let st: Vec<[f32; 2]> = data[..frames].iter().map(|&d| [d, d]).collect();
                    a.feed(&st, &mut |f: &mut dyn FnMut(&mut MusicShared)| f(&mut shared.lock().deep.drums));
                    *next = start + frames as u64;
                }
            }
            kind @ ("vocals" | "bass") => {
                let (start, hop) = (num("start"), num("hop").max(1));
                let (f0, conf) = (floats("f0"), floats("conf"));
                let mut s = shared.lock();
                let v = if kind == "vocals" { &mut s.deep.vocals } else { &mut s.deep.bass };
                while v.back().is_some_and(|x| x.0 >= start) {
                    v.pop_back();
                }
                for (i, (f, c)) in f0.iter().zip(&conf).enumerate() {
                    v.push_back((start + i as u64 * hop, *f, *c));
                }
                while v.len() > 6000 {
                    v.pop_front();
                }
            }
            "notes" => {
                let (start, end) = (num("start"), num("end"));
                let mut s = shared.lock();
                let d = &mut s.deep;
                d.notes.retain(|n| (n.start < start || n.start >= end) && n.end + KEEP_FRAMES > end);
                if let Some(list) = msg.get("notes").and_then(|n| n.as_array()) {
                    for n in list {
                        let v: Vec<f64> = n.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default();
                        if v.len() >= 4 {
                            let stem = v.get(4).map_or(STEM_OTHER, |s| *s as usize);
                            d.notes.push(DeepNote { midi: v[0] as i32, start: v[1] as u64, end: v[2] as u64, amp: v[3] as f32, stem });
                        }
                    }
                }
            }
            "beats" => {
                let (start, end) = (num("start"), num("end"));
                let list = |k: &str| -> Vec<u64> {
                    msg.get(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default()
                };
                let (beats, downs) = (list("beats"), list("downbeats"));
                let mut s = shared.lock();
                let d = &mut s.deep;
                d.beats.retain(|b| (b.0 < start || b.0 >= end) && b.0 + KEEP_FRAMES > end);
                for b in beats {
                    // Downbeats are a subset of beats; match within 50 ms.
                    let down = downs.iter().any(|x| x.abs_diff(b) < 2400);
                    d.beats.push((b, down));
                }
                d.beats.sort_by_key(|b| b.0);
                let beats = d.beats.clone();
                d.tempo.update(&beats);
            }
            _ => {}
        }
    }
    let mut s = shared.lock();
    s.deep.running = false;
    if !s.deep.status.starts_with("Error") {
        s.deep.status = "Model worker stopped".into();
    }
}

