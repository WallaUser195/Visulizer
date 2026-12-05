//! File mode: analyze an audio file as a whole, at the highest quality, then play it back in
//! the app with every result available (no delay, no look-ahead limits).
//!
//! Processing: ffmpeg decodes the file to 48 kHz stereo float; the model worker (ml/worker.py
//! `--file`) separates stems and runs the pitch, note and beat models over the whole song; the
//! live analyzers also run over the whole file once (key, tempo seed) and EBU R128 measures its
//! loudness. Everything is cached per file in ~/.cache/visualizer/files/<key>/.

use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context as _, Result, bail};
use parking_lot::Mutex;
use serde::Deserialize;

use crate::ml::{DeepNote, MAX_STEMS, STEM_BLOCK};
use crate::trackcache::TrackStats;

pub const RATE: u32 = 48_000;
/// Bump when the processing changes, so cached results are redone.
const PIPELINE_VERSION: u32 = 1;
/// Results analysis.json must have; missing ones are computed by the worker (only those).
const REQUIRED: [&str; 7] = ["names", "vocals", "bass", "notes", "beats", "downbeats", "sections"];
/// Points in the whole-song overview shown in the transport bar.
const OVERVIEW_POINTS: usize = 2000;
/// Formats offered in the file dialog (ffmpeg decodes many more).
const EXTENSIONS: &str = "*.mp3 *.flac *.wav *.ogg *.opus *.m4a *.aac *.wma *.aif *.aiff *.alac *.ape *.wv *.mka *.webm *.mp4";

/// An analyzed file, ready to play. Frame numbers are positions in the file at 48 kHz.
pub struct FileTrack {
    pub path: PathBuf,
    pub title: String,
    pub artist: Option<String>,
    pub audio: Vec<[f32; 2]>,
    /// Stems, frame-interleaved (`frame * stem_count + stem`), scaled by `stem_scale`.
    stems: Vec<i16>,
    pub stem_count: usize,
    stem_scale: f32,
    /// (min, max) per stem per STEM_BLOCK frames.
    blocks: Vec<[[f32; 2]; MAX_STEMS]>,
    /// Vocal / bass pitch every 10 ms: (frame, f0 Hz or 0, confidence).
    pub vocals: Vec<(u64, f32, f32)>,
    pub bass: Vec<(u64, f32, f32)>,
    pub notes: Vec<DeepNote>,
    /// (frame, is downbeat)
    pub beats: Vec<(u64, bool)>,
    /// Detected sections: (start frame, label A/B/C…; repeated material shares a label).
    pub sections: Vec<(u64, String)>,
    /// What the live analyzers learned from the whole song (key, tempo, loudness): seeds them
    /// after every seek.
    pub seed: TrackStats,
    /// Peak of the mix over equal slices of the song.
    pub overview: Vec<f32>,
}

impl FileTrack {
    pub fn len(&self) -> u64 {
        self.audio.len() as u64
    }

    pub fn secs(&self) -> f64 {
        self.audio.len() as f64 / RATE as f64
    }

    #[inline]
    pub fn stem(&self, stem: usize, frame: u64) -> f32 {
        if stem >= self.stem_count {
            return 0.0;
        }
        self.stems.get(frame as usize * self.stem_count + stem).map_or(0.0, |&v| v as f32 / 32767.0 * self.stem_scale)
    }

    pub fn stem_block(&self, stem: usize, block: u64) -> [f32; 2] {
        self.blocks.get(block as usize).map_or([0.0; 2], |b| b[stem.min(MAX_STEMS - 1)])
    }
}

/// Progress of opening a file.
#[derive(Clone)]
pub enum JobState {
    Working { text: String, fraction: f32 },
    Done(Arc<FileTrack>),
    Failed(String),
}

/// Opening (and if needed, analyzing) a file on a background thread.
pub struct Job {
    pub path: PathBuf,
    pub state: Arc<Mutex<JobState>>,
    cancel: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
}

impl Job {
    pub fn start(path: PathBuf, model: String, repaint: impl Fn() + Send + 'static) -> Job {
        let state = Arc::new(Mutex::new(JobState::Working { text: "Starting".into(), fraction: 0.0 }));
        let cancel = Arc::new(AtomicBool::new(false));
        let child = Arc::new(Mutex::new(None));
        {
            let (path, state, cancel, child) = (path.clone(), state.clone(), cancel.clone(), child.clone());
            std::thread::Builder::new()
                .name("file-job".into())
                .spawn(move || {
                    let progress = |text: &str, fraction: f32| {
                        *state.lock() = JobState::Working { text: text.into(), fraction };
                        repaint();
                    };
                    let result = open(&path, &model, &progress, &cancel, &child);
                    *state.lock() = match result {
                        Ok(track) => JobState::Done(Arc::new(track)),
                        Err(_) if cancel.load(Ordering::Relaxed) => JobState::Failed("Cancelled".into()),
                        Err(e) => {
                            log::warn!("file mode: {e:#}");
                            JobState::Failed(format!("{e:#}"))
                        }
                    };
                    repaint();
                })
                .expect("spawn file job");
        }
        Job { path, state, cancel, child }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(c) = self.child.lock().as_mut() {
            let _ = c.kill();
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Cache folder for this file + model (changes when the file does).
fn cache_dir(path: &Path, model: &str) -> Result<PathBuf> {
    let meta = std::fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    let id = format!("{}|{}|{}|{}|{}", path.display(), meta.len(), mtime, model, PIPELINE_VERSION);
    let root = dirs::cache_dir().unwrap_or_else(|| PathBuf::from(".")).join("visualizer/files");
    Ok(root.join(format!("{:016x}", fnv64(id.as_bytes()))))
}

fn open(
    path: &Path,
    model: &str,
    progress: &dyn Fn(&str, f32),
    cancel: &AtomicBool,
    child: &Mutex<Option<Child>>,
) -> Result<FileTrack> {
    let dir = cache_dir(path, model)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let _ = std::fs::write(dir.join("source.txt"), path.display().to_string());
    // Weights: decoding ~3 %, models the rest, loading at the end.
    if !dir.join("audio.f32").exists() {
        progress("Decoding", 0.0);
        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-y", "-i"])
            .arg(path)
            .args(["-vn", "-f", "f32le", "-ac", "2", "-ar", &RATE.to_string()])
            .arg(dir.join("audio.f32"))
            .status()
            .context("running ffmpeg")?;
        if !status.success() {
            bail!("ffmpeg couldn't decode this file");
        }
    }
    if !complete(&dir) {
        run_models(&dir, model, progress, cancel, child)?;
    }
    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled");
    }
    progress("Loading", 0.97);
    load(path, &dir)
}

/// Whether analysis.json has every result (older caches lack newer stages).
fn complete(dir: &Path) -> bool {
    let Ok(bytes) = std::fs::read(dir.join("analysis.json")) else { return false };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return false };
    REQUIRED.iter().all(|k| v.get(k).is_some()) && dir.join("stems.i16").exists()
}

fn run_models(dir: &Path, model: &str, progress: &dyn Fn(&str, f32), cancel: &AtomicBool, child: &Mutex<Option<Child>>) -> Result<()> {
    let (python, script) = crate::ml::worker_script()?;
    let mut c = Command::new(&python)
        .arg("-u")
        .arg(&script)
        .arg("--file")
        .arg(dir)
        .arg(model)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("starting the model worker")?;
    let stdout = c.stdout.take().expect("piped");
    let stderr = c.stderr.take().expect("piped");
    *child.lock() = Some(c);
    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled");
    }
    let errors = Arc::new(Mutex::new(Vec::<String>::new()));
    {
        let errors = errors.clone();
        std::thread::spawn(move || {
            use std::io::BufRead;
            for line in BufReader::new(stderr).lines().map_while(|l| l.ok()) {
                if line.contains("%|") || line.trim().is_empty() {
                    continue;
                }
                log::info!("{line}");
                let mut e = errors.lock();
                e.push(line);
                let excess = e.len().saturating_sub(20);
                e.drain(..excess);
            }
        });
    }
    let mut r = BufReader::new(stdout);
    let mut done = false;
    let mut error = None;
    while let Some((msg, _)) = crate::ml::read_message(&mut r) {
        match msg.get("type").and_then(|t| t.as_str()).unwrap_or("") {
            "progress" => {
                let text = msg.get("text").and_then(|t| t.as_str()).unwrap_or("");
                let f = msg.get("fraction").and_then(|f| f.as_f64()).unwrap_or(0.0) as f32;
                progress(text, 0.03 + 0.94 * f);
            }
            "status" => error = msg.get("text").and_then(|t| t.as_str()).map(String::from),
            "done" => done = true,
            _ => {}
        }
    }
    if let Some(mut c) = child.lock().take() {
        let _ = c.wait();
    }
    if !done {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let detail = error.unwrap_or_else(|| errors.lock().last().cloned().unwrap_or_default());
        bail!("analysis failed: {detail}");
    }
    Ok(())
}

#[derive(Deserialize)]
struct Line {
    hop: u64,
    f0: Vec<f32>,
    conf: Vec<f32>,
}

#[derive(Deserialize)]
struct Results {
    names: Vec<String>,
    stem_scale: f32,
    vocals: Line,
    bass: Line,
    notes: Vec<Vec<f64>>,
    beats: Vec<u64>,
    downbeats: Vec<u64>,
    sections: Vec<SectionJson>,
}

#[derive(Deserialize)]
struct SectionJson {
    start: u64,
    label: String,
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn load(path: &Path, dir: &Path) -> Result<FileTrack> {
    let audio: Vec<[f32; 2]> = read_f32(&dir.join("audio.f32"))?.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    let res: Results = serde_json::from_slice(&std::fs::read(dir.join("analysis.json"))?).context("reading analysis.json")?;
    let bytes = std::fs::read(dir.join("stems.i16")).context("reading stems")?;
    let stems: Vec<i16> = bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
    let stem_count = res.names.len().min(MAX_STEMS);
    let len = audio.len();
    if stem_count < 4 || stems.len() < len * stem_count {
        bail!("cached stems are incomplete; delete {} to redo", dir.display());
    }

    let line = |l: &Line| -> Vec<(u64, f32, f32)> { l.f0.iter().zip(&l.conf).enumerate().map(|(i, (&f, &c))| (i as u64 * l.hop, f, c)).collect() };
    let notes = res
        .notes
        .iter()
        .filter(|v| v.len() >= 5)
        .map(|v| DeepNote { midi: v[0] as i32, start: v[1] as u64, end: v[2] as u64, amp: v[3] as f32, stem: v[4] as usize })
        .collect();
    let beats = res.beats.iter().map(|&b| (b, res.downbeats.iter().any(|d| d.abs_diff(b) < 2400))).collect();

    let mut track = FileTrack {
        path: path.to_path_buf(),
        title: path.file_stem().map_or_else(|| "Untitled".into(), |s| s.to_string_lossy().into_owned()),
        artist: None,
        audio,
        stems,
        stem_count,
        stem_scale: res.stem_scale,
        blocks: Vec::new(),
        vocals: line(&res.vocals),
        bass: line(&res.bass),
        notes,
        beats,
        sections: res.sections.iter().map(|s| (s.start, s.label.clone())).collect(),
        seed: TrackStats::default(),
        overview: Vec::new(),
    };
    // Stem (min, max) per block, for the Stems view.
    let n_blocks = len.div_ceil(STEM_BLOCK as usize);
    track.blocks = (0..n_blocks)
        .map(|b| {
            let mut out = [[0.0f32; 2]; MAX_STEMS];
            let (f0, f1) = (b * STEM_BLOCK as usize, ((b + 1) * STEM_BLOCK as usize).min(len));
            for (s, o) in out.iter_mut().enumerate().take(stem_count) {
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                for f in f0..f1 {
                    let v = track.stem(s, f as u64);
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                *o = [lo, hi];
            }
            out
        })
        .collect();
    track.overview = (0..OVERVIEW_POINTS)
        .map(|i| {
            let (a, b) = (i * len / OVERVIEW_POINTS, ((i + 1) * len / OVERVIEW_POINTS).max(i * len / OVERVIEW_POINTS + 1).min(len));
            track.audio[a.min(len)..b].iter().map(|f| f[0].abs().max(f[1].abs())).fold(0.0, f32::max)
        })
        .collect();
    if let Some((title, artist)) = probe_tags(path) {
        track.title = title;
        track.artist = artist;
    }
    track.seed = seed(&track, dir);
    log::info!("file mode: loaded {} ({:.0} s, {} stems, {} notes, {} beats)", track.title, track.secs(), stem_count, track.notes.len(), track.beats.len());
    Ok(track)
}

/// Title and artist from the file's tags.
fn probe_tags(path: &Path) -> Option<(String, Option<String>)> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-show_entries", "format_tags=title,artist", "-of", "json"])
        .arg(path)
        .output()
        .ok()?;
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    let tags = v.get("format")?.get("tags")?;
    let get = |k: &str| -> Option<String> {
        tags.as_object()?.iter().find(|(key, _)| key.eq_ignore_ascii_case(k)).and_then(|(_, v)| v.as_str()).map(String::from)
    };
    Some((get("title")?, get("artist")))
}

/// Key, tempo and loudness from running the live analyzers over the whole file (cached).
fn seed(track: &FileTrack, dir: &Path) -> TrackStats {
    let file = dir.join("seed.json");
    if let Some(s) = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice::<TrackStats>(&b).ok()) {
        return s;
    }
    let mut shared = crate::music::MusicShared::default();
    let mut m = crate::music::MusicAnalyzer::new(RATE, 0, &mut shared);
    shared.notes_enabled = false;
    for chunk in track.audio.chunks(1 << 14) {
        m.feed(chunk, &mut |f: &mut dyn FnMut(&mut crate::music::MusicShared)| f(&mut shared));
    }
    let lufs = ebur128::EbuR128::new(2, RATE, ebur128::Mode::I).ok().and_then(|mut e| {
        e.add_frames_f32(track.audio.as_flattened()).ok()?;
        e.loudness_global().ok().filter(|l| l.is_finite()).map(|l| l as f32)
    });
    let t = &shared.tempo;
    let stats = TrackStats {
        title: track.title.clone(),
        artist: track.artist.clone().unwrap_or_default(),
        bpm: t.locked.then_some(t.bpm),
        tempo_confidence: t.confidence,
        key_tonic: shared.key.map(|k| k.tonic),
        key_minor: shared.key.is_some_and(|k| k.minor),
        key_confidence: shared.key.map_or(0.0, |k| k.confidence),
        lufs,
        listened_secs: track.secs() as f32,
    };
    let _ = std::fs::write(&file, serde_json::to_vec(&stats).unwrap_or_default());
    stats
}

/// Ask for an audio file with KDE's file dialog (on a background thread). The receiver gets
/// the chosen path, or None if cancelled.
pub fn pick_file(start: Option<PathBuf>, repaint: impl Fn() + Send + 'static) -> crossbeam_channel::Receiver<Option<PathBuf>> {
    let (tx, rx) = crossbeam_channel::bounded(1);
    std::thread::spawn(move || {
        let start = start.or_else(dirs::audio_dir).or_else(dirs::home_dir).unwrap_or_else(|| PathBuf::from("."));
        let out = Command::new("kdialog")
            .args(["--title", "Open audio file", "--getopenfilename"])
            .arg(start)
            .arg(format!("Audio files ({EXTENSIONS})"))
            .output();
        let path = out.ok().filter(|o| o.status.success()).and_then(|o| {
            let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
            (!s.is_empty()).then(|| PathBuf::from(s))
        });
        let _ = tx.send(path);
        repaint();
    });
    rx
}

/// m:ss
pub fn clock(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    format!("{}:{:02}", s / 60, s % 60)
}
