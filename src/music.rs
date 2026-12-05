//! Musical analysis on the analysis thread: onsets, drum hits (band-split, "level 1"), tempo and
//! beats, chroma and key, and monophonic pitch (YIN).
//!
//! Everything runs per hop of [`HOP`] frames (≈10.7 ms at 48 kHz). Results are published into
//! [`MusicShared`] with per-hop history so views can draw timelines. Hop `k` covers frames ending
//! at `base_frame + (k + 1) * HOP`.

use std::collections::VecDeque;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

pub const HOP: usize = 512;
const ONSET_FFT: usize = 2048;
const CHROMA_FFT: usize = 8192;
/// History kept for timelines (seconds).
pub const HISTORY_SECS: f32 = 30.0;

/// Note names. ASCII accidentals: the bundled UI font has no ♯/♭ glyphs.
pub const PITCH_CLASSES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drum {
    Kick = 0,
    Snare = 1,
    Hat = 2,
}

pub const DRUMS: [Drum; 3] = [Drum::Kick, Drum::Snare, Drum::Hat];

impl Drum {
    pub fn name(self) -> &'static str {
        match self {
            Drum::Kick => "Kick",
            Drum::Snare => "Snare",
            Drum::Hat => "Hi-hat",
        }
    }
    /// Frequency band (Hz) whose energy increases mark this drum.
    fn band(self) -> (f32, f32) {
        match self {
            Drum::Kick => (35.0, 130.0),
            Drum::Snare => (1000.0, 5000.0),
            Drum::Hat => (7000.0, 16000.0),
        }
    }
    /// Shortest time between two hits of this drum (s).
    fn refractory(self) -> f32 {
        match self {
            Drum::Kick => 0.09,
            Drum::Snare => 0.09,
            Drum::Hat => 0.05,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DrumHit {
    pub hop: u64,
    pub drum: Drum,
    /// How far above the adaptive threshold (1 = just over).
    pub strength: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Key {
    /// Pitch class of the tonic (0 = C).
    pub tonic: usize,
    pub minor: bool,
    /// 0..1: how clearly this key beats the runner-up.
    pub confidence: f32,
    /// The relative major/minor when it's nearly tied (same notes, different home).
    pub alt: Option<(usize, bool)>,
}

impl Key {
    pub fn name(&self) -> String {
        format!("{} {}", PITCH_CLASSES[self.tonic], if self.minor { "minor" } else { "major" })
    }

    /// Name, plus the nearly-tied relative key if there is one ("A minor / C major").
    pub fn label(&self) -> String {
        match self.alt {
            Some((t, m)) => format!("{} / {} {}", self.name(), PITCH_CLASSES[t], if m { "minor" } else { "major" }),
            None => self.name(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NoteEvent {
    pub midi: i32,
    pub start_hop: u64,
    /// `None` while the note is still sounding.
    pub end_hop: Option<u64>,
    /// 0..1, relative to recent loud notes.
    pub strength: f32,
    /// Deep mode: the stem the note came from (None = the mix).
    pub stem: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Pitch {
    /// Fundamental frequency in Hz; 0 = no clear pitch.
    pub f0: f32,
    /// 0..1.
    pub confidence: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Tempo {
    pub bpm: f32,
    /// 0..1: strength of the periodicity.
    pub confidence: f32,
    /// Beat period in hops.
    pub period: f32,
    /// Hop index (fractional) of the next predicted beat.
    pub next_beat: f64,
    /// Beats emitted so far (for bar counting).
    pub count: u64,
    /// A tempo has been committed to (changes now need sustained, strong evidence).
    pub locked: bool,
    /// Challenger tempo (period in hops) and how many checks in a row it has won.
    pub candidate: f32,
    pub streak: u32,
}

/// Published musical analysis.
#[derive(Clone, Debug, Default)]
pub struct MusicShared {
    pub hop_rate: f32,
    pub base_frame: u64,
    /// Hops processed so far; the newest history entry is hop `hops - 1`.
    pub hops: u64,
    /// Onset strength (spectral flux) per hop.
    pub onset: VecDeque<f32>,
    /// Per-drum band flux, normalized by its adaptive threshold (≥1 ≈ a hit).
    pub drum_env: [VecDeque<f32>; 3],
    pub hits: VecDeque<DrumHit>,
    pub tempo: Tempo,
    /// Beat times as (fractional) hop indices.
    pub beats: VecDeque<f64>,
    /// Current chroma, 0..1 per pitch class (smoothed).
    pub chroma: [f32; 12],
    /// Chroma per hop.
    pub chroma_hist: VecDeque<[f32; 12]>,
    pub key: Option<Key>,
    /// Monophonic pitch (YIN on the whole mix): best for a solo voice or instrument.
    pub pitch: VecDeque<Pitch>,
    /// Predominant melody (150–1000 Hz, center-weighted harmonic part): usually the vocal.
    pub melody: VecDeque<Pitch>,
    /// Bass line (35–250 Hz, harmonic part).
    pub bass: VecDeque<Pitch>,
    /// Notes sounding right now (multi-pitch detection), with strength 0..1.
    pub notes_on: Vec<NoteEvent>,
    /// Finished notes, oldest first.
    pub note_history: VecDeque<NoteEvent>,
    /// Per-drum detection sensitivity set by views (1 = default; higher = more hits).
    pub drum_sensitivity: [f32; 3],
    /// How much a kick's low end must die away within ~85 ms (dB); higher = stricter.
    pub kick_strictness: f32,
    /// Note detection sensitivity (1 = default; higher finds quieter notes, and more mistakes).
    pub note_sensitivity: f32,
    /// Run live note and melody detection (set by the app; off when no view uses it).
    pub notes_enabled: bool,
    /// Study mode: the key the user confirmed (tonic, minor); detection is skipped.
    pub key_override: Option<(usize, bool)>,
}

impl MusicShared {
    pub fn history_len(&self) -> usize {
        (HISTORY_SECS * self.hop_rate.max(1.0)) as usize
    }

    /// Current position in (fractional) hops, given the analysis' total frame count.
    pub fn now_hops(&self, frames: u64) -> f64 {
        (frames.saturating_sub(self.base_frame)) as f64 / HOP as f64
    }

    /// The last `n` entries of a per-hop history that are at or before hop `now`.
    pub fn recent<T: Copy>(&self, d: &VecDeque<T>, now: f64, n: usize) -> Vec<T> {
        let lag = (self.hops as f64 - 1.0 - now).max(0.0).round() as usize;
        let end = d.len().saturating_sub(lag);
        d.range(end.saturating_sub(n)..end).copied().collect()
    }

    /// History entry for absolute hop `k` from a per-hop deque.
    pub fn at<'a, T>(&self, d: &'a VecDeque<T>, k: u64) -> Option<&'a T> {
        let first = self.hops.checked_sub(d.len() as u64)?;
        k.checked_sub(first).and_then(|i| d.get(i as usize))
    }
}

fn push<T>(d: &mut VecDeque<T>, v: T, cap: usize) {
    if d.len() >= cap {
        d.pop_front();
    }
    d.push_back(v);
}

/// Adaptive threshold tracker: running mean and deviation over roughly `secs`.
struct Adaptive {
    mean: f32,
    var: f32,
    k: f32,
}

impl Adaptive {
    fn new(hop_rate: f32, secs: f32) -> Self {
        Adaptive { mean: 0.0, var: 0.0, k: 1.0 / (hop_rate * secs).max(1.0) }
    }
    fn update(&mut self, x: f32) {
        let d = x - self.mean;
        self.mean += d * self.k;
        self.var += (d * d - self.var) * self.k;
    }
    fn threshold(&self, sigmas: f32, floor: f32) -> f32 {
        (self.mean + sigmas * self.var.sqrt()).max(floor)
    }
}

// Albrecht & Shanahan (2013) key profiles, derived from pop/rock corpora; they fit popular
// music better than the classic Krumhansl–Kessler ones.
const MAJOR: [f32; 12] = [0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081];
const MINOR: [f32; 12] = [0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052];

fn correlation(a: &[f32; 12], b: &[f32; 12], rot: usize) -> f32 {
    let ma = a.iter().sum::<f32>() / 12.0;
    let mb = b.iter().sum::<f32>() / 12.0;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..12 {
        let x = a[(i + rot) % 12] - ma;
        let y = b[i] - mb;
        num += x * y;
        da += x * x;
        db += y * y;
    }
    if da * db > 0.0 { num / (da * db).sqrt() } else { 0.0 }
}

pub struct MusicAnalyzer {
    rate: f32,
    hop_rate: f32,
    mono: VecDeque<f32>,
    /// (L − R) / 2, for telling center-panned sound (usually vocals) from the rest.
    side: VecDeque<f32>,
    since_hop: usize,
    onset_fft: Arc<dyn Fft<f32>>,
    chroma_fft: Arc<dyn Fft<f32>>,
    onset_win: Vec<f32>,
    chroma_win: Vec<f32>,
    buf: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    prev_log: Vec<f32>,
    prev_tonal_log: Vec<f32>,
    band_thresh: [Adaptive; 3],
    band_prev: [[f32; 2]; 3],
    last_hit: [u64; 3],
    key_chroma: [f32; 12],
    hop_count: u64,
    /// Downsampled (÷4) signal for YIN.
    yin_buf: VecDeque<f32>,
    yin_lp: [f32; 2],
    sensitivity: [f32; 3],
    kick_strictness: f32,
    note_sensitivity: f32,
    notes_enabled: bool,
    hpss_short: Hpss,
    hpss_long: Hpss,
    /// (energy, centroid) of 35–200 Hz for recent hops, newest last.
    low_hist: VecDeque<(f32, f32)>,
    pending_kicks: Vec<DrumHit>,
    notes: NoteTracker,
    note_floor: f32,
    melody: LineTracker,
    bass_line: LineTracker,
    /// Only onsets and drum hits (for analyzing an isolated drum stem).
    drums_only: bool,
}

fn midi_hz(m: f32) -> f32 {
    440.0 * 2f32.powf((m - 69.0) / 12.0)
}

/// Largest spectrum value within ±`cents` of frequency `f` (at least the nearest bin).
fn peak_near(spec: &[f32], bin_hz: f32, f: f32, cents: f32) -> (f32, usize) {
    let r = 2f32.powf(cents / 1200.0);
    // Value at exactly f (linear interpolation), then any whole bins strictly inside the window.
    // Rounding the window out to whole bins would make it far too wide for low notes.
    let x = f / bin_hz;
    let i0 = (x.floor() as usize).min(spec.len().saturating_sub(2));
    let frac = (x - i0 as f32).clamp(0.0, 1.0);
    let interp = spec[i0] * (1.0 - frac) + spec[i0 + 1] * frac;
    let mut best = (interp, x.round() as usize);
    let lo = ((f / r) / bin_hz).ceil().max(1.0) as usize;
    let hi = (((f * r) / bin_hz).floor() as usize).min(spec.len().saturating_sub(1));
    for (i, &v) in spec.iter().enumerate().take(hi + 1).skip(lo) {
        if v > best.0 {
            best = (v, i);
        }
    }
    best
}

const HARMONICS: usize = 10;
const HARMONIC_DECAY: f32 = 0.8;

/// How strongly a note at `f0` is present: weighted sum of its partials.
fn salience(spec: &[f32], bin_hz: f32, f0: f32) -> f32 {
    let mut sum = 0.0;
    let mut w = 1.0;
    for h in 1..=HARMONICS {
        let f = f0 * h as f32;
        if f > 5000.0 {
            break;
        }
        sum += w * peak_near(spec, bin_hz, f, 35.0).0;
        w *= HARMONIC_DECAY;
    }
    sum
}

/// Multi-pitch estimation by iterative "find the strongest note, remove its partials"
/// (after Klapuri 2006). Returns (midi, salience) for up to `max_notes` notes.
fn detect_notes(spec: &mut [f32], bin_hz: f32, lo: i32, hi: i32, max_notes: usize, floor: f32, relative: f32) -> Vec<(i32, f32)> {
    let mut out = Vec::new();
    let mut first = 0.0;
    // Candidates rejected for having no fundamental (e.g. the "virtual" root under a chord).
    let mut excluded: Vec<i32> = Vec::new();
    for _ in 0..max_notes * 2 {
        if out.len() >= max_notes {
            break;
        }
        let (mut best_m, mut best_s) = (0, 0.0f32);
        for m in lo..=hi {
            if excluded.contains(&m) {
                continue;
            }
            let s = salience(spec, bin_hz, midi_hz(m as f32));
            if s > best_s {
                (best_m, best_s) = (m, s);
            }
        }
        if best_s < floor || (!out.is_empty() && best_s < first * relative) {
            break;
        }
        // Partial amplitudes, then remove a smoothed version of them (keeps shared partials
        // available for other notes).
        let f0 = midi_hz(best_m as f32);
        let parts: Vec<(f32, usize)> = (1..=HARMONICS)
            .map(|h| f0 * h as f32)
            .take_while(|f| *f < 5000.0)
            .map(|f| peak_near(spec, bin_hz, f, 35.0))
            .collect();
        let a_max = parts.iter().map(|p| p.0).fold(0.0, f32::max);
        // A real note has energy at its fundamental. If not, skip this candidate *without*
        // removing anything: its "partials" belong to other notes.
        if parts.first().is_none_or(|p| p.0 < 0.08 * a_max) {
            excluded.push(best_m);
            continue;
        }
        for (k, &(a, bin)) in parts.iter().enumerate() {
            let prev = if k > 0 { parts[k - 1].0 } else { a };
            let next = parts.get(k + 1).map_or(a, |p| p.0);
            let smooth = (prev + a + next) / 3.0;
            let remove = if a > 0.0 { (smooth.min(a) / a).clamp(0.0, 1.0) } else { 0.0 };
            for j in bin.saturating_sub(2)..=(bin + 2).min(spec.len() - 1) {
                spec[j] *= 1.0 - remove;
            }
        }
        if out.is_empty() {
            first = best_s;
        }
        out.push((best_m, best_s));
    }
    out
}

/// Follows one predominant pitch in a range, preferring continuity between hops.
struct LineTracker {
    lo: f32,
    hi: f32,
    prev: Option<f32>,
    running_max: f32,
}

impl LineTracker {
    fn new(lo_hz: f32, hi_hz: f32) -> Self {
        let m = |f: f32| 69.0 + 12.0 * (f / 440.0).log2();
        LineTracker { lo: m(lo_hz), hi: m(hi_hz), prev: None, running_max: 0.0 }
    }

    fn track(&mut self, spec: &[f32], bin_hz: f32, hop_rate: f32) -> Pitch {
        // Salience on a 1/5-semitone grid.
        let step = 0.2;
        let n = ((self.hi - self.lo) / step) as usize;
        let sal: Vec<f32> = (0..=n).map(|i| salience(spec, bin_hz, midi_hz(self.lo + i as f32 * step))).collect();
        let max = sal.iter().copied().fold(0.0, f32::max);
        self.running_max = self.running_max.max(max) * (1.0 - 1.0 / (8.0 * hop_rate)) + max * (1.0 / (8.0 * hop_rate));
        // Candidates: local maxima, scored with a continuity bonus.
        let mut best: Option<(f32, usize)> = None;
        for i in 1..n {
            if sal[i] >= sal[i - 1] && sal[i] >= sal[i + 1] && sal[i] > 0.25 * max {
                let midi = self.lo + i as f32 * step;
                let cont = self.prev.map_or(1.0, |p| (-(midi - p).abs() / 5.0).exp() * 0.6 + 0.4);
                let score = sal[i] * cont;
                if best.is_none_or(|b| score > b.0) {
                    best = Some((score, i));
                }
            }
        }
        let Some((_, i)) = best else {
            self.prev = None;
            return Pitch::default();
        };
        let confidence = (sal[i] / self.running_max.max(1e-9)).clamp(0.0, 1.0);
        if confidence < 0.2 || max < 1e-3 {
            self.prev = None;
            return Pitch::default();
        }
        // Parabolic refinement for cents.
        let (a, b, c) = (sal[i - 1], sal[i], sal[i + 1]);
        let den = a - 2.0 * b + c;
        let off = if den.abs() > 1e-12 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
        let midi = self.lo + (i as f32 + off) * step;
        self.prev = Some(midi);
        Pitch { f0: midi_hz(midi), confidence }
    }
}

/// Turns per-hop note detections into note events with on/off debouncing.
#[derive(Default)]
struct NoteTracker {
    active: Vec<(NoteEvent, u32, u32)>, // (event, hops seen, hops missing)
    running_max: f32,
}

impl NoteTracker {
    /// Returns (notes on now, notes that just finished).
    fn update(&mut self, detected: &[(i32, f32)], hop: u64, hop_rate: f32) -> (Vec<NoteEvent>, Vec<NoteEvent>) {
        let max = detected.iter().map(|d| d.1).fold(0.0, f32::max);
        let k = 1.0 / (6.0 * hop_rate);
        self.running_max = (self.running_max * (1.0 - k)).max(max);
        let norm = self.running_max.max(1e-9);
        for &(m, s) in detected {
            match self.active.iter_mut().find(|a| a.0.midi == m) {
                Some(a) => {
                    a.0.strength = a.0.strength.max(s / norm) * 0.9 + (s / norm) * 0.1;
                    a.1 += 1;
                    a.2 = 0;
                }
                None => self.active.push((NoteEvent { midi: m, start_hop: hop, end_hop: None, strength: s / norm, stem: None }, 1, 0)),
            }
        }
        let mut finished = Vec::new();
        self.active.retain_mut(|a| {
            if !detected.iter().any(|d| d.0 == a.0.midi) {
                a.2 += 1;
            }
            // Gone for 3 hops (~30 ms): the note ended. Blips seen only once are dropped.
            if a.2 > 3 {
                if a.1 >= 3 {
                    finished.push(NoteEvent { end_hop: Some(hop - a.2 as u64), ..a.0 });
                }
                return false;
            }
            true
        });
        let on = self.active.iter().filter(|a| a.1 >= 3).map(|a| a.0).collect();
        (on, finished)
    }
}

fn median(v: &mut [f32]) -> f32 {
    let k = v.len() / 2;
    *v.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

/// Causal harmonic/percussive separation by median filtering (Fitzgerald 2010). Tones are
/// steady over time (time median), hits are spread over frequency (frequency median).
struct Hpss {
    hist: VecDeque<Vec<f32>>,
    time_len: usize,
    freq_half: usize,
    col: Vec<f32>,
    win: Vec<f32>,
}

impl Hpss {
    fn new(time_len: usize, freq_len: usize) -> Self {
        Hpss { hist: VecDeque::new(), time_len, freq_half: freq_len / 2, col: Vec::new(), win: Vec::new() }
    }

    /// Percussive soft mask (0 = tonal, 1 = percussive) for magnitude frame `m`.
    fn split(&mut self, m: &[f32]) -> Vec<f32> {
        if self.hist.len() == self.time_len {
            self.hist.pop_front();
        }
        self.hist.push_back(m.to_vec());
        let n = m.len();
        let mut mask = vec![0.0; n];
        for (i, out) in mask.iter_mut().enumerate() {
            self.col.clear();
            self.col.extend(self.hist.iter().map(|f| f[i]));
            let h = median(&mut self.col);
            self.win.clear();
            self.win.extend_from_slice(&m[i.saturating_sub(self.freq_half)..(i + self.freq_half + 1).min(n)]);
            let p = median(&mut self.win);
            *out = p * p / (h * h + p * p + 1e-18);
        }
        mask
    }
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect()
}

/// YIN downsampling factor and window (in downsampled samples).
const YIN_DOWN: usize = 4;
const YIN_WINDOW: usize = 512;
const YIN_FMIN: f32 = 55.0;
const YIN_FMAX: f32 = 1000.0;
const YIN_THRESHOLD: f32 = 0.2;

impl MusicAnalyzer {
    pub fn new(rate: u32, base_frame: u64, shared: &mut MusicShared) -> Self {
        let rate = rate as f32;
        let hop_rate = rate / HOP as f32;
        let mut planner = FftPlanner::new();
        let onset_fft = planner.plan_fft_forward(ONSET_FFT);
        let chroma_fft = planner.plan_fft_forward(CHROMA_FFT);
        let scratch_len = onset_fft.get_inplace_scratch_len().max(chroma_fft.get_inplace_scratch_len());
        *shared = MusicShared { hop_rate, base_frame, drum_sensitivity: [1.0; 3], kick_strictness: 4.0, note_sensitivity: 1.0, notes_enabled: true, ..Default::default() };
        MusicAnalyzer {
            rate,
            hop_rate,
            mono: VecDeque::with_capacity(CHROMA_FFT),
            side: VecDeque::with_capacity(CHROMA_FFT),
            since_hop: 0,
            onset_fft,
            chroma_fft,
            onset_win: hann(ONSET_FFT),
            chroma_win: hann(CHROMA_FFT),
            buf: vec![Complex::default(); CHROMA_FFT],
            scratch: vec![Complex::default(); scratch_len],
            prev_log: vec![0.0; ONSET_FFT / 2],
            prev_tonal_log: vec![0.0; ONSET_FFT / 2],
            band_thresh: std::array::from_fn(|_| Adaptive::new(hop_rate, 1.0)),
            band_prev: [[0.0; 2]; 3],
            last_hit: [0; 3],
            key_chroma: [0.0; 12],
            hop_count: 0,
            yin_buf: VecDeque::with_capacity(YIN_WINDOW * 2),
            yin_lp: [0.0; 2],
            sensitivity: [1.0; 3],
            kick_strictness: 4.0,
            note_sensitivity: 1.0,
            notes_enabled: true,
            // ~180 ms of history × ~400 Hz across for the 2048 FFT; ~190 ms × ~100 Hz for 8192.
            hpss_short: Hpss::new(17, 17),
            hpss_long: Hpss::new(9, 17),
            low_hist: VecDeque::new(),
            pending_kicks: Vec::new(),
            notes: NoteTracker::default(),
            note_floor: 0.0,
            melody: LineTracker::new(150.0, 1000.0),
            bass_line: LineTracker::new(35.0, 250.0),
            drums_only: false,
        }
    }

    /// An analyzer that only finds onsets and drum hits (for an isolated drum stem).
    pub fn new_drums_only(rate: u32, base_frame: u64, shared: &mut MusicShared) -> Self {
        MusicAnalyzer { drums_only: true, ..Self::new(rate, base_frame, shared) }
    }

    /// Feed new stereo frames. Locks `shared` briefly once per hop to publish.
    pub fn feed(&mut self, frames: &[[f32; 2]], publish: &mut impl FnMut(&mut dyn FnMut(&mut MusicShared))) {
        for f in frames {
            let m = 0.5 * (f[0] + f[1]);
            if self.mono.len() == CHROMA_FFT {
                self.mono.pop_front();
                self.side.pop_front();
            }
            self.mono.push_back(m);
            self.side.push_back(0.5 * (f[0] - f[1]));
            // Two one-pole low-passes (~2.5 kHz) before taking every 4th sample for YIN.
            let a = 1.0 - (-2.0 * std::f32::consts::PI * 2500.0 / self.rate).exp();
            self.yin_lp[0] += a * (m - self.yin_lp[0]);
            self.yin_lp[1] += a * (self.yin_lp[0] - self.yin_lp[1]);
            self.since_hop += 1;
            if self.since_hop % YIN_DOWN == 0 {
                if self.yin_buf.len() == YIN_WINDOW * 2 {
                    self.yin_buf.pop_front();
                }
                self.yin_buf.push_back(self.yin_lp[1]);
            }
            if self.since_hop >= HOP {
                self.since_hop = 0;
                self.hop(publish);
            }
        }
    }

    fn spectrum(&mut self, size: usize) -> Vec<f32> {
        self.spectrum_of(size, false)
    }

    fn spectrum_of(&mut self, size: usize, side: bool) -> Vec<f32> {
        let (fft, win) = if size == ONSET_FFT { (&self.onset_fft, &self.onset_win) } else { (&self.chroma_fft, &self.chroma_win) };
        let input = if side { &self.side } else { &self.mono };
        let n = input.len();
        let buf = &mut self.buf[..size];
        for (i, b) in buf.iter_mut().enumerate() {
            let src = (n + i).checked_sub(size).and_then(|j| input.get(j)).copied().unwrap_or(0.0);
            *b = Complex::new(src * win[i], 0.0);
        }
        fft.process_with_scratch(buf, &mut self.scratch);
        let norm = 4.0 / size as f32; // Hann: sine amplitude ≈ |X| * 4 / N
        buf[..size / 2].iter().map(|c| c.norm() * norm).collect()
    }

    fn hop(&mut self, publish: &mut impl FnMut(&mut dyn FnMut(&mut MusicShared))) {
        let hop_index = self.hop_count;
        self.hop_count += 1;
        let bin_hz = self.rate / ONSET_FFT as f32;

        // ---- Pre-processing: split into percussive (hits) and harmonic (tones) ----
        let mags = self.spectrum(ONSET_FFT);
        let pmask = self.hpss_short.split(&mags);

        // ---- Onsets: positive change in the log-compressed *percussive* spectrum ----
        let mut flux = 0.0;
        let mut band_flux = [0.0f32; 3];
        let mut band_bins = [0usize; 3];
        let mut band_energy = [0.0f32; 3];
        let mut tonal_flux = 0.0;
        for (i, &m) in mags.iter().enumerate() {
            let mp = m * pmask[i];
            let lm = (1.0 + 1000.0 * mp).ln();
            let d = (lm - self.prev_log[i]).max(0.0);
            self.prev_log[i] = lm;
            flux += d;
            // Tonal changes (new chords/notes) also carry the pulse in songs with few drums.
            let lt = (1.0 + 1000.0 * (m - mp)).ln();
            tonal_flux += (lt - self.prev_tonal_log[i]).max(0.0);
            self.prev_tonal_log[i] = lt;
            let f = i as f32 * bin_hz;
            for drum in DRUMS {
                let (lo, hi) = drum.band();
                if f >= lo && f < hi {
                    band_flux[drum as usize] += d;
                    band_bins[drum as usize] += 1;
                    band_energy[drum as usize] += m * m;
                }
            }
        }
        let flux = (flux + 0.35 * tonal_flux) / mags.len() as f32;

        // Low-end energy and centroid (35–200 Hz) per hop: kicks decay fast and drop in pitch.
        // Uses the short FFT: the long one's window spans the previous note and blurs the shape.
        let (mut e_low, mut c_num) = (0.0f32, 0.0f32);
        for (i, &m) in mags.iter().enumerate().take((200.0 / bin_hz).ceil() as usize + 1).skip((35.0 / bin_hz) as usize) {
            e_low += m * m;
            c_num += m * m * i as f32 * bin_hz;
        }
        let centroid = if e_low > 0.0 { c_num / e_low } else { 0.0 };
        push(&mut self.low_hist, (e_low, centroid), 32);

        // ---- Drum candidates: per-band flux peaks above an adaptive threshold ----
        let mut env = [0.0f32; 3];
        let mut hits = Vec::new();
        for drum in DRUMS {
            let d = drum as usize;
            let x = band_flux[d] / band_bins[d].max(1) as f32;
            let sens = self.sensitivity[d].clamp(0.2, 5.0);
            let th = self.band_thresh[d].threshold(2.0 / sens, 0.05 / sens);
            self.band_thresh[d].update(x);
            env[d] = x / th;
            // Peak at the previous hop: rose into it and fell after it.
            let [p2, p1] = self.band_prev[d];
            let audible = band_energy[d] > 1e-7;
            let ref_hops = (drum.refractory() * self.hop_rate) as u64;
            if p1 > 1.0 && p1 >= p2 && p1 >= env[d] && audible && hop_index.saturating_sub(self.last_hit[d]) > ref_hops {
                self.last_hit[d] = hop_index;
                let hit = DrumHit { hop: hop_index.saturating_sub(1), drum, strength: p1 };
                // On a mix, a kick is confirmed only once its shape is known (bass notes look
                // similar). An isolated drum stem has no bass notes, so take it as is.
                if drum == Drum::Kick && !self.drums_only {
                    self.pending_kicks.push(hit);
                } else {
                    hits.push(hit);
                }
            }
            self.band_prev[d] = [p1, env[d]];
        }
        // Kick shape check: after ~85 ms a kick's low end has died away and/or dropped in pitch;
        // a bass note is still ringing at the same pitch.
        let wait = (0.085 * self.hop_rate).round() as u64;
        let strict = self.kick_strictness;
        let low_hist = &self.low_hist;
        let at = |h: u64| -> Option<(f32, f32)> {
            let back = hop_index.checked_sub(h)? as usize;
            low_hist.len().checked_sub(1 + back).and_then(|i| low_hist.get(i)).copied()
        };
        self.pending_kicks.retain(|k| {
            if hop_index < k.hop + wait {
                return true;
            }
            let peak = (0..3).filter_map(|o| at(k.hop + o)).map(|x| x.0).fold(0.0, f32::max);
            let (Some((e_end, c_end)), Some((_, c_start))) = (at(k.hop + wait), at(k.hop + 1)) else { return false };
            let decay_db = 10.0 * (peak.max(1e-12) / e_end.max(1e-12)).log10();
            let drop = if c_start > 0.0 { (c_start - c_end) / c_start } else { 0.0 };
            // Clear decay, or a pitch drop together with some decay (808-style kicks ring longer).
            if decay_db >= strict || (drop >= 0.15 && decay_db >= strict * 0.5) {
                hits.push(*k);
            }
            false
        });

        // ---- Tonal analysis: chroma, key, notes, melody, bass, pitch (not for a drum stem) ----
        let (chroma, notes_on, notes_done, bass_pitch, melody, pitch) = if self.drums_only {
            ([0.0f32; 12], Vec::new(), Vec::new(), Pitch::default(), Pitch::default(), Pitch::default())
        } else {
        // Long FFT, split into tonal/percussive like the short one.
        let cm = self.spectrum(CHROMA_FFT);
        let cpmask = self.hpss_long.split(&cm);
        let cbin = self.rate / CHROMA_FFT as f32;
        // ---- Chroma from the harmonic part; bass notes counted separately ----
        let mut treble = [0.0f32; 12];
        let mut bass = [0.0f32; 12];
        let mut tonal = 0.0f32;
        for i in 2..cm.len() - 1 {
            let f = i as f32 * cbin;
            if !(50.0..=4200.0).contains(&f) {
                continue;
            }
            let h = |j: usize| cm[j] * (1.0 - cpmask[j]);
            let v = h(i);
            tonal += v * v;
            // Spectral peaks only: one entry per partial.
            if v > h(i - 1) && v >= h(i + 1) {
                let midi = 69.0 + 12.0 * (f / 440.0).log2();
                let pc = (midi.round() as i64).rem_euclid(12) as usize;
                if f < 260.0 {
                    bass[pc] += v.sqrt();
                } else {
                    treble[pc] += v.sqrt();
                }
            }
        }
        let norm = |c: &mut [f32; 12]| {
            let m = c.iter().copied().fold(0.0, f32::max);
            if m > 0.0 {
                c.iter_mut().for_each(|x| *x /= m);
            }
        };
        norm(&mut treble);
        norm(&mut bass);
        let mut chroma: [f32; 12] = std::array::from_fn(|i| treble[i] + 0.5 * bass[i]);
        norm(&mut chroma);
        // Key memory: the whole song (slowly forgetting, ~90 s, for key changes), weighted by how
        // tonal this moment is, with bass notes counted extra (they usually spell the harmony).
        let weight = (1.0 + 1e4 * tonal).ln().min(8.0);
        let k = 1.0 / (90.0 * self.hop_rate);
        for i in 0..12 {
            self.key_chroma[i] += (weight * (treble[i] + 1.0 * bass[i]) - self.key_chroma[i]) * k;
        }

        // ---- Notes, melody and bass from the harmonic spectrum ----
        let harmonic: Vec<f32> = cm.iter().zip(&cpmask).map(|(m, p)| m * (1.0 - p)).collect();
        // Adaptive floor: ignore anything far below the recent loudest notes.
        let (notes_on, notes_done, melody) = if self.notes_enabled {
            let mut work = harmonic.clone();
            let sens = self.note_sensitivity.clamp(0.25, 4.0);
            let detected = detect_notes(&mut work, cbin, 28, 96, 6, self.note_floor.max(2e-3) / sens, 0.3 / sens);
            let top = detected.first().map_or(0.0, |d| d.1);
            let kf = 1.0 / (5.0 * self.hop_rate);
            self.note_floor = (self.note_floor * (1.0 - kf)).max(top * 0.12);
            let (notes_on, notes_done) = self.notes.update(&detected, hop_index, self.hop_rate);
            // Melody: weight toward center-panned sound (where vocals almost always sit).
            let side = self.spectrum_of(CHROMA_FFT, true);
            let centered: Vec<f32> = harmonic
                .iter()
                .zip(&side)
                .zip(&cm)
                .map(|((h, s), m)| {
                    let c = (1.0 - s / (m + 1e-9)).clamp(0.0, 1.0);
                    h * c * c
                })
                .collect();
            (notes_on, notes_done, self.melody.track(&centered, cbin, self.hop_rate))
        } else {
            (Vec::new(), Vec::new(), Pitch::default())
        };
        // The bass line also drives the oscilloscope's pitch lock, so it always runs.
        let bass_pitch = self.bass_line.track(&harmonic, cbin, self.hop_rate);

        // ---- Pitch (YIN on the downsampled signal) ----
        let pitch = self.yin();

            (chroma, notes_on, notes_done, bass_pitch, melody, pitch)
        };

        let hop_rate = self.hop_rate;
        let key_chroma = self.key_chroma;
        let mut sensitivity = self.sensitivity;
        let mut strictness = self.kick_strictness;
        let mut note_sens = self.note_sensitivity;
        let mut notes_enabled = self.notes_enabled;
        publish(&mut |s: &mut MusicShared| {
            sensitivity = s.drum_sensitivity;
            strictness = s.kick_strictness;
            note_sens = s.note_sensitivity;
            notes_enabled = s.notes_enabled;
            let cap = s.history_len();
            s.hops = hop_index + 1;
            push(&mut s.onset, flux, cap);
            for d in 0..3 {
                push(&mut s.drum_env[d], env[d], cap);
            }
            for h in &hits {
                push(&mut s.hits, *h, cap);
            }
            let ks = 1.0 - (-1.0 / (0.12 * hop_rate)).exp();
            for i in 0..12 {
                s.chroma[i] += (chroma[i] - s.chroma[i]) * ks;
            }
            push(&mut s.chroma_hist, chroma, cap);
            push(&mut s.pitch, pitch, cap);
            push(&mut s.melody, melody, cap);
            push(&mut s.bass, bass_pitch, cap);
            s.notes_on = notes_on.clone();
            for n in &notes_done {
                push(&mut s.note_history, *n, 2000);
            }
            if hop_index % (hop_rate as u64 / 2).max(1) == 0 {
                update_key(s, &key_chroma);
                update_tempo(s);
            }
            advance_beats(s, hop_index as f64, cap);
        });
        self.sensitivity = sensitivity;
        self.kick_strictness = strictness;
        self.note_sensitivity = note_sens;
        self.notes_enabled = notes_enabled;
    }

    /// A new song started: forget song-level state (tempo, key, beats). `seed` is what we
    /// remembered about this song last time, if anything.
    pub fn reset_song(&mut self, s: &mut MusicShared, seed: Option<&crate::trackcache::TrackStats>) {
        self.key_chroma = [0.0; 12];
        s.tempo = Tempo::default();
        s.key = None;
        s.beats.clear();
        let Some(seed) = seed else { return };
        if let Some(bpm) = seed.bpm.filter(|b| *b > 30.0) {
            s.tempo.period = 60.0 * self.hop_rate / bpm;
            s.tempo.bpm = bpm;
            s.tempo.confidence = seed.tempo_confidence;
            s.tempo.locked = true;
        }
        if let Some(tonic) = seed.key_tonic {
            s.key = Some(Key { tonic, minor: seed.key_minor, confidence: seed.key_confidence, alt: None });
            // Start the key memory from that key's profile so it holds unless the music disagrees.
            let profile = if seed.key_minor { &MINOR } else { &MAJOR };
            for i in 0..12 {
                self.key_chroma[(i + tonic) % 12] = profile[i] * 8.0;
            }
        }
    }

    fn yin(&mut self) -> Pitch {
        let sr = self.rate / YIN_DOWN as f32;
        let n = self.yin_buf.len();
        if n < YIN_WINDOW * 2 {
            return Pitch::default();
        }
        let x: Vec<f32> = self.yin_buf.iter().copied().collect();
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
        if rms < 1e-3 {
            return Pitch::default();
        }
        let tau_min = (sr / YIN_FMAX) as usize;
        let tau_max = ((sr / YIN_FMIN) as usize).min(YIN_WINDOW - 1);
        let mut d = vec![0.0f32; tau_max + 2];
        for (tau, dv) in d.iter_mut().enumerate().skip(1) {
            let mut s = 0.0;
            for j in 0..YIN_WINDOW {
                let e = x[j] - x[j + tau];
                s += e * e;
            }
            *dv = s;
        }
        // Cumulative mean normalized difference.
        let mut cmnd = vec![1.0f32; d.len()];
        let mut run = 0.0;
        for tau in 1..d.len() {
            run += d[tau];
            cmnd[tau] = if run > 0.0 { d[tau] * tau as f32 / run } else { 1.0 };
        }
        let mut best = None;
        let mut tau = tau_min.max(2);
        while tau < tau_max {
            if cmnd[tau] < YIN_THRESHOLD {
                while tau + 1 < tau_max && cmnd[tau + 1] < cmnd[tau] {
                    tau += 1;
                }
                best = Some(tau);
                break;
            }
            tau += 1;
        }
        let Some(t) = best else { return Pitch::default() };
        // Parabolic interpolation around the minimum.
        let (a, b, c) = (cmnd[t - 1], cmnd[t], cmnd[t + 1]);
        let den = a - 2.0 * b + c;
        let shift = if den.abs() > 1e-9 { 0.5 * (a - c) / den } else { 0.0 };
        let tau = t as f32 + shift.clamp(-1.0, 1.0);
        Pitch { f0: sr / tau, confidence: (1.0 - b).clamp(0.0, 1.0) }
    }
}

fn update_key(s: &mut MusicShared, key_chroma: &[f32; 12]) {
    if let Some((tonic, minor)) = s.key_override {
        s.key = Some(Key { tonic, minor, confidence: 1.0, alt: None });
        return;
    }
    if key_chroma.iter().sum::<f32>() < 1e-3 {
        return;
    }
    let mut scores: Vec<(f32, usize, bool)> = Vec::with_capacity(24);
    for tonic in 0..12 {
        scores.push((correlation(key_chroma, &MAJOR, tonic), tonic, false));
        scores.push((correlation(key_chroma, &MINOR, tonic), tonic, true));
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (best, tonic, minor) = scores[0];
    let second = scores[1].0;
    let confidence = ((best - second) * 5.0).clamp(0.0, 1.0) * best.max(0.0);
    // Relative key: minor tonic is 3 semitones below the major one.
    let relative = if minor { ((tonic + 3) % 12, false) } else { ((tonic + 9) % 12, true) };
    let rel_score = scores.iter().find(|x| (x.1, x.2) == relative).map_or(f32::MIN, |x| x.0);
    let alt = (best - rel_score < 0.04).then_some(relative);
    s.key = Some(Key { tonic, minor, confidence, alt });
}

/// Tempo from the autocorrelation of the onset curve over the last ~8 s, with a preference
/// for tempos near 120 BPM (avoids half/double-time picks).
fn update_tempo(s: &mut MusicShared) {
    let hr = s.hop_rate;
    let n = ((12.0 * hr) as usize).min(s.onset.len());
    if n < (3.0 * hr) as usize {
        return;
    }
    let env: Vec<f32> = s.onset.iter().skip(s.onset.len() - n).copied().collect();
    let mean = env.iter().sum::<f32>() / n as f32;
    let e: Vec<f32> = env.iter().map(|v| (v - mean).max(0.0)).collect();
    // 60–180 BPM: faster songs are shown at half time (more readable than 280+).
    let lag_min = (60.0 / 180.0 * hr) as usize;
    let lag_max = ((60.0 / 60.0 * hr) as usize).min(n / 2);
    let r0: f32 = e.iter().map(|v| v * v).sum::<f32>().max(1e-9);
    let acf = |lag: usize| -> f32 { (0..n - lag).map(|i| e[i] * e[i + lag]).sum::<f32>() / r0 };
    let mut best = (0.0f32, 0usize);
    let mut vals = vec![0.0; lag_max + 2];
    for (lag, v) in vals.iter_mut().enumerate().take(lag_max + 2).skip(lag_min.max(1)) {
        *v = acf(lag);
    }
    for lag in lag_min.max(2)..=lag_max {
        let bpm = 60.0 * hr / lag as f32;
        let prior = (-0.5 * ((bpm / 120.0).log2() / 0.9).powi(2)).exp();
        let score = vals[lag] * prior;
        if score > best.0 {
            best = (score, lag);
        }
    }
    if best.1 == 0 {
        return;
    }
    let l = best.1;
    let (a, b, c) = (vals[l - 1], vals[l], vals[l + 1]);
    let den = a - 2.0 * b + c;
    let period = l as f32 + if den.abs() > 1e-9 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
    let confidence = vals[l].clamp(0.0, 1.0);
    let prior_score = |period: f32| -> f32 {
        let lag = period.round() as usize;
        if lag < lag_min.max(2) || lag > lag_max {
            return 0.0;
        }
        let bpm = 60.0 * hr / period;
        vals[lag] * (-0.5 * ((bpm / 120.0).log2() / 0.9).powi(2)).exp()
    };
    let near = |a: f32, b: f32, tol: f32| (a / b - 1.0).abs() < tol;
    let t = &mut s.tempo;
    if !t.locked {
        // First lock: the same tempo has to win a few checks in a row.
        if t.candidate > 0.0 && near(period, t.candidate, 0.04) {
            t.streak += 1;
        } else {
            t.candidate = period;
            t.streak = 1;
        }
        if t.streak >= 3 && confidence > 0.1 {
            t.period = period;
            t.locked = true;
            t.streak = 0;
        } else if t.period == 0.0 {
            t.period = period; // provisional, so the beat display has something
        }
    } else if near(period, t.period, 0.04) {
        // Same tempo: follow small drifts.
        t.period += (period - t.period) * 0.2;
        t.streak = 0;
    } else {
        // A challenger must beat the committed tempo clearly, for a while. Half/double/
        // triplet relationships are the usual mistakes, so they need even more proof.
        let ratio = period / t.period;
        let related = [2.0, 0.5, 1.5, 2.0 / 3.0, 3.0, 1.0 / 3.0].iter().any(|r| near(ratio, *r, 0.05));
        let (margin, needed) = if related { (1.5, 10) } else { (1.2, 5) };
        if best.0 > prior_score(t.period) * margin {
            if near(period, t.candidate, 0.04) {
                t.streak += 1;
            } else {
                t.candidate = period;
                t.streak = 1;
            }
            if t.streak >= needed {
                t.period = period;
                t.streak = 0;
            }
        } else {
            t.streak = t.streak.saturating_sub(1);
        }
    }
    t.confidence += (confidence - t.confidence) * 0.3;
    t.bpm = snap_bpm(60.0 * hr / t.period);

    // Beat phase: which offset within one period lines up best with recent onsets?
    let p = t.period as f64;
    let now = s.hops as f64 - 1.0;
    let steps = 16;
    let mut best_phase = (f32::MIN, 0.0f64);
    for k in 0..steps {
        let off = p * k as f64 / steps as f64;
        let mut score = 0.0;
        let mut beat = now - off;
        while beat > now - 4.0 * hr as f64 && beat > (s.hops - s.onset.len() as u64) as f64 {
            if let Some(v) = s.at(&s.onset, beat.round() as u64) {
                score += v;
            }
            beat -= p;
        }
        if score > best_phase.0 {
            best_phase = (score, off);
        }
    }
    let observed_last_beat = now - best_phase.1;
    let t = &mut s.tempo;
    if t.next_beat == 0.0 {
        t.next_beat = observed_last_beat + p;
    } else {
        // Nudge the running beat clock toward the observed phase.
        let predicted_last = t.next_beat - p;
        let mut err = observed_last_beat - predicted_last;
        err -= (err / p).round() * p;
        t.next_beat += 0.35 * err;
    }
}

/// Tempos are usually whole numbers: show 79.6 as 80 (within half a BPM).
pub fn snap_bpm(bpm: f32) -> f32 {
    let r = bpm.round();
    if (bpm - r).abs() < 0.5 { r } else { bpm }
}

fn advance_beats(s: &mut MusicShared, hop: f64, cap: usize) {
    let t = &mut s.tempo;
    if t.period <= 0.0 || t.next_beat == 0.0 {
        return;
    }
    // Catch up if the clock fell far behind (e.g. after silence).
    if hop - t.next_beat > 4.0 * t.period as f64 {
        t.next_beat += ((hop - t.next_beat) / t.period as f64).floor() * t.period as f64;
    }
    while t.next_beat <= hop {
        let b = t.next_beat;
        t.next_beat += t.period as f64;
        t.count += 1;
        push(&mut s.beats, b, cap / 8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(signal: &[f32], rate: u32) -> MusicShared {
        let mut shared = MusicShared::default();
        let mut a = MusicAnalyzer::new(rate, 0, &mut shared);
        let frames: Vec<[f32; 2]> = signal.iter().map(|&v| [v, v]).collect();
        for chunk in frames.chunks(1024) {
            a.feed(chunk, &mut |f: &mut dyn FnMut(&mut MusicShared)| f(&mut shared));
        }
        shared
    }

    #[test]
    fn finds_pitch_of_a_tone() {
        let rate = 48_000;
        let sig: Vec<f32> = (0..rate).map(|i| 0.5 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / rate as f32).sin()).collect();
        let s = run(&sig, rate);
        let p = s.pitch.back().unwrap();
        assert!((p.f0 - 220.0).abs() < 3.0, "f0 = {}", p.f0);
        assert!(s.chroma[9] > 0.9, "A should dominate chroma: {:?}", s.chroma);
    }

    fn saw(f: f32, t: f32) -> f32 {
        // A few harmonics, like a bass/synth tone.
        (1..6).map(|h| (2.0 * std::f32::consts::PI * f * h as f32 * t).sin() / h as f32).sum::<f32>() * 0.5
    }

    #[test]
    fn bass_notes_are_not_kicks() {
        let rate = 48_000;
        let notes = [41.2f32, 55.0, 49.0, 61.7]; // E1 A1 G1 B1
        let note_len = 0.25;
        let sig: Vec<f32> = (0..rate * 10)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let k = (t / note_len) as usize;
                let tt = t - k as f32 * note_len;
                // Plucked attack, then sustain (a bass note rings; a kick dies away).
                let env = (tt / 0.004).min(1.0) * (-tt * 1.5).exp();
                0.7 * env * saw(notes[k % 4], tt)
            })
            .collect();
        let s = run(&sig, rate);
        let kicks = s.hits.iter().filter(|h| h.drum == Drum::Kick).count();
        assert!(kicks <= 2, "bass line produced {kicks} kicks (of 40 notes)");
    }

    #[test]
    fn finds_key_of_a_progression() {
        let rate = 48_000;
        // C – F – G – C triads (C major), with the root in the bass.
        let chords: [[f32; 4]; 4] = [[48.0, 60.0, 64.0, 67.0], [41.0, 65.0, 69.0, 72.0], [43.0, 67.0, 71.0, 74.0], [48.0, 60.0, 64.0, 67.0]];
        let midi = |m: f32| 440.0 * 2f32.powf((m - 69.0) / 12.0);
        let sig: Vec<f32> = (0..rate * 16)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let c = &chords[(t / 1.0) as usize % 4];
                c.iter().map(|&m| saw(midi(m), t)).sum::<f32>() * 0.15
            })
            .collect();
        let s = run(&sig, rate);
        let key = s.key.expect("a key");
        assert_eq!((key.tonic, key.minor), (0, false), "got {}", key.label());
    }

    fn run_stereo(frames: &[[f32; 2]], rate: u32) -> MusicShared {
        let mut shared = MusicShared::default();
        let mut a = MusicAnalyzer::new(rate, 0, &mut shared);
        for chunk in frames.chunks(1024) {
            a.feed(chunk, &mut |f: &mut dyn FnMut(&mut MusicShared)| f(&mut shared));
        }
        shared
    }

    #[test]
    fn detects_chord_notes_not_overtones() {
        let rate = 48_000;
        let midi = |m: f32| 440.0 * 2f32.powf((m - 69.0) / 12.0);
        let sig: Vec<f32> = (0..rate * 3)
            .map(|i| {
                let t = i as f32 / rate as f32;
                [60.0, 64.0, 67.0].iter().map(|&m| saw(midi(m), t)).sum::<f32>() * 0.2
            })
            .collect();
        let s = run(&sig, rate);
        let mut on: Vec<i32> = s.notes_on.iter().map(|n| n.midi).collect();
        on.sort();
        assert_eq!(on, vec![60, 64, 67], "notes on: {on:?}");
    }

    #[test]
    fn tracks_centered_melody_over_wide_pad() {
        let rate = 48_000;
        let frames: Vec<[f32; 2]> = (0..rate * 3)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let voice = saw(392.0, t) * 0.3; // G4, center
                // Pad panned hard left/right on other pitches.
                let l = saw(261.6, t) * 0.25;
                let r = saw(523.3, t) * 0.25;
                [voice + l, voice + r]
            })
            .collect();
        let s = run_stereo(&frames, rate);
        let p = s.melody.back().copied().unwrap_or_default();
        assert!((p.f0 - 392.0).abs() < 8.0, "melody f0 = {} (conf {})", p.f0, p.confidence);
    }

    #[test]
    fn tracks_bass() {
        let rate = 48_000;
        let sig: Vec<f32> = (0..rate * 2).map(|i| saw(55.0, i as f32 / rate as f32) * 0.5).collect();
        let s = run(&sig, rate);
        let p = s.bass.back().copied().unwrap_or_default();
        assert!((p.f0 - 55.0).abs() < 2.0, "bass f0 = {}", p.f0);
    }

    #[test]
    fn finds_tempo_and_kicks() {
        let rate = 48_000;
        let secs = 12;
        let beat = 60.0 / 128.0;
        let sig: Vec<f32> = (0..rate * secs)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let b = t % beat;
                0.8 * (-b * 25.0).exp() * (2.0 * std::f32::consts::PI * (50.0 + 80.0 * (-b * 40.0).exp()) * b).sin()
            })
            .collect();
        let s = run(&sig, rate);
        assert!((s.tempo.bpm - 128.0).abs() < 3.0, "bpm = {}", s.tempo.bpm);
        let kicks = s.hits.iter().filter(|h| h.drum == Drum::Kick).count();
        let expected = (secs as f32 / beat) as usize;
        assert!(kicks + 3 >= expected && kicks <= expected + 2, "kicks = {kicks}, expected ≈ {expected}");
    }
}

// ---- Vibrato-aware note segmentation (vocal pitch) -------------------------------------

/// A note cut from a pitch track: points `[start, end)` and its MIDI note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PitchSegment {
    pub start: usize,
    pub end: usize,
    pub midi: i32,
}

/// Center pitch (MIDI, fractional) per point with vibrato averaged out: unvoiced points
/// (`f0 <= 0` or confidence below `min_conf`) are `None`; short gaps are bridged; the rest is a
/// centered moving average over `smooth_ms` (about one vibrato cycle cancels the wobble).
pub fn pitch_center(points: &[Pitch], rate_hz: f32, min_conf: f32, smooth_ms: f32, gap_ms: f32) -> Vec<Option<f32>> {
    let midi: Vec<Option<f32>> = points
        .iter()
        .map(|p| (p.f0 > 0.0 && p.confidence >= min_conf).then(|| 69.0 + 12.0 * (p.f0 / 440.0).log2()))
        .collect();
    // Bridge short unvoiced gaps between nearby pitches.
    let gap = (gap_ms / 1000.0 * rate_hz) as usize;
    let mut filled = midi.clone();
    let mut i = 0;
    while i < midi.len() {
        if midi[i].is_some() {
            i += 1;
            continue;
        }
        let start = i;
        while i < midi.len() && midi[i].is_none() {
            i += 1;
        }
        if let (Some(Some(a)), Some(Some(b))) = (start.checked_sub(1).map(|j| midi[j]), midi.get(i).copied())
            && i - start <= gap
            && (a - b).abs() < 1.5
        {
            for (k, f) in filled.iter_mut().enumerate().take(i).skip(start) {
                let t = (k - start + 1) as f32 / (i - start + 1) as f32;
                *f = Some(a + (b - a) * t);
            }
        }
    }
    let half = ((smooth_ms / 1000.0 * rate_hz) as usize / 2).max(1);
    (0..filled.len())
        .map(|k| {
            filled[k]?;
            let w = &filled[k.saturating_sub(half)..(k + half + 1).min(filled.len())];
            let (sum, n) = w.iter().flatten().fold((0.0, 0), |(s, n), v| (s + v, n + 1));
            Some(sum / n as f32)
        })
        .collect()
}

/// Cut a center-pitch track into notes: a new note starts when the pitch moves more than
/// `split` semitones from the current note and stays there for `hold_ms`; notes shorter than
/// `min_ms` are dropped.
/// `smooth_ms` is the smoothing used for `center`: a jump between notes becomes a ramp that
/// long, so shorter notes wedged directly between two others are ramp artifacts and get folded
/// into their neighbors.
pub fn segment_notes(center: &[Option<f32>], rate_hz: f32, split: f32, hold_ms: f32, min_ms: f32, smooth_ms: f32) -> Vec<PitchSegment> {
    let hold = ((hold_ms / 1000.0 * rate_hz) as usize).max(1);
    let min_len = (min_ms / 1000.0 * rate_hz) as usize;
    let mut out = Vec::new();
    let finish = |out: &mut Vec<PitchSegment>, start: usize, end: usize| {
        if end > start && end - start >= min_len {
            let mut v: Vec<f32> = center[start..end].iter().flatten().copied().collect();
            if !v.is_empty() {
                let mid = v.len() / 2;
                let m = *v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1;
                out.push(PitchSegment { start, end, midi: m.round() as i32 });
            }
        }
    };
    let mut cur: Option<(usize, f32)> = None; // (start, reference pitch)
    let mut away = 0usize;
    for (i, c) in center.iter().enumerate() {
        match (c, cur) {
            (None, Some((s, _))) => {
                finish(&mut out, s, i - away);
                cur = None;
                away = 0;
            }
            (Some(p), None) => cur = Some((i, *p)),
            (Some(p), Some((s, r))) => {
                if (p - r).abs() > split {
                    away += 1;
                    if away >= hold {
                        let split_at = i + 1 - away;
                        finish(&mut out, s, split_at);
                        cur = Some((split_at, *p));
                        away = 0;
                    }
                } else {
                    away = 0;
                    // Let the reference follow slow drift (e.g. a scoop into the note).
                    cur = Some((s, r + (p - r) * 0.05));
                }
            }
            (None, None) => {}
        }
    }
    if let Some((s, _)) = cur {
        finish(&mut out, s, center.len());
    }
    let ramp = (smooth_ms / 1000.0 * rate_hz) as usize;
    let mut i = 1;
    while i + 1 < out.len() {
        let (prev, cur, next) = (out[i - 1], out[i], out[i + 1]);
        if cur.end - cur.start < ramp && prev.end == cur.start && cur.end == next.start {
            let mid = cur.start + (cur.end - cur.start) / 2;
            out[i - 1].end = mid;
            out[i + 1].start = mid;
            out.remove(i);
        } else {
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod vibrato_tests {
    use super::*;

    #[test]
    fn wide_vibrato_stays_one_note() {
        // A4 with ±80 cents vibrato at 5.5 Hz for 2 s, then C5 for 1 s (100 points/s).
        let pts: Vec<Pitch> = (0..300)
            .map(|i| {
                let t = i as f32 / 100.0;
                let base = if t < 2.0 { 69.0 } else { 72.0 };
                let midi = base + 0.8 * (2.0 * std::f32::consts::PI * 5.5 * t).sin();
                Pitch { f0: 440.0 * 2f32.powf((midi - 69.0) / 12.0), confidence: 0.6 }
            })
            .collect();
        let c = pitch_center(&pts, 100.0, 0.05, 180.0, 60.0);
        let segs = segment_notes(&c, 100.0, 0.6, 60.0, 80.0, 180.0);
        let notes: Vec<i32> = segs.iter().map(|s| s.midi).collect();
        assert_eq!(notes, vec![69, 72], "segments: {segs:?}");
    }
}
