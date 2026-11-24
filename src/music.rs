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
}

impl Key {
    pub fn name(&self) -> String {
        format!("{} {}", PITCH_CLASSES[self.tonic], if self.minor { "minor" } else { "major" })
    }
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
    pub pitch: VecDeque<Pitch>,
    /// Per-drum detection sensitivity set by views (1 = default; higher = more hits).
    pub drum_sensitivity: [f32; 3],
}

impl MusicShared {
    pub fn history_len(&self) -> usize {
        (HISTORY_SECS * self.hop_rate.max(1.0)) as usize
    }

    /// Current position in (fractional) hops, given the analysis' total frame count.
    pub fn now_hops(&self, frames: u64) -> f64 {
        (frames.saturating_sub(self.base_frame)) as f64 / HOP as f64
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

// Krumhansl–Kessler key profiles.
const MAJOR: [f32; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR: [f32; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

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
    since_hop: usize,
    onset_fft: Arc<dyn Fft<f32>>,
    chroma_fft: Arc<dyn Fft<f32>>,
    onset_win: Vec<f32>,
    chroma_win: Vec<f32>,
    buf: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    prev_log: Vec<f32>,
    band_thresh: [Adaptive; 3],
    band_prev: [[f32; 2]; 3],
    last_hit: [u64; 3],
    key_chroma: [f32; 12],
    hop_count: u64,
    /// Downsampled (÷4) signal for YIN.
    yin_buf: VecDeque<f32>,
    yin_lp: [f32; 2],
    sensitivity: [f32; 3],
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
        *shared = MusicShared { hop_rate, base_frame, drum_sensitivity: [1.0; 3], ..Default::default() };
        MusicAnalyzer {
            rate,
            hop_rate,
            mono: VecDeque::with_capacity(CHROMA_FFT),
            since_hop: 0,
            onset_fft,
            chroma_fft,
            onset_win: hann(ONSET_FFT),
            chroma_win: hann(CHROMA_FFT),
            buf: vec![Complex::default(); CHROMA_FFT],
            scratch: vec![Complex::default(); scratch_len],
            prev_log: vec![0.0; ONSET_FFT / 2],
            band_thresh: std::array::from_fn(|_| Adaptive::new(hop_rate, 1.0)),
            band_prev: [[0.0; 2]; 3],
            last_hit: [0; 3],
            key_chroma: [0.0; 12],
            hop_count: 0,
            yin_buf: VecDeque::with_capacity(YIN_WINDOW * 2),
            yin_lp: [0.0; 2],
            sensitivity: [1.0; 3],
        }
    }

    /// Feed new stereo frames. Locks `shared` briefly once per hop to publish.
    pub fn feed(&mut self, frames: &[[f32; 2]], publish: &mut impl FnMut(&mut dyn FnMut(&mut MusicShared))) {
        for f in frames {
            let m = 0.5 * (f[0] + f[1]);
            if self.mono.len() == CHROMA_FFT {
                self.mono.pop_front();
            }
            self.mono.push_back(m);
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
        let (fft, win) = if size == ONSET_FFT { (&self.onset_fft, &self.onset_win) } else { (&self.chroma_fft, &self.chroma_win) };
        let n = self.mono.len();
        let buf = &mut self.buf[..size];
        for (i, b) in buf.iter_mut().enumerate() {
            let src = (n + i).checked_sub(size).and_then(|j| self.mono.get(j)).copied().unwrap_or(0.0);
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

        // ---- Onsets: positive change in log-compressed magnitude ----
        let mags = self.spectrum(ONSET_FFT);
        let mut flux = 0.0;
        let mut band_flux = [0.0f32; 3];
        let mut band_bins = [0usize; 3];
        let mut band_energy = [0.0f32; 3];
        for (i, &m) in mags.iter().enumerate() {
            let lm = (1.0 + 1000.0 * m).ln();
            let d = (lm - self.prev_log[i]).max(0.0);
            self.prev_log[i] = lm;
            flux += d;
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
        let flux = flux / mags.len() as f32;

        // ---- Drum hits: per-band flux peaks above an adaptive threshold ----
        let mut env = [0.0f32; 3];
        let mut hits = Vec::new();
        for drum in DRUMS {
            let d = drum as usize;
            let x = band_flux[d] / band_bins[d].max(1) as f32;
            let th = self.band_thresh[d].threshold(2.0 / self.sensitivity[d].clamp(0.2, 5.0), 0.05 / self.sensitivity[d].clamp(0.2, 5.0));
            self.band_thresh[d].update(x);
            env[d] = x / th;
            // Peak at the previous hop: rose into it and fell after it.
            let [p2, p1] = self.band_prev[d];
            let audible = band_energy[d] > 1e-7;
            let ref_hops = (drum.refractory() * self.hop_rate) as u64;
            if p1 > 1.0 && p1 >= p2 && p1 >= env[d] && audible && hop_index.saturating_sub(self.last_hit[d]) > ref_hops {
                self.last_hit[d] = hop_index;
                hits.push(DrumHit { hop: hop_index.saturating_sub(1), drum, strength: p1 });
            }
            self.band_prev[d] = [p1, env[d]];
        }

        // ---- Chroma (every hop, from a long FFT for bass resolution) ----
        let cm = self.spectrum(CHROMA_FFT);
        let cbin = self.rate / CHROMA_FFT as f32;
        let mut chroma = [0.0f32; 12];
        for i in 2..cm.len() - 1 {
            let f = i as f32 * cbin;
            if !(55.0..=4200.0).contains(&f) {
                continue;
            }
            // Spectral peaks only: reduces smearing from noise and drums.
            if cm[i] > cm[i - 1] && cm[i] >= cm[i + 1] {
                let midi = 69.0 + 12.0 * (f / 440.0).log2();
                let pc = (midi.round() as i64).rem_euclid(12) as usize;
                chroma[pc] += cm[i].sqrt();
            }
        }
        let total: f32 = chroma.iter().sum();
        let max = chroma.iter().copied().fold(0.0, f32::max);
        if max > 0.0 {
            chroma.iter_mut().for_each(|c| *c /= max);
        }
        // Long-term chroma for key detection (≈20 s memory), weighted by loudness.
        let k = 1.0 / (20.0 * self.hop_rate);
        for i in 0..12 {
            self.key_chroma[i] += (chroma[i] * total.min(10.0) - self.key_chroma[i]) * k;
        }

        // ---- Pitch (YIN on the downsampled signal) ----
        let pitch = self.yin();

        let hop_rate = self.hop_rate;
        let key_chroma = self.key_chroma;
        let mut sensitivity = self.sensitivity;
        publish(&mut |s: &mut MusicShared| {
            sensitivity = s.drum_sensitivity;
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
            if hop_index % (hop_rate as u64 / 2).max(1) == 0 {
                update_key(s, &key_chroma);
                update_tempo(s);
            }
            advance_beats(s, hop_index as f64, cap);
        });
        self.sensitivity = sensitivity;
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
            s.key = Some(Key { tonic, minor: seed.key_minor, confidence: seed.key_confidence });
            // Start the key memory from that key's profile so it holds unless the music disagrees.
            let profile = if seed.key_minor { &MINOR } else { &MAJOR };
            for i in 0..12 {
                self.key_chroma[(i + tonic) % 12] = profile[i] * 0.5;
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
    s.key = Some(Key { tonic, minor, confidence });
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
    let lag_min = (60.0 / 200.0 * hr) as usize;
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
    t.bpm = 60.0 * hr / t.period;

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
