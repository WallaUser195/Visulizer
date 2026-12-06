//! Piano: the spectrum folded onto a keyboard. Each key lights up in its note color by how much
//! of that note is sounding, with bars above.

use egui::{Color32, Rect, Response, Sense, Stroke, Ui, pos2};
use serde::{Deserialize, Serialize};

use super::fft::{self, Analyzer};
use super::{AudioSource, FxSettings, ViewCtx, choice, hz_to_midi, is_black_key, midi_to_hz, note_name, slider};
use crate::ml::{STEM_BASS, STEM_GUITAR, STEM_PIANO, STEM_VOCALS};
use crate::gpu::bars::{Bar, BarBatch};
use crate::gpu::{Layer, SceneCallback, size_px};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// Detected notes (overtones removed), with a scrolling piano roll.
    Notes,
    /// Raw spectrum folded onto the keys.
    Spectrum,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VocalNotes {
    /// Notes cut from the vocal pitch tracker (most accurate pitch).
    Pitch,
    /// The note model's vocal notes.
    Model,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NoteColor {
    /// Theme note colors (C, C#, …).
    Note,
    /// Theme stem colors (vocals, bass, guitar, piano, other).
    Part,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Piano {
    pub mode: Mode,
    /// Deep mode layers shown in the roll.
    pub show_vocals: bool,
    pub show_bass: bool,
    pub show_other: bool,
    /// Guitar and piano (6-stem model only).
    pub show_guitar: bool,
    pub show_piano: bool,
    pub vocal_notes: VocalNotes,
    /// Vocal pitch confidence needed for a vocal note.
    pub vocal_confidence: f32,
    pub color_by: NoteColor,
    /// Spectrum mode: which audio to fold onto the keys.
    pub source: AudioSource,
    /// Piano-roll history shown above the keys (Notes mode).
    pub roll_secs: f32,
    /// Join same-pitch notes separated by less than this (ms): steadier roll.
    pub merge_gap_ms: f32,
    /// Drop notes shorter than this (ms).
    pub min_note_ms: f32,
    /// Chord recognition shown on the roll and keys (Notes mode).
    pub show_chords: bool,
    /// Allow 7th, dim and sus chords (else major/minor only).
    pub rich_chords: bool,
    /// How reluctant chords are to change (higher = steadier).
    pub chord_stickiness: f32,
    /// With "Color by: Part", give notes that belong to the current chord the chord's color.
    pub chord_note_color: bool,
    /// File / Study mode: notes come down toward the keys (the song is known ahead) instead of
    /// rising away from them.
    pub notes_fall: bool,
    /// Lines on the roll at each beat, stronger at bar starts (with bar numbers in Study).
    pub show_beats: bool,
    pub low_key: f32,
    pub high_key: f32,
    pub fft_log2: u32,
    pub db_min: f32,
    pub db_max: f32,
    pub release_db_per_s: f32,
    /// Only light a note when it's louder than both neighbors (cuts smear between semitones).
    pub peaks_only: bool,
    pub show_bars: bool,
    pub show_labels: bool,
    pub auto_gain: bool,
    pub fx: FxSettings,
    #[serde(skip)]
    rt: Runtime,
}

impl Default for Piano {
    fn default() -> Self {
        Piano {
            mode: Mode::Notes,
            show_vocals: true,
            show_bass: true,
            show_other: true,
            show_guitar: true,
            show_piano: true,
            vocal_notes: VocalNotes::Pitch,
            vocal_confidence: 0.05,
            color_by: NoteColor::Note,
            source: AudioSource::Mix,
            roll_secs: 3.0,
            merge_gap_ms: 150.0,
            min_note_ms: 100.0,
            show_chords: true,
            rich_chords: true,
            chord_stickiness: 0.3,
            chord_note_color: true,
            notes_fall: false,
            show_beats: true,
            low_key: 28.0, // E1
            high_key: 96.0, // C7
            fft_log2: 14,
            db_min: -60.0,
            db_max: -15.0,
            release_db_per_s: 40.0,
            peaks_only: true,
            show_bars: true,
            show_labels: true,
            auto_gain: true,
            fx: FxSettings::default(),
            rt: Runtime::default(),
        }
    }
}

#[derive(Default)]
struct Runtime {
    analyzer: Option<Analyzer>,
    frames: Vec<[f32; 2]>,
    mags: Vec<f32>,
    level: Vec<f32>,
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Runtime::default()
    }
}

/// Horizontal extent of every key (in white-key units) for a range.
fn key_layout(low: i32, high: i32) -> (Vec<(i32, f32, f32)>, f32) {
    let mut keys = Vec::new();
    let mut white = 0.0f32;
    for m in low..=high {
        if is_black_key(m) {
            keys.push((m, white - 0.3, white + 0.3));
        } else {
            keys.push((m, white, white + 1.0));
            white += 1.0;
        }
    }
    (keys, white.max(1.0))
}

impl Piano {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        // Scroll over the roll: change its speed (roll length), 0.25 s per notch.
        let (steps, fine) = super::wheel_steps(ui, &resp);
        if steps != 0.0 && self.mode == Mode::Notes {
            self.roll_secs = (self.roll_secs - steps * if fine { 0.05 } else { 0.25 }).clamp(0.5, 20.0);
            // Read the time first: input() inside data_mut() would re-lock egui's context (deadlock).
            let t = ui.input(|i| i.time);
            ui.data_mut(|d| d.insert_temp(resp.id.with("roll_changed"), t));
        }
        if rect.width() < 20.0 || rect.height() < 20.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        let (low, high) = (self.low_key.round() as i32, self.high_key.round().max(self.low_key + 12.0) as i32);
        let n_keys = (high - low + 1) as usize;
        let n_fft = 1usize << self.fft_log2.clamp(12, fft::MAX_LOG2);

        let (color_by, mode) = (self.color_by, self.mode);
        let chord_color = self.chord_note_color && self.color_by == NoteColor::Part;
        let rt = &mut self.rt;
        if rt.analyzer.as_ref().is_none_or(|a| a.size != n_fft) {
            rt.analyzer = Some(Analyzer::new(n_fft));
        }
        if rt.level.len() != n_keys {
            rt.level = vec![self.db_min; n_keys];
        }
        rt.frames.clear();
        let rate = {
            let a = cx.analysis.lock();
            a.copy_recent_from(self.source.stem(), n_fft, &mut rt.frames);
            a.rate
        };
        let auto = if self.auto_gain { cx.auto_gain_db } else { 0.0 };
        let mut now = vec![self.db_min - 1.0; n_keys];
        // Notes mode: detected notes (and their recent history for the roll).
        let (notes_on, history, now_hop, hop_rate, chords, falling, beat_lines) = {
            let a = cx.analysis.lock();
            let m = &a.music;
            let span = (self.roll_secs * m.hop_rate) as u64;
            let now = a.now_hop();
            let first = (now as u64).saturating_sub(span);
            // Notes that have started by now; ones that ended after now are still sounding.
            let mut hist = Vec::new();
            let mut on = Vec::new();
            // Deep mode: notes from the note model, per stem, plus vocals cut from the vocal
            // pitch tracker. Each layer can be switched off.
            let now_frame = a.now_frame();
            let deep = a.deep_at(now_frame);
            let source: Vec<crate::music::NoteEvent> = if deep {
                let base = m.base_frame;
                let to_hop = |f: u64| f.saturating_sub(base) / crate::music::HOP as u64;
                let shown = |stem: usize| match stem {
                    STEM_VOCALS => self.show_vocals && self.vocal_notes == VocalNotes::Model,
                    STEM_BASS => self.show_bass,
                    STEM_GUITAR => self.show_guitar,
                    STEM_PIANO => self.show_piano,
                    _ => self.show_other,
                };
                let mut v: Vec<crate::music::NoteEvent> = a
                    .deep
                    .notes
                    .iter()
                    .filter(|n| shown(n.stem))
                    .map(|n| crate::music::NoteEvent {
                        midi: n.midi,
                        start_hop: to_hop(n.start),
                        end_hop: Some(to_hop(n.end)),
                        strength: n.amp.clamp(0.0, 1.0),
                        stem: Some(n.stem),
                    })
                    .collect();
                if self.show_vocals && self.vocal_notes == VocalNotes::Pitch {
                    // Vocal pitch cut into notes with vibrato averaged out (same as the Pitch view).
                    let pts: Vec<crate::music::Pitch> = a.deep.vocals.iter().map(|&(_, f0, c)| crate::music::Pitch { f0, confidence: c }).collect();
                    let center = crate::music::pitch_center(&pts, 100.0, self.vocal_confidence, 180.0, 60.0);
                    for seg in crate::music::segment_notes(&center, 100.0, 0.6, 60.0, 80.0, 180.0) {
                        let conf = a.deep.vocals.range(seg.start..seg.end).map(|p| p.2).sum::<f32>() / (seg.end - seg.start).max(1) as f32;
                        v.push(crate::music::NoteEvent {
                            midi: seg.midi,
                            start_hop: to_hop(a.deep.vocals[seg.start].0),
                            end_hop: Some(to_hop(a.deep.vocals[seg.end - 1].0 + 480)),
                            strength: (conf * 2.0).clamp(0.3, 1.0),
                            stem: Some(STEM_VOCALS),
                        });
                    }
                }
                v
            } else {
                m.note_history.iter().chain(m.notes_on.iter()).copied().collect()
            };
            let source = steady_notes(source, (self.merge_gap_ms / 1000.0 * m.hop_rate) as u64, (self.min_note_ms / 1000.0 * m.hop_rate) as u64, now);
            // Falling: what comes next (now .. now + span) instead of what was played.
            let falling = self.notes_fall && deep && a.deep.file.is_some();
            if falling {
                for n in &source {
                    let end = n.end_hop.unwrap_or(u64::MAX);
                    if (n.start_hop as f64) <= now + span as f64 && end as f64 >= now {
                        hist.push(*n);
                        if n.start_hop as f64 <= now {
                            on.push(crate::music::NoteEvent { end_hop: None, ..*n });
                        }
                    }
                }
            }
            for n in source.iter().filter(|_| !falling) {
                if n.start_hop as f64 > now || n.end_hop.unwrap_or(u64::MAX) < first {
                    continue;
                }
                if n.end_hop.is_none_or(|e| e as f64 >= now) {
                    on.push(crate::music::NoteEvent { end_hop: None, ..*n });
                } else {
                    hist.push(*n);
                }
            }
            // Chords over the roll window (plus a little before, for smoothing).
            let settings = crate::chords::Settings { rich: self.rich_chords, stickiness: self.chord_stickiness };
            let chords = if self.show_chords && self.mode == Mode::Notes && deep && a.deep.beats.len() >= 4 {
                // One chord per beat at most, between the model's (or the study grid's) beats.
                // File mode looks further ahead (everything is known); Deep mode as far as
                // results go.
                let rate = crate::audio::DEEP_RATE as f64;
                let back = ((self.roll_secs as f64 + 2.0) * rate) as u64;
                let ahead = if a.deep.file.is_some() {
                    let secs = if falling { CHORD_AHEAD_FILE_SECS.max(self.roll_secs as f64 + 1.0) } else { CHORD_AHEAD_FILE_SECS };
                    (secs * rate) as u64
                } else {
                    a.deep.stems_end.saturating_sub(now_frame).min((CHORD_AHEAD_DEEP_SECS * rate) as u64)
                };
                let (lo, hi) = (now_frame.saturating_sub(back), now_frame + ahead);
                let beats: Vec<u64> = a.deep.beats.iter().map(|b| b.0).filter(|&f| f >= lo && f <= hi).collect();
                let mut frames = vec![crate::chords::ChromaFrame::default(); beats.len().saturating_sub(1)];
                if !frames.is_empty() {
                    let (b0, b1) = (beats[0], beats[beats.len() - 1]);
                    // Instruments and bass notes (vocals are melody, not harmony).
                    for n in a.deep.notes.iter().filter(|n| n.stem != STEM_VOCALS && n.end > b0 && n.start < b1) {
                        let pc = n.midi.rem_euclid(12) as usize;
                        let first = beats.partition_point(|&b| b <= n.start).saturating_sub(1);
                        for k in first..frames.len() {
                            if beats[k] >= n.end {
                                break;
                            }
                            let overlap = n.end.min(beats[k + 1]).saturating_sub(n.start.max(beats[k])) as f32 / rate as f32;
                            let f = &mut frames[k];
                            if n.stem == STEM_BASS { f.bass[pc] += overlap * n.amp } else { f.treble[pc] += overlap * n.amp }
                        }
                    }
                }
                let to_hop = |f: u64| f.saturating_sub(m.base_frame) / crate::music::HOP as u64;
                crate::chords::spans(&frames, &settings, 1, CHORD_MIN_SCORE)
                    .into_iter()
                    .map(|sp| (to_hop(beats[sp.start]), to_hop(beats[sp.end]), sp.chord))
                    .collect::<Vec<_>>()
            } else if self.show_chords && self.mode == Mode::Notes {
                let win = (0.2 * m.hop_rate).max(1.0) as u64;
                let span = ((self.roll_secs + 2.0) * m.hop_rate) as u64;
                // Deep mode: also look up to 1.5 s ahead (already analyzed, not yet heard), so the
                // smoothing works in both directions.
                let ahead = if deep {
                    let stems_end_hop = a.deep.stems_end.saturating_sub(m.base_frame) / crate::music::HOP as u64;
                    (stems_end_hop as f64 - now).clamp(0.0, 1.5 * m.hop_rate as f64) as u64
                } else {
                    0
                };
                let k_end = (now as u64 + ahead) / win + 1;
                let k_start = k_end.saturating_sub(span / win + 1);
                let mut frames = vec![crate::chords::ChromaFrame::default(); (k_end - k_start) as usize];
                if deep {
                    // Instruments and bass notes (vocals are melody, not harmony).
                    let base = m.base_frame;
                    let hop = crate::music::HOP as u64;
                    for n in a.deep.notes.iter().filter(|n| n.stem != STEM_VOCALS) {
                        let (s0, e0) = (n.start.saturating_sub(base) / hop, n.end.saturating_sub(base) / hop);
                        for k in (s0 / win).max(k_start)..((e0 / win) + 1).min(k_end) {
                            let overlap = e0.min((k + 1) * win).saturating_sub(s0.max(k * win)) as f32;
                            let f = &mut frames[(k - k_start) as usize];
                            let pc = n.midi.rem_euclid(12) as usize;
                            if n.stem == STEM_BASS { f.bass[pc] += overlap * n.amp } else { f.treble[pc] += overlap * n.amp }
                        }
                    }
                } else {
                    let len = ((k_end - k_start) * win) as usize;
                    let chroma = m.recent(&m.chroma_hist, now, len);
                    let bass = m.recent(&m.bass, now, len);
                    let first = (now as u64 + 1).saturating_sub(chroma.len() as u64);
                    for (i, (c, b)) in chroma.iter().zip(bass.iter().chain(std::iter::repeat(&crate::music::Pitch::default()))).enumerate() {
                        let k = (first + i as u64) / win;
                        if k < k_start || k >= k_end {
                            continue;
                        }
                        let f = &mut frames[(k - k_start) as usize];
                        for p in 0..12 {
                            f.treble[p] += c[p];
                        }
                        if b.f0 > 0.0 && b.confidence > 0.4 {
                            f.bass[hz_to_midi(b.f0).round().rem_euclid(12.0) as usize] += 1.0;
                        }
                    }
                }
                // Chords last at least ~0.6 s, and only clear matches are shown.
                crate::chords::spans(&frames, &settings, 3, CHORD_MIN_SCORE)
                    .into_iter()
                    .map(|sp| ((k_start + sp.start as u64) * win, (k_start + sp.end as u64) * win, sp.chord))
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            // Beat lines over the roll window: (hop, starts a bar, bar number if known).
            let mut beat_lines = Vec::new();
            if self.show_beats && self.mode == Mode::Notes && deep {
                let rate = crate::audio::DEEP_RATE as f64;
                let span_f = (self.roll_secs as f64 * rate) as u64;
                let (lo, hi) = if falling { (now_frame, now_frame + span_f) } else { (now_frame.saturating_sub(span_f), now_frame) };
                let to_hop = |f: u64| f.saturating_sub(m.base_frame) as f64 / crate::music::HOP as f64;
                for &(f, down) in a.deep.beats.iter().filter(|b| b.0 >= lo && b.0 <= hi) {
                    let bar = if down { a.deep.grid.as_ref().and_then(|g| g.position(f)).map(|p| p.0) } else { None };
                    beat_lines.push((to_hop(f), down, bar));
                }
            }
            (on, hist, now, m.hop_rate.max(1.0), chords, falling, beat_lines)
        };
        if self.mode == Mode::Notes {
            // Note strength (0..1) mapped onto the dB scale so the same lighting code applies.
            for n in &notes_on {
                if let Some(v) = now.get_mut((n.midi - low) as usize) {
                    *v = self.db_min + (self.db_max - self.db_min) * n.strength.clamp(0.0, 1.0);
                }
            }
        } else if rate > 0 && !rt.frames.is_empty() {
            let pad = n_fft.saturating_sub(rt.frames.len());
            let input = std::iter::repeat_n(0.0, pad).chain(rt.frames.iter().map(|f| 0.5 * (f[0] + f[1])));
            rt.analyzer.as_mut().expect("created").magnitudes_db(input, &mut rt.mags);
            let bin_hz = rate as f32 / n_fft as f32;
            for (i, v) in now.iter_mut().enumerate() {
                let m = (low + i as i32) as f32;
                *v = fft::span_db(&rt.mags, bin_hz, midi_to_hz(m - 0.5), midi_to_hz(m + 0.5)) + auto;
            }
            if self.peaks_only {
                let raw = now.clone();
                for i in 0..n_keys {
                    let l = if i > 0 { raw[i - 1] } else { f32::MIN };
                    let r = raw.get(i + 1).copied().unwrap_or(f32::MIN);
                    if raw[i] < l || raw[i] < r {
                        now[i] = self.db_min - 1.0;
                    }
                }
            }
        }
        let fall = self.release_db_per_s * dt;
        for (lv, v) in rt.level.iter_mut().zip(&now) {
            *lv = v.max(*lv - fall).max(self.db_min - 1.0);
        }
        let range = (self.db_max - self.db_min).max(1.0);
        let t_of = |db: f32| ((db - self.db_min) / range).clamp(0.0, 1.0);

        // Layout: keyboard along the bottom, bars above.
        let kb_h = (rect.height() * 0.22).clamp(24.0, 90.0);
        let label_h = if self.show_labels { theme.style.font_size * 0.9 } else { 0.0 };
        let kb = Rect::from_min_max(pos2(rect.left(), rect.bottom() - kb_h - label_h), pos2(rect.right(), rect.bottom() - label_h));
        let bars_rect = Rect::from_min_max(rect.min, pos2(rect.right(), kb.top() - 3.0));
        let (keys, whites) = key_layout(low, high);
        let unit = kb.width() / whites;

        if self.mode == Mode::Notes && bars_rect.height() > 8.0 {
            // Piano roll: each note is a bar rising from its key (the newest touch the keys), or
            // falling toward it (File / Study: what's coming reaches the keys when it's heard).
            let size = size_px(bars_rect, ppp);
            let span = (self.roll_secs * hop_rate) as f64;
            // Height on the roll (0 = at the keys, 1 = top) of a moment in time.
            let age = |t: f64| -> f64 { if falling { (t - now_hop) / span } else { (now_hop - t) / span } };
            // Beat lines behind the notes: bar starts stronger, with their number.
            {
                let p = ui.painter_at(bars_rect);
                for &(t, bar_start, number) in &beat_lines {
                    let y = bars_rect.bottom() - age(t) as f32 * bars_rect.height();
                    let (w, a) = if bar_start { (1.5, BAR_LINE_ALPHA) } else { (1.0, BEAT_LINE_ALPHA) };
                    p.hline(bars_rect.x_range(), y, Stroke::new(w, theme.colors.grid.c32().gamma_multiply(a)));
                    if let Some(n) = number {
                        p.text(
                            pos2(bars_rect.left() + 4.0, y - 2.0),
                            egui::Align2::LEFT_BOTTOM,
                            format!("{n}"),
                            egui::FontId::proportional(theme.style.font_size * 0.7),
                            theme.colors.text_dim.c32(),
                        );
                    }
                }
            }
            let key_x = |m: i32| keys.iter().find(|k| k.0 == m).map(|&(_, x0, x1)| (x0 / whites, x1 / whites));
            // Falling: `history` already holds everything on screen (sounding notes too).
            let all: Vec<crate::music::NoteEvent> =
                if falling { history.clone() } else { history.iter().chain(notes_on.iter()).copied().collect() };
            // Color by part: where parts play the same note at once, split the note's column so
            // each part keeps its own color.
            let bars = split_parts(&all, now_hop, color_by == NoteColor::Part)
                .into_iter()
                .filter_map(|seg| {
                    let n = &all[seg.note];
                    let (k0, k1) = key_x(n.midi)?;
                    let pad = 0.08 * (k1 - k0);
                    let w = (k1 - k0 - 2.0 * pad) / seg.count as f32;
                    let x0 = k0 + pad + w * seg.slice as f32;
                    let (a0, a1) = if falling { (age(seg.start), age(seg.end)) } else { (age(seg.end), age(seg.start)) };
                    let (y0, y1) = (-1.0 + 2.0 * a0 as f32, -1.0 + 2.0 * a1 as f32);
                    // Split pieces always show their part's color (else they'd blend together).
                    let mut c = match chord_of(&chords, n, now_hop) {
                        Some(ch) if chord_color && seg.count == 1 => theme.notes[ch.root].f32(),
                        _ => note_color(color_by, n, theme).f32(),
                    };
                    c[3] *= 0.45 + 0.55 * n.strength.clamp(0.0, 1.0);
                    // A clear gap between split pieces keeps the parts apart.
                    let gap = if seg.count > 1 { (SPLIT_GAP_PX / size[0] as f32).min(0.3 * w) } else { 0.0 };
                    let x1 = x0 + w - gap;
                    let x0 = x0 + if seg.slice > 0 { gap } else { 0.0 };
                    Some(Bar { rect: [-1.0 + 2.0 * x0, y0, -1.0 + 2.0 * x1, y1.max(y0 + 2.0 / size[1] as f32)], color: c })
                })
                .collect();
            let layers = vec![Layer::Bars(BarBatch { bars, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 })];
            let fx = self.fx.params(ui, theme, theme.piano.glow);
            ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(bars_rect, SceneCallback { id, size, fx, layers }));
            // Chord notes: a dot where each note joins the chord it belongs to.
            let painter_roll = ui.painter_at(bars_rect);
            for n in &all {
                let Some(chord) = chord_of(&chords, n, now_hop) else { continue };
                let Some((x0, x1)) = key_x(n.midi) else { continue };
                let start = chords
                    .iter()
                    .find(|c| c.2 == chord && (c.0 as f64) < n.end_hop.map_or(now_hop, |e| e as f64) && c.1 as f64 > n.start_hop as f64)
                    .map_or(n.start_hop as f64, |c| (c.0 as f64).max(n.start_hop as f64));
                let h = age(start) as f32;
                if !(0.0..=1.0).contains(&h) {
                    continue;
                }
                let x = bars_rect.left() + (x0 + x1) * 0.5 * bars_rect.width();
                let y = bars_rect.bottom() - h * bars_rect.height() + if falling { 3.0 } else { -3.0 };
                painter_roll.circle(
                    pos2(x, y),
                    ((x1 - x0) * bars_rect.width() * 0.22).clamp(1.5, 4.0),
                    theme.notes[chord.root].c32(),
                    Stroke::new(1.0, theme.colors.background.c32()),
                );
            }
            if let Some(&(_, _, chord)) = chords.iter().find(|c| (c.0 as f64) <= now_hop && (c.1 as f64) >= now_hop) {
                ui.painter_at(bars_rect).text(
                    bars_rect.right_top() + egui::vec2(-8.0, 4.0),
                    egui::Align2::RIGHT_TOP,
                    chord.name(),
                    egui::FontId::proportional(theme.style.font_size * 2.0),
                    theme.notes[chord.root].c32(),
                );
            }
        } else if self.show_bars && bars_rect.height() > 8.0 {
            let size = size_px(bars_rect, ppp);
            let bars = keys
                .iter()
                .enumerate()
                .map(|(i, &(m, x0, x1))| {
                    let t = t_of(rt.level[i]);
                    let cx_ = (x0 + x1) * 0.5 / whites;
                    let w = 0.6 / whites;
                    let mut c = theme.notes[m.rem_euclid(12) as usize].f32();
                    c[3] *= 0.35 + 0.65 * t;
                    let y1 = -1.0 + 2.0 * t;
                    Bar { rect: [-1.0 + 2.0 * (cx_ - w * 0.5), -1.0, -1.0 + 2.0 * (cx_ + w * 0.5), y1], color: c }
                })
                .collect();
            let layers = vec![Layer::Bars(BarBatch { bars, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 })];
            let fx = self.fx.params(ui, theme, theme.piano.glow);
            ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(bars_rect, SceneCallback { id, size, fx, layers }));
        }

        // Keyboard: white keys first, black keys on top.
        let painter = ui.painter_at(rect);
        let outline = Stroke::new(1.0, theme.colors.grid.c32());
        // Key color: the strongest sounding note on that key decides (note or part color).
        let key_note = |m: i32| notes_on.iter().filter(|n| n.midi == m).max_by(|a, b| a.strength.total_cmp(&b.strength));
        let lit = |base: Color32, m: i32, t: f32| -> Color32 {
            let note = match (mode, key_note(m)) {
                (Mode::Notes, Some(n)) => note_color(color_by, n, theme).c32(),
                _ => theme.notes[m.rem_euclid(12) as usize].c32(),
            };
            base.lerp_to_gamma(note, t.powf(1.6))
        };
        for black in [false, true] {
            for (i, &(m, x0, x1)) in keys.iter().enumerate() {
                if is_black_key(m) != black {
                    continue;
                }
                let r = if black {
                    Rect::from_min_max(pos2(kb.left() + x0 * unit, kb.top()), pos2(kb.left() + x1 * unit, kb.top() + kb.height() * 0.62))
                } else {
                    Rect::from_min_max(pos2(kb.left() + x0 * unit + 0.5, kb.top()), pos2(kb.left() + x1 * unit - 0.5, kb.bottom()))
                };
                let base = if black { theme.piano.black.c32() } else { theme.piano.white.c32() };
                let radius = (unit * 0.15).min(3.0);
                // Color by part with several parts on this key: one stripe per part.
                let mut parts: Vec<(usize, f32)> = Vec::new();
                if mode == Mode::Notes && color_by == NoteColor::Part {
                    for n in notes_on.iter().filter(|n| n.midi == m) {
                        let st = n.stem.unwrap_or(usize::MAX);
                        match parts.iter_mut().find(|p| p.0 == st) {
                            Some(p) => p.1 = p.1.max(n.strength),
                            None => parts.push((st, n.strength)),
                        }
                    }
                    parts.sort_by_key(|p| p.0);
                }
                if parts.len() > 1 {
                    painter.rect(r, radius, base, outline, egui::StrokeKind::Inside);
                    let t = t_of(rt.level[i]).powf(1.6);
                    let inner = r.shrink(1.0);
                    let w = inner.width() / parts.len() as f32;
                    for (k, &(st, _)) in parts.iter().enumerate() {
                        let col = if st == usize::MAX { theme.notes[m.rem_euclid(12) as usize] } else { theme.stems.color(st) };
                        let stripe = Rect::from_min_max(pos2(inner.left() + w * k as f32, inner.top()), pos2(inner.left() + w * (k + 1) as f32, inner.bottom()));
                        painter.rect_filled(stripe, 0.0, base.lerp_to_gamma(col.c32(), t));
                    }
                } else {
                    painter.rect(r, radius, lit(base, m, t_of(rt.level[i])), outline, egui::StrokeKind::Inside);
                }
                if self.show_labels && m.rem_euclid(12) == 0 {
                    painter.text(
                        pos2(r.center().x, rect.bottom()),
                        egui::Align2::CENTER_BOTTOM,
                        note_name(m),
                        egui::FontId::proportional(theme.style.font_size * 0.7),
                        theme.colors.text_dim.c32(),
                    );
                }
            }
        }
        // Dots on the keys of sounding notes that belong to the current chord.
        for n in &notes_on {
            let Some(chord) = chord_of(&chords, n, now_hop) else { continue };
            let Some(&(m, x0, x1)) = keys.iter().find(|k| k.0 == n.midi) else { continue };
            let x = kb.left() + (x0 + x1) * 0.5 * unit;
            let y = if is_black_key(m) { kb.top() + kb.height() * 0.48 } else { kb.bottom() - kb.height() * 0.15 };
            painter.circle(pos2(x, y), (unit * 0.16).clamp(1.5, 4.0), theme.notes[chord.root].c32(), Stroke::new(1.0, theme.colors.background.c32()));
        }
        // Speed readout briefly after scrolling.
        let changed: Option<f64> = ui.data(|d| d.get_temp(resp.id.with("roll_changed")));
        if let Some(t) = changed
            && ui.input(|i| i.time) - t < 1.5
        {
            painter.text(
                rect.left_top() + egui::vec2(6.0, 4.0),
                egui::Align2::LEFT_TOP,
                format!("Roll {:.2} s", self.roll_secs),
                egui::FontId::proportional(theme.style.font_size * 0.8),
                theme.colors.text_dim.c32(),
            );
        }
        resp
    }
}

/// Deep / file mode chords look this far ahead of "now" (seconds; smoothing in both directions).
const CHORD_AHEAD_DEEP_SECS: f64 = 1.5;
const CHORD_AHEAD_FILE_SECS: f64 = 4.0;
/// Average match a chord needs to be shown (below: no chord rather than a guess).
const CHORD_MIN_SCORE: f32 = 0.75;
/// Beat / bar line strength on the roll (times the theme's grid color).
const BEAT_LINE_ALPHA: f32 = 0.35;
const BAR_LINE_ALPHA: f32 = 0.9;
/// Gap between the pieces of a note split by part (pixels).
const SPLIT_GAP_PX: f32 = 2.0;

/// A piece of a roll note: `[start, end)` in hops, drawn in column `slice` of `count`.
struct Segment {
    note: usize,
    start: f64,
    end: f64,
    slice: usize,
    count: usize,
}

/// Cut notes into segments. With `split`, where notes of different parts (stems) sound on the
/// same key at once, each part gets its own column of the key for that stretch.
fn split_parts(notes: &[crate::music::NoteEvent], now: f64, split: bool) -> Vec<Segment> {
    let end_of = |n: &crate::music::NoteEvent| n.end_hop.map_or(now, |e| e as f64);
    let whole = |i: usize, n: &crate::music::NoteEvent| Segment { note: i, start: n.start_hop as f64, end: end_of(n), slice: 0, count: 1 };
    if !split {
        return notes.iter().enumerate().map(|(i, n)| whole(i, n)).collect();
    }
    let mut out = Vec::with_capacity(notes.len());
    let mut by_key: std::collections::BTreeMap<i32, Vec<usize>> = Default::default();
    for (i, n) in notes.iter().enumerate() {
        by_key.entry(n.midi).or_default().push(i);
    }
    for idx in by_key.values() {
        let parts = |ids: &[usize]| {
            let mut p: Vec<Option<usize>> = ids.iter().map(|&i| notes[i].stem).collect();
            p.sort();
            p.dedup();
            p
        };
        if idx.len() == 1 || parts(idx).len() == 1 {
            out.extend(idx.iter().map(|&i| whole(i, &notes[i])));
            continue;
        }
        // Elementary intervals between all note starts and ends on this key.
        let mut cuts: Vec<f64> = idx.iter().flat_map(|&i| [notes[i].start_hop as f64, end_of(&notes[i])]).collect();
        cuts.sort_by(|a, b| a.total_cmp(b));
        cuts.dedup();
        let first = out.len();
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let active: Vec<usize> = idx.iter().copied().filter(|&i| notes[i].start_hop as f64 <= a && end_of(&notes[i]) >= b).collect();
            let p = parts(&active);
            for &i in &active {
                let slice = p.iter().position(|s| *s == notes[i].stem).unwrap_or(0);
                // Continue the note's previous piece when the split didn't change.
                if let Some(prev) = out[first..].iter_mut().rev().find(|s| s.note == i)
                    && prev.end == a
                    && prev.slice == slice
                    && prev.count == p.len()
                {
                    prev.end = b;
                    continue;
                }
                out.push(Segment { note: i, start: a, end: b, slice, count: p.len() });
            }
        }
        // Notes with no length yet (just started) still get drawn.
        for &i in idx {
            if !out[first..].iter().any(|s| s.note == i) {
                out.push(whole(i, &notes[i]));
            }
        }
    }
    out
}

/// The chord a note belongs to: the chord it overlaps most whose notes include the note's.
fn chord_of(chords: &[(u64, u64, crate::chords::Chord)], n: &crate::music::NoteEvent, now: f64) -> Option<crate::chords::Chord> {
    let (s, e) = (n.start_hop as f64, n.end_hop.map_or(now, |e| e as f64));
    chords
        .iter()
        .filter(|c| (c.0 as f64) < e && (c.1 as f64) > s)
        .max_by(|a, b| {
            let ov = |c: &&(u64, u64, crate::chords::Chord)| e.min(c.1 as f64) - s.max(c.0 as f64);
            ov(a).total_cmp(&ov(b))
        })
        .map(|c| c.2)
        .filter(|c| c.tones().any(|t| t == n.midi.rem_euclid(12) as usize))
}

/// Steadier notes for display: join same-pitch (and same-part) notes separated by small gaps,
/// then drop very short ones. Notes still sounding (no end) are kept regardless of length.
fn steady_notes(mut notes: Vec<crate::music::NoteEvent>, merge_gap: u64, min_len: u64, now: f64) -> Vec<crate::music::NoteEvent> {
    notes.sort_by_key(|n| (n.stem, n.midi, n.start_hop));
    let mut out: Vec<crate::music::NoteEvent> = Vec::with_capacity(notes.len());
    for n in notes {
        if let Some(last) = out.last_mut()
            && last.midi == n.midi
            && last.stem == n.stem
            && n.start_hop <= last.end_hop.unwrap_or(u64::MAX).saturating_add(merge_gap)
        {
            last.end_hop = match (last.end_hop, n.end_hop) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            };
            last.strength = last.strength.max(n.strength);
            continue;
        }
        out.push(n);
    }
    out.retain(|n| match n.end_hop {
        Some(e) => e.saturating_sub(n.start_hop) >= min_len || (e as f64) >= now,
        None => true,
    });
    out
}

fn note_color(color_by: NoteColor, n: &crate::music::NoteEvent, theme: &crate::theme::Theme) -> crate::theme::Color {
    match (color_by, n.stem) {
        (NoteColor::Part, Some(stem)) => theme.stems.color(stem),
        _ => theme.notes[n.midi.rem_euclid(12) as usize],
    }
}

impl Piano {
    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Piano");
        if self.mode == Mode::Notes {
            slider(ui, "Speed (roll length)", &mut self.roll_secs, 0.5..=20.0, " s", 0.25)
                .on_hover_text("How much time the roll shows. Shorter = notes move faster. You can also scroll over the roll.");
            let file = super::file_on(ui.ctx());
            ui.add_enabled(file, egui::Checkbox::new(&mut self.notes_fall, "Notes fall toward the keys"))
                .on_hover_text("File / Study mode: show what's coming, reaching the keys as it's heard.")
                .on_disabled_hover_text("Only in File / Study mode (the song is known ahead).");
            ui.checkbox(&mut self.show_beats, "Beat and bar lines").on_hover_text("Lines at each beat, stronger at bar starts (numbered in File / Study).");
        }
        super::choice(ui, "Show", &mut self.mode, &[(Mode::Notes, "Detected notes + roll"), (Mode::Spectrum, "Spectrum on keys")]);
        if self.mode == Mode::Notes {
            let deep = super::deep_on(ui.ctx());
            ui.label(if deep { "Deep mode parts" } else { "Deep mode parts (Deep is off)" });
            ui.add_enabled_ui(deep, |ui| {
                ui.checkbox(&mut self.show_vocals, "  Vocals");
                ui.add_enabled_ui(self.show_vocals, |ui| {
                    choice(ui, "    Vocal notes from", &mut self.vocal_notes, &[(VocalNotes::Pitch, "Vocal pitch (most accurate)"), (VocalNotes::Model, "Note model")]);
                    if self.vocal_notes == VocalNotes::Pitch {
                        slider(ui, "    Vocal confidence", &mut self.vocal_confidence, 0.0..=1.0, "", 0.01)
                            .on_hover_text("How sure the vocal pitch tracker must be. Lower shows more of the singing.");
                    }
                });
                ui.checkbox(&mut self.show_bass, "  Bass");
                ui.checkbox(&mut self.show_guitar, "  Guitar").on_hover_text("Needs the 6-stem model (Settings → Deep mode).");
                ui.checkbox(&mut self.show_piano, "  Piano").on_hover_text("Needs the 6-stem model (Settings → Deep mode).");
                ui.checkbox(&mut self.show_other, "  Other instruments");
                choice(ui, "Color by", &mut self.color_by, &[(NoteColor::Note, "Note (C, C#, …)"), (NoteColor::Part, "Part (vocals / bass / guitar / …)")]);
                ui.checkbox(&mut self.show_chords, "Chords");
                ui.add_enabled_ui(self.show_chords, |ui| {
                    ui.checkbox(&mut self.rich_chords, "  7th, dim and sus chords");
                    ui.add_enabled(self.color_by == NoteColor::Part, egui::Checkbox::new(&mut self.chord_note_color, "  Chord notes in the chord's color"))
                        .on_hover_text("With Color by: Part, notes that belong to the current chord get the chord's color.");
                    slider(ui, "  Chord steadiness", &mut self.chord_stickiness, 0.0..=0.5, "", 0.01)
                        .on_hover_text("Higher = chords change less often (passing notes ignored).");
                });
                slider(ui, "  Join gaps under", &mut self.merge_gap_ms, 0.0..=500.0, " ms", 10.0)
                    .on_hover_text("Same-pitch notes with a shorter gap become one note: steadier, easier to read.");
                slider(ui, "  Shortest note", &mut self.min_note_ms, 0.0..=400.0, " ms", 10.0).on_hover_text("Hide blips shorter than this.");
            });
        }
        slider(ui, "Lowest key", &mut self.low_key, 21.0..=84.0, "", 1.0).on_hover_text(note_name(self.low_key.round() as i32));
        slider(ui, "Highest key", &mut self.high_key, 48.0..=108.0, "", 1.0).on_hover_text(note_name(self.high_key.round() as i32));
        if self.mode == Mode::Spectrum {
            self.source.choice(ui);
        }
        ui.add_enabled_ui(self.mode == Mode::Spectrum, |ui| ui.checkbox(&mut self.peaks_only, "Strongest notes only"))
            .inner
            .on_hover_text("Light a key only when it's louder than both neighbors.");
        ui.add_enabled(self.mode == Mode::Spectrum, egui::Checkbox::new(&mut self.show_bars, "Bars above keys"));
        ui.checkbox(&mut self.show_labels, "C labels");
        ui.checkbox(&mut self.auto_gain, "Auto gain").on_hover_text("Follow the song's loudness (Settings in the top bar).");
        slider(ui, "Floor", &mut self.db_min, -120.0..=-30.0, " dB", 3.0);
        slider(ui, "Ceiling", &mut self.db_max, -40.0..=10.0, " dB", 3.0);
        slider(ui, "Release", &mut self.release_db_per_s, 5.0..=200.0, " dB/s", 5.0);
        let mut log2 = self.fft_log2 as f32;
        slider(ui, "FFT size (2^n)", &mut log2, 12.0..=fft::MAX_LOG2 as f32, "", 1.0)
            .on_hover_text("Bass notes need large FFTs to tell apart; 14 = 16384 samples.");
        self.fft_log2 = log2.round() as u32;
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Piano::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::NoteEvent;

    fn note(midi: i32, s: u64, e: u64, stem: usize) -> NoteEvent {
        NoteEvent { midi, start_hop: s, end_hop: Some(e), strength: 1.0, stem: Some(stem) }
    }

    #[test]
    fn overlapping_parts_split_the_key() {
        // Vocals 0..100 and other 50..150 on the same key; bass elsewhere.
        let notes = [note(60, 0, 100, 3), note(60, 50, 150, 2), note(40, 0, 100, 1)];
        let segs = split_parts(&notes, 200.0, true);
        let of = |i: usize| segs.iter().filter(|s| s.note == i).map(|s| (s.start, s.end, s.slice, s.count)).collect::<Vec<_>>();
        assert_eq!(of(0), [(0.0, 50.0, 0, 1), (50.0, 100.0, 1, 2)]);
        assert_eq!(of(1), [(50.0, 100.0, 0, 2), (100.0, 150.0, 0, 1)]);
        assert_eq!(of(2), [(0.0, 100.0, 0, 1)]);
        assert_eq!(split_parts(&notes, 200.0, false).len(), 3);
    }
}
