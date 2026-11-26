//! Pitch trace on a piano-roll grid, with a tuner readout (note name and cents).
//!
//! Monophonic: works best on a solo voice or instrument; on full mixes it follows whichever
//! sound is most periodic (often the bass or the lead vocal).

use egui::{Align2, FontId, Rect, Response, Sense, Stroke, Ui, pos2};
use serde::{Deserialize, Serialize};

use super::{FxSettings, ViewCtx, hz_to_midi, is_black_key, note_name, slider};
use crate::gpu::bars::{Bar, BarBatch};
use crate::music::Pitch;
use crate::gpu::lines::LineBatch;
use crate::gpu::{Layer, SceneCallback, size_px};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    /// The singer (Deep: pitch of the vocal stem; otherwise the mix's center melody).
    #[serde(alias = "Melody")]
    Vocals,
    /// Bass line (Deep: pitch of the bass stem).
    Bass,
    /// Lead melody of the instruments (Deep: the highest instrument note at each moment).
    Lead,
    /// Guitar melody (Deep, 6-stem model: the highest guitar note at each moment).
    Guitar,
    /// Piano melody (Deep, 6-stem model: the highest piano note at each moment).
    Piano,
    /// Whole-mix single-pitch detector: for a solo voice or instrument.
    Solo,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PitchView {
    pub source: Source,
    /// Fit the note range to what's being played.
    pub auto_range: bool,
    #[serde(skip)]
    range: Option<(f32, f32)>,
    pub low_note: f32,
    pub high_note: f32,
    pub history_secs: f32,
    /// Hide pitch estimates less certain than this.
    pub min_confidence: f32,
    pub show_tuner: bool,
    /// Draw each held note as a bar in its lane (like a piano roll) under the pitch curve.
    pub note_bars: bool,
    /// Shortest held pitch drawn as a note bar.
    pub min_note_ms: f32,
    /// Pitch is averaged over this window before deciding notes, so vibrato doesn't split
    /// or flip them (about one vibrato cycle).
    pub vibrato_smooth_ms: f32,
    /// How far (semitones) the averaged pitch must move to start a new note.
    pub note_change: f32,
    pub fx: FxSettings,
}

impl Default for PitchView {
    fn default() -> Self {
        PitchView {
            source: Source::Vocals,
            auto_range: true,
            range: None,
            low_note: 36.0,
            high_note: 84.0,
            history_secs: 8.0,
            min_confidence: 0.05,
            show_tuner: true,
            note_bars: true,
            min_note_ms: 90.0,
            vibrato_smooth_ms: 180.0,
            note_change: 0.6,
            fx: FxSettings::default(),
        }
    }
}

impl PitchView {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 20.0 || rect.height() < 20.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let (mut lo, mut hi) = (self.low_note.round(), self.high_note.round().max(self.low_note.round() + 6.0));
        // `ahead`: pitch just after now. Deep mode already knows it (the audio is delayed), so
        // note decisions near "now" can use it instead of guessing.
        let (pitches, ahead, hop_rate) = {
            let a = cx.analysis.lock();
            let m = &a.music;
            let n = (self.history_secs * m.hop_rate) as usize;
            let now_frame = a.now_frame();
            let deep = a.delay_frames > 0 && a.deep.covers(now_frame);
            let lookahead = now_frame + crate::audio::DEEP_RATE as u64 / 2;
            // A 10 ms pitch line from Deep mode: heard part and the part just ahead.
            let line = |v: &std::collections::VecDeque<(u64, f32, f32)>| -> (Vec<Pitch>, Vec<Pitch>, f32) {
                let to_pitch = |&(_, f0, c): &(u64, f32, f32)| Pitch { f0, confidence: c };
                let heard: Vec<Pitch> = v.iter().filter(|p| p.0 <= now_frame).map(to_pitch).collect();
                let ahead: Vec<Pitch> = v.iter().filter(|p| p.0 > now_frame && p.0 <= lookahead).map(to_pitch).collect();
                let n = (self.history_secs * 100.0) as usize;
                (heard[heard.len().saturating_sub(n)..].to_vec(), ahead, 100.0)
            };
            match self.source {
                Source::Vocals if deep && !a.deep.vocals.is_empty() => line(&a.deep.vocals),
                Source::Bass if deep && !a.deep.bass.is_empty() => line(&a.deep.bass),
                Source::Lead | Source::Guitar | Source::Piano if deep => {
                    // Skyline: the highest instrument note sounding at each 10 ms step.
                    use crate::ml::{STEM_GUITAR, STEM_OTHER, STEM_PIANO};
                    let step = crate::audio::DEEP_RATE as u64 / 100;
                    let n = (self.history_secs * 100.0) as u64;
                    let stems: &[usize] = match self.source {
                        Source::Guitar => &[STEM_GUITAR],
                        Source::Piano => &[STEM_PIANO],
                        _ => &[STEM_OTHER, STEM_GUITAR, STEM_PIANO],
                    };
                    let notes: Vec<_> = a.deep.notes.iter().filter(|x| stems.contains(&x.stem)).collect();
                    let at = |f: u64| -> Pitch {
                        notes
                            .iter()
                            .filter(|x| x.start <= f && x.end > f)
                            .max_by_key(|x| x.midi)
                            .map_or(Pitch::default(), |x| Pitch { f0: super::midi_to_hz(x.midi as f32), confidence: x.amp.max(0.5) })
                    };
                    let heard = (0..n).rev().filter_map(|k| now_frame.checked_sub(k * step)).map(at).collect();
                    let ahead = (1..=50).map(|k| at(now_frame + k * step)).collect();
                    (heard, ahead, 100.0)
                }
                _ => {
                    let src = match self.source {
                        Source::Vocals | Source::Lead | Source::Guitar | Source::Piano => &m.melody,
                        Source::Bass => &m.bass,
                        Source::Solo => &m.pitch,
                    };
                    (m.recent(src, a.now_hop(), n), Vec::new(), m.hop_rate.max(1.0))
                }
            }
        };

        // Auto range: follow the notes being played (at least an octave, eased).
        if self.auto_range {
            let voiced: Vec<f32> = pitches.iter().filter(|p| p.f0 > 0.0 && p.confidence >= self.min_confidence).map(|p| hz_to_midi(p.f0)).collect();
            if voiced.len() > 10 {
                let mut v = voiced.clone();
                v.sort_by(|a, b| a.total_cmp(b));
                let (p5, p95) = (v[v.len() / 20], v[v.len() * 19 / 20]);
                let (mut want_lo, mut want_hi) = ((p5 - 3.0).floor(), (p95 + 3.0).ceil());
                if want_hi - want_lo < 13.0 {
                    let mid = (want_lo + want_hi) / 2.0;
                    (want_lo, want_hi) = ((mid - 6.5).floor(), (mid + 6.5).ceil());
                }
                let k = 1.0 - (-ui.input(|i| i.stable_dt).clamp(0.0, 0.1) / 1.5).exp();
                let (cl, ch) = self.range.unwrap_or((want_lo, want_hi));
                self.range = Some((cl + (want_lo - cl) * k, ch + (want_hi - ch) * k));
            }
            if let Some((l, h)) = self.range {
                (lo, hi) = (l.round(), h.round().max(l.round() + 6.0));
            }
        }

        // Piano-roll background: darker rows for black keys, labels on C.
        let label_w = theme.style.font_size * 2.2;
        let plot = Rect::from_min_max(pos2(rect.left() + label_w, rect.top()), rect.max);
        let painter = ui.painter_at(rect);
        let row_h = plot.height() / (hi - lo + 1.0);
        let font = FontId::proportional((theme.style.font_size * 0.7).min(row_h * 1.6).max(7.0));
        for m in lo as i32..=hi as i32 {
            let y = plot.bottom() - (m as f32 - lo + 1.0) * row_h;
            let r = Rect::from_min_max(pos2(plot.left(), y), pos2(plot.right(), y + row_h));
            if is_black_key(m) {
                painter.rect_filled(r, 0.0, theme.colors.grid.with_alpha_mul(0.6));
            }
            if m.rem_euclid(12) == 0 {
                painter.hline(plot.x_range(), y + row_h, Stroke::new(1.0, theme.colors.grid.c32()));
                painter.text(pos2(rect.left() + 2.0, y + row_h * 0.5), Align2::LEFT_CENTER, note_name(m), font.clone(), theme.colors.text_dim.c32());
            }
        }

        // Trace: one line per run of the same note, colored by that note.
        let n_total = (self.history_secs * hop_rate) as usize;
        let x_of = |i: usize| -> f32 {
            let age = (pitches.len() - 1 - i) as f32;
            1.0 - 2.0 * age / n_total.max(2) as f32
        };
        let y_of = |midi: f32| -> f32 { -1.0 + 2.0 * ((midi - lo + 0.5) / (hi - lo + 1.0)) };
        let width = theme.pitch.line_width * ppp;
        let mut layers = Vec::new();
        // Notes: average out vibrato, then cut into notes (using the look-ahead too).
        let ext: Vec<Pitch> = pitches.iter().chain(ahead.iter()).copied().collect();
        let center = crate::music::pitch_center(&ext, hop_rate, self.min_confidence, self.vibrato_smooth_ms, 60.0);
        let segments = crate::music::segment_notes(&center, hop_rate, self.note_change, 60.0, self.min_note_ms, self.vibrato_smooth_ms);
        let mut note_at: Vec<Option<i32>> = vec![None; pitches.len()];
        for seg in &segments {
            for slot in note_at.iter_mut().take(seg.end.min(pitches.len())).skip(seg.start) {
                *slot = Some(seg.midi);
            }
        }
        if self.note_bars {
            let row = 2.0 / (hi - lo + 1.0);
            let bars = segments
                .iter()
                .filter(|seg| seg.start < pitches.len())
                .map(|seg| {
                    let mut c = theme.notes[seg.midi.rem_euclid(12) as usize].f32();
                    c[3] *= 0.45;
                    let y0 = -1.0 + (seg.midi as f32 - lo) * row;
                    let last = seg.end.min(pitches.len()).saturating_sub(1);
                    Bar { rect: [x_of(seg.start), y0 + row * 0.1, x_of(last), y0 + row * 0.9], color: c }
                })
                .collect();
            layers.push(Layer::Bars(BarBatch { bars, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 }));
        }
        // Pitch curve (vibrato and all), colored by the note it belongs to.
        let mut run: Option<(i32, LineBatch)> = None;
        let mut prev_midi: Option<f32> = None;
        for (i, p) in pitches.iter().enumerate() {
            let voiced = p.f0 > 0.0 && p.confidence >= self.min_confidence;
            let midi = if voiced { Some(hz_to_midi(p.f0)) } else { None };
            let note = midi.and_then(|m| note_at[i].or(Some(m.round() as i32)));
            let jump = matches!((midi, prev_midi), (Some(a), Some(b)) if (a - b).abs() > 1.5);
            if run.as_ref().map(|r| r.0) != note || jump {
                if let Some((_, batch)) = run.take()
                    && batch.points.len() > 1
                {
                    layers.push(Layer::Lines(batch));
                }
                if let Some(n) = note {
                    let color = theme.notes[n.rem_euclid(12) as usize].f32();
                    let mut b = LineBatch::new(color, width, false);
                    // Continue from the previous point so the curve stays connected.
                    if let (Some(pm), false) = (prev_midi, jump) {
                        b.push(x_of(i.saturating_sub(1)), y_of(pm), p.confidence.max(0.4));
                    }
                    run = Some((n, b));
                }
            }
            if let (Some(m), Some((_, b))) = (midi, run.as_mut()) {
                b.push(x_of(i), y_of(m), (0.4 + 0.6 * p.confidence).min(1.0));
            }
            prev_midi = midi;
        }
        if let Some((_, b)) = run
            && b.points.len() > 1
        {
            layers.push(Layer::Lines(b));
        }
        let fx = self.fx.params(ui, theme, theme.pitch.glow);
        ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(plot, SceneCallback { id, size: size_px(plot, ppp), fx, layers }));

        // Tuner: the current note (vibrato averaged out), cents off it, and vibrato depth.
        let last = pitches.len().checked_sub(1);
        if self.show_tuner
            && let Some(i) = last
            && let (Some(n), Some(c)) = (note_at[i], center[i])
        {
            let cents = (c - n as f32) * 100.0;
            let window = (0.6 * hop_rate) as usize;
            let dev: Vec<f32> = (i.saturating_sub(window)..=i)
                .filter_map(|k| {
                    let p = pitches[k];
                    (p.f0 > 0.0).then_some(())?;
                    Some((hz_to_midi(p.f0) - center[k]?) * 100.0)
                })
                .collect();
            let depth = if dev.len() > 5 { (dev.iter().map(|d| d * d).sum::<f32>() / dev.len() as f32).sqrt() * std::f32::consts::SQRT_2 } else { 0.0 };
            let color = theme.notes[n.rem_euclid(12) as usize].c32();
            let big = FontId::proportional(theme.style.font_size * 2.0);
            let pos = plot.right_top() + egui::vec2(-8.0, 6.0);
            painter.text(pos, Align2::RIGHT_TOP, note_name(n), big.clone(), color);
            let mut info = format!("{cents:+.0}¢");
            if depth > 15.0 {
                info += &format!("  vibrato ±{depth:.0}¢");
            }
            painter.text(pos + egui::vec2(0.0, big.size + 2.0), Align2::RIGHT_TOP, info, FontId::proportional(theme.style.font_size * 0.8), theme.colors.text_dim.c32());
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Pitch");
        super::choice(
            ui,
            "Follow",
            &mut self.source,
            &[
                (Source::Vocals, "Vocals"),
                (Source::Bass, "Bass line"),
                (Source::Lead, "Lead melody (instruments)"),
                (Source::Guitar, "Guitar (Deep, 6 stems)"),
                (Source::Piano, "Piano (Deep, 6 stems)"),
                (Source::Solo, "Solo instrument / voice (whole mix)"),
            ],
        );
        ui.checkbox(&mut self.auto_range, "Auto range").on_hover_text("Fit the note range to what's being played.");
        slider(ui, "Lowest note", &mut self.low_note, 24.0..=72.0, "", 1.0).on_hover_text(note_name(self.low_note.round() as i32));
        slider(ui, "Highest note", &mut self.high_note, 48.0..=96.0, "", 1.0).on_hover_text(note_name(self.high_note.round() as i32));
        slider(ui, "History", &mut self.history_secs, 2.0..=30.0, " s", 1.0);
        slider(ui, "Min confidence", &mut self.min_confidence, 0.0..=1.0, "", 0.01)
            .on_hover_text("How sure the pitch tracker must be before a point is drawn. Low values show more (including breaths and noise); raise it if the line wanders.");
        slider(ui, "Vibrato smoothing", &mut self.vibrato_smooth_ms, 0.0..=400.0, " ms", 10.0)
            .on_hover_text("Notes are decided on the pitch averaged over this window, so vibrato doesn't split or flip them. About one vibrato cycle (150–200 ms) works best.");
        slider(ui, "Note change", &mut self.note_change, 0.3..=1.5, " st", 0.05)
            .on_hover_text("How far (in semitones) the averaged pitch must move before it counts as a new note.");
        ui.checkbox(&mut self.show_tuner, "Tuner readout");
        ui.checkbox(&mut self.note_bars, "Note bars (piano roll)");
        ui.add_enabled_ui(self.note_bars, |ui| {
            slider(ui, "  Shortest note", &mut self.min_note_ms, 20.0..=400.0, " ms", 10.0);
        });
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = PitchView::default();
        }
    }
}
