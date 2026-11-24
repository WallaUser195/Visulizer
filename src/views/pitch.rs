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
    /// Predominant melody, center-weighted (usually the vocal).
    Melody,
    /// Bass line.
    Bass,
    /// Whole-mix single-pitch detector: for a solo voice or instrument.
    Solo,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PitchView {
    pub source: Source,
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
    pub fx: FxSettings,
}

impl Default for PitchView {
    fn default() -> Self {
        PitchView {
            source: Source::Melody,
            low_note: 36.0,
            high_note: 84.0,
            history_secs: 8.0,
            min_confidence: 0.35,
            show_tuner: true,
            note_bars: true,
            min_note_ms: 90.0,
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
        let (lo, hi) = (self.low_note.round(), self.high_note.round().max(self.low_note.round() + 6.0));
        let (pitches, hop_rate) = {
            let a = cx.analysis.lock();
            let m = &a.music;
            let n = (self.history_secs * m.hop_rate) as usize;
            let src = match self.source {
                Source::Melody => &m.melody,
                Source::Bass => &m.bass,
                Source::Solo => &m.pitch,
            };
            let now_frame = a.now_frame();
            // Deep mode: the vocal pitch model on the separated vocal stem (100 values/s).
            if self.source == Source::Melody && a.delay_frames > 0 && a.deep.covers(now_frame) && !a.deep.vocals.is_empty() {
                let n = (self.history_secs * 100.0) as usize;
                let heard: Vec<Pitch> = a
                    .deep
                    .vocals
                    .iter()
                    .filter(|v| v.0 <= now_frame)
                    .map(|&(_, f0, c)| Pitch { f0, confidence: c })
                    .collect();
                (heard[heard.len().saturating_sub(n)..].to_vec(), 100.0)
            } else {
                let p: Vec<_> = m.recent(src, a.now_hop(), n);
                (p, m.hop_rate.max(1.0))
            }
        };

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
        // Note bars: runs of the same rounded note held long enough.
        if self.note_bars {
            let min_len = (self.min_note_ms / 1000.0 * hop_rate).max(1.0) as usize;
            let row = 2.0 / (hi - lo + 1.0);
            let mut bars = Vec::new();
            let mut i = 0;
            while i < pitches.len() {
                let note = |p: &Pitch| (p.f0 > 0.0 && p.confidence >= self.min_confidence).then(|| hz_to_midi(p.f0).round() as i32);
                let Some(n) = note(&pitches[i]) else {
                    i += 1;
                    continue;
                };
                let mut j = i + 1;
                while j < pitches.len() && note(&pitches[j]) == Some(n) {
                    j += 1;
                }
                if j - i >= min_len {
                    let mut c = theme.notes[n.rem_euclid(12) as usize].f32();
                    c[3] *= 0.45;
                    let y0 = -1.0 + (n as f32 - lo) * row;
                    bars.push(Bar { rect: [x_of(i), y0 + row * 0.1, x_of(j - 1), y0 + row * 0.9], color: c });
                }
                i = j;
            }
            layers.push(Layer::Bars(BarBatch { bars, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 }));
        }
        let mut run: Option<(i32, LineBatch)> = None;
        let mut prev_midi: Option<f32> = None;
        for (i, p) in pitches.iter().enumerate() {
            let voiced = p.f0 > 0.0 && p.confidence >= self.min_confidence;
            let midi = if voiced { Some(hz_to_midi(p.f0)) } else { None };
            // Break the line on silence, on jumps, or when the note changes (new color).
            let note = midi.map(|m| m.round() as i32);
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
                    // Continue from the previous point so same-pitch glides stay connected.
                    if let (Some(pm), false) = (prev_midi, jump) {
                        b.push(x_of(i.saturating_sub(1)), y_of(pm), p.confidence);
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

        // Tuner: latest confident pitch, note name and cents off.
        if self.show_tuner
            && let Some(p) = pitches.iter().rev().take((0.15 * hop_rate) as usize).find(|p| p.f0 > 0.0 && p.confidence >= self.min_confidence)
        {
            let midi = hz_to_midi(p.f0);
            let n = midi.round() as i32;
            let cents = (midi - n as f32) * 100.0;
            let color = theme.notes[n.rem_euclid(12) as usize].c32();
            let big = FontId::proportional(theme.style.font_size * 2.0);
            let pos = plot.right_top() + egui::vec2(-8.0, 6.0);
            painter.text(pos, Align2::RIGHT_TOP, note_name(n), big.clone(), color);
            let small = FontId::proportional(theme.style.font_size * 0.8);
            painter.text(
                pos + egui::vec2(0.0, big.size + 2.0),
                Align2::RIGHT_TOP,
                format!("{cents:+.0}¢  {:.1} Hz", p.f0),
                small,
                theme.colors.text_dim.c32(),
            );
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Pitch");
        super::choice(
            ui,
            "Follow",
            &mut self.source,
            &[(Source::Melody, "Melody / vocals (Deep: vocal stem)"), (Source::Bass, "Bass line"), (Source::Solo, "Solo instrument / voice")],
        );
        slider(ui, "Lowest note", &mut self.low_note, 24.0..=72.0, "", 1.0).on_hover_text(note_name(self.low_note.round() as i32));
        slider(ui, "Highest note", &mut self.high_note, 48.0..=96.0, "", 1.0).on_hover_text(note_name(self.high_note.round() as i32));
        slider(ui, "History", &mut self.history_secs, 2.0..=30.0, " s", 1.0);
        slider(ui, "Min confidence", &mut self.min_confidence, 0.0..=1.0, "", 0.05)
            .on_hover_text("Raise to hide shaky estimates (common on full mixes).");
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
