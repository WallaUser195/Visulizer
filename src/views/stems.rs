//! Stems (Deep mode): vocals, drums, bass and other (plus guitar and piano with the 6-stem
//! model), separated by the model, as scrolling waveforms in their own lanes.

use egui::{Align2, FontId, Response, Sense, Ui, pos2};
use serde::{Deserialize, Serialize};

use super::{FxSettings, ViewCtx, slider};
use crate::gpu::bars::{Bar, BarBatch};
use crate::gpu::{Layer, SceneCallback, size_px};
use crate::ml::{MAX_STEMS, STEM_BASS, STEM_BLOCK, STEM_DRUMS, STEM_GUITAR, STEM_OTHER, STEM_PIANO, STEM_VOCALS};

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Stems {
    pub window_secs: f32,
    /// Scale each lane to its own recent peak, so quiet stems are still visible.
    pub normalize: bool,
    pub gain_db: f32,
    pub fx: FxSettings,
    #[serde(skip)]
    peaks: [f32; MAX_STEMS],
}

impl Default for Stems {
    fn default() -> Self {
        Stems { window_secs: 6.0, normalize: true, gain_db: 0.0, fx: FxSettings::default(), peaks: [0.0; MAX_STEMS] }
    }
}

/// Lane order top → bottom (stems the running model doesn't give are left out).
const LANES: [(usize, &str); MAX_STEMS] = [
    (STEM_VOCALS, "Vocals"),
    (STEM_DRUMS, "Drums"),
    (STEM_BASS, "Bass"),
    (STEM_GUITAR, "Guitar"),
    (STEM_PIANO, "Piano"),
    (STEM_OTHER, "Other"),
];

impl Stems {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 20.0 || rect.height() < 20.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let label_w = theme.style.font_size * 3.6;
        let plot = egui::Rect::from_min_max(pos2(rect.left() + label_w, rect.top()), rect.max);
        let size = size_px(plot, ppp);
        let cols = (size[0] as usize / 2).clamp(16, 2048);
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);

        let (data, available, lanes) = {
            let a = cx.analysis.lock();
            let count = if a.deep.stem_count == 0 { 4 } else { a.deep.stem_count };
            let lanes: Vec<(usize, &str)> = LANES.iter().copied().filter(|l| l.0 < count).collect();
            let now = a.now_frame();
            let span = (self.window_secs * crate::audio::DEEP_RATE as f32) as u64;
            let available = a.deep.covers(now.saturating_sub(1));
            let mut data = vec![[[0.0f32; 2]; MAX_STEMS]; cols];
            if available {
                let first_block = now.saturating_sub(span) / STEM_BLOCK;
                let last_block = now / STEM_BLOCK;
                let per = ((last_block - first_block) as f64 / cols as f64).max(1.0);
                for (c, d) in data.iter_mut().enumerate() {
                    let b0 = first_block + (c as f64 * per) as u64;
                    let b1 = (first_block + ((c + 1) as f64 * per) as u64).max(b0 + 1);
                    for (s, v) in d.iter_mut().enumerate() {
                        let (mut lo, mut hi) = (0.0f32, 0.0f32);
                        for b in b0..b1 {
                            let [mn, mx] = a.deep.stem_block(s, b);
                            lo = lo.min(mn);
                            hi = hi.max(mx);
                        }
                        *v = [lo, hi];
                    }
                }
            }
            (data, available, lanes)
        };
        let n_lanes = lanes.len() as f32;

        // Per-lane scaling: follow each stem's recent peak (slow release) when normalizing.
        let gain = 10f32.powf((self.gain_db + cx.auto_gain_db) / 20.0);
        for s in 0..MAX_STEMS {
            let peak = data.iter().map(|d| d[s][1].max(-d[s][0])).fold(0.0, f32::max);
            self.peaks[s] = peak.max(self.peaks[s] * (-dt / 3.0).exp());
        }
        let lane_h = 2.0 / n_lanes;
        let mut bars = Vec::with_capacity(cols * lanes.len());
        for (lane, &(s, _)) in lanes.iter().enumerate() {
            let color = self.color(s, theme);
            let center = 1.0 - lane_h * (lane as f32 + 0.5);
            let scale = if self.normalize { 0.9 / self.peaks[s].max(0.02) } else { gain };
            for (c, d) in data.iter().enumerate() {
                let x0 = -1.0 + 2.0 * c as f32 / cols as f32;
                let x1 = -1.0 + 2.0 * (c + 1) as f32 / cols as f32;
                let lo = (d[s][0] * scale).clamp(-1.0, 1.0) * lane_h * 0.48;
                let hi = (d[s][1] * scale).clamp(-1.0, 1.0) * lane_h * 0.48;
                let min_h = 2.0 / size[1] as f32;
                bars.push(Bar { rect: [x0, center + lo.min(-min_h * 0.5), x1, center + hi.max(min_h * 0.5)], color });
            }
        }
        let layers = vec![Layer::Bars(BarBatch { bars, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 })];
        let fx = self.fx.params(ui, theme, theme.stems.glow);
        ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(plot, SceneCallback { id, size, fx, layers }));

        let painter = ui.painter_at(rect);
        let font = FontId::proportional(theme.style.font_size * 0.8);
        let small = FontId::proportional(theme.style.font_size * 0.65);
        let hearing = cx.analysis.lock().hear;
        for (lane, &(s, name)) in lanes.iter().enumerate() {
            let y = rect.top() + rect.height() * (lane as f32 + 0.5) / n_lanes;
            painter.text(pos2(rect.left() + 2.0, y - font.size * 0.55), Align2::LEFT_CENTER, name, font.clone(), self.c32(s, theme));
            // "hear" switch: listen to just this stem (click again for the mix).
            let on = hearing == Some(s);
            let pill = egui::Rect::from_min_size(pos2(rect.left() + 2.0, y + 1.0), egui::vec2(label_w - 8.0, small.size + 4.0));
            let r = ui.interact(pill, ui.scope_id().with(("hear", s)), Sense::click()).on_hover_text(format!(
                "Hear only the {} (Deep mode). Click again for the full mix.",
                name.to_lowercase()
            ));
            let col = self.c32(s, theme);
            if on {
                painter.rect_filled(pill, pill.height() * 0.5, col.gamma_multiply(0.85));
            } else {
                painter.rect_stroke(pill, pill.height() * 0.5, egui::Stroke::new(1.0, col.gamma_multiply(if r.hovered() { 0.9 } else { 0.45 })), egui::StrokeKind::Inside);
            }
            let text_col = if on { theme.colors.background.c32() } else { col };
            painter.text(pill.center(), Align2::CENTER_CENTER, if on { "hearing" } else { "hear" }, small.clone(), text_col);
            if r.clicked() && available {
                cx.analysis.lock().hear = if on { None } else { Some(s) };
            }
        }
        if !available {
            painter.text(
                plot.center(),
                Align2::CENTER_CENTER,
                "Stems appear in Deep mode",
                FontId::proportional(theme.style.font_size),
                theme.colors.text_dim.c32(),
            );
        }
        resp
    }

    fn c32(&self, s: usize, theme: &crate::theme::Theme) -> egui::Color32 {
        theme.stems.color(s).c32()
    }

    fn color(&self, s: usize, theme: &crate::theme::Theme) -> [f32; 4] {
        theme.stems.color(s).f32()
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Stems");
        slider(ui, "Time window", &mut self.window_secs, 1.0..=15.0, " s", 0.5);
        ui.checkbox(&mut self.normalize, "Normalize each stem")
            .on_hover_text("Scale each lane to its own recent peak so quiet stems stay visible.");
        ui.add_enabled_ui(!self.normalize, |ui| {
            slider(ui, "Gain", &mut self.gain_db, -24.0..=24.0, " dB", 1.0);
        });
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Stems::default();
        }
    }
}
