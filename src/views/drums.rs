//! Drum lanes: kick, snare and hi-hat hits scrolling past like a rhythm game.
//!
//! Detection is band-split onset picking (see `music.rs`): reliable on electronic and sparse
//! mixes, fooled by bass notes (kick lane) and vocals/guitars (snare lane) on dense ones.

use egui::{Align2, FontId, Rect, Response, Sense, Ui, pos2};
use serde::{Deserialize, Serialize};

use super::{FxSettings, ViewCtx, slider};
use crate::gpu::bars::{Bar, BarBatch};
use crate::gpu::lines::LineBatch;
use crate::gpu::{Layer, SceneCallback, size_px};
use crate::music::{DRUMS, Drum};

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Drums {
    pub history_secs: f32,
    /// Hits fall toward a hit line at the bottom instead of scrolling left.
    pub highway: bool,
    pub show_envelope: bool,
    /// Per drum (kick, snare, hi-hat): higher = more hits detected.
    pub sensitivity: [f32; 3],
    /// How quickly a kick's low end must die away (dB within ~85 ms). Higher rejects more
    /// bass notes but can miss long, boomy kicks.
    pub kick_strictness: f32,
    pub fx: FxSettings,
}

impl Default for Drums {
    fn default() -> Self {
        Drums { history_secs: 4.0, highway: false, show_envelope: true, sensitivity: [1.0; 3], kick_strictness: 4.0, fx: FxSettings::default() }
    }
}

/// Lane order top → bottom (horizontal) or left → right (highway), like drum notation.
const LANES: [Drum; 3] = [Drum::Hat, Drum::Snare, Drum::Kick];

impl Drums {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 20.0 || rect.height() < 20.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let (hits, env, now, hop_rate, hops, from_stems) = {
            let mut a = cx.analysis.lock();
            a.music.drum_sensitivity = self.sensitivity;
            a.music.kick_strictness = self.kick_strictness;
            a.deep.drums.drum_sensitivity = self.sensitivity;
            a.deep.drums.kick_strictness = self.kick_strictness;
            // Deep mode: hits from the separated drum stem (no bass or vocals to confuse them).
            let now_frame = a.now_frame();
            let from_stems = a.delay_frames > 0 && a.deep.covers(now_frame) && a.deep.drums.hops > 0;
            let m = if from_stems { &a.deep.drums } else { &a.music };
            let n = (self.history_secs * m.hop_rate) as usize;
            let now = m.now_hops(now_frame);
            let env: [Vec<f32>; 3] = std::array::from_fn(|d| m.recent(&m.drum_env[d], now, n));
            (m.hits.iter().copied().collect::<Vec<_>>(), env, now, m.hop_rate.max(1.0), now.floor() as u64 + 1, from_stems)
        };
        let color = |d: Drum| match d {
            Drum::Kick => theme.drums.kick,
            Drum::Snare => theme.drums.snare,
            Drum::Hat => theme.drums.hat,
        };

        let label_w = if self.highway { 0.0 } else { theme.style.font_size * 3.2 };
        let label_h = if self.highway { theme.style.font_size * 1.3 } else { 0.0 };
        let plot = Rect::from_min_max(pos2(rect.left() + label_w, rect.top()), pos2(rect.right(), rect.bottom() - label_h));
        let size = size_px(plot, ppp);
        let span = (self.history_secs * hop_rate) as f64;
        // Time → position along the scroll axis in NDC: newest at +1 (right) or −1 (bottom).
        let along = |hop: f64| -> f32 { 1.0 - 2.0 * ((now - hop) / span) as f32 };
        let lane_w = 2.0 / 3.0;
        let mut layers = Vec::new();

        let lane_of = |d: Drum| LANES.iter().position(|l| *l == d).unwrap_or(0);
        // Cross-axis extent of lane i, NDC.
        let cross = |i: usize, frac: f32| -> (f32, f32) {
            if self.highway {
                let c0 = -1.0 + i as f32 * lane_w;
                (c0 + lane_w * (1.0 - frac) * 0.5, c0 + lane_w * (1.0 + frac) * 0.5)
            } else {
                // Lane 0 at the top.
                let c1 = 1.0 - i as f32 * lane_w;
                (c1 - lane_w * (1.0 + frac) * 0.5, c1 - lane_w * (1.0 - frac) * 0.5)
            }
        };

        // Faint lane backgrounds.
        let lanes_bg: Vec<Bar> = (0..3)
            .map(|i| {
                let (c0, c1) = cross(i, 0.84);
                let mut c = theme.colors.grid.f32();
                c[3] *= 0.6;
                Bar { rect: if self.highway { [c0, -1.0, c1, 1.0] } else { [-1.0, c0, 1.0, c1] }, color: c }
            })
            .collect();
        layers.push(Layer::Bars(BarBatch { bars: lanes_bg, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 }));

        if self.show_envelope {
            for drum in DRUMS {
                let i = lane_of(drum);
                let (c0, c1) = cross(i, 0.9);
                let mut col = color(drum).f32();
                col[3] *= 0.35;
                let mut line = LineBatch::new(col, ppp, false);
                let e = &env[drum as usize];
                let first = hops as f64 - e.len() as f64;
                for (k, v) in e.iter().enumerate() {
                    let t = along(first + k as f64);
                    let h = c0 + (c1 - c0) * (v / 3.0).clamp(0.0, 1.0);
                    if self.highway { line.push(h, -t, 1.0) } else { line.push(t, h, 1.0) }
                }
                layers.push(Layer::Lines(line));
            }
        }

        // Hit blocks, at least 4 px long along the time axis.
        let px_along = if self.highway { size[1] } else { size[0] } as f32;
        let min_len = 2.0 * 4.0 / px_along;
        let len = (2.0 * (0.035 * hop_rate) as f64 / span) as f32;
        let mut bars = Vec::new();
        for h in &hits {
            let t = along(h.hop as f64);
            if t < -1.05 {
                continue;
            }
            let i = lane_of(h.drum);
            let (c0, c1) = cross(i, 0.72);
            let mut col = color(h.drum).f32();
            col[3] *= (0.45 + 0.2 * h.strength).min(1.0);
            let l = len.max(min_len);
            bars.push(if self.highway { Bar { rect: [c0, -t, c1, -t + l], color: col } } else { Bar { rect: [t - l, c0, t, c1], color: col } });
        }
        layers.push(Layer::Bars(BarBatch { bars, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 }));

        let fx = self.fx.params(ui, theme, theme.drums.glow);
        ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(plot, SceneCallback { id, size, fx, layers }));

        // Labels.
        let painter = ui.painter_at(rect);
        if from_stems {
            painter.text(
                rect.right_top() + egui::vec2(-4.0, 2.0),
                Align2::RIGHT_TOP,
                "from drum stem",
                FontId::proportional(theme.style.font_size * 0.7),
                theme.colors.text_dim.c32(),
            );
        }
        let font = FontId::proportional(theme.style.font_size * 0.8);
        for (i, d) in LANES.iter().enumerate() {
            let (c0, c1) = cross(i, 1.0);
            let mid = 0.5 * (c0 + c1);
            if self.highway {
                let x = plot.center().x + mid * plot.width() * 0.5;
                painter.text(pos2(x, rect.bottom()), Align2::CENTER_BOTTOM, d.name(), font.clone(), color(*d).c32());
            } else {
                let y = plot.center().y - mid * plot.height() * 0.5;
                painter.text(pos2(rect.left() + 2.0, y), Align2::LEFT_CENTER, d.name(), font.clone(), color(*d).c32());
            }
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Drums");
        ui.checkbox(&mut self.highway, "Highway (falling notes)");
        slider(ui, "History", &mut self.history_secs, 1.0..=15.0, " s", 0.5);
        ui.checkbox(&mut self.show_envelope, "Band activity curves");
        ui.label("Sensitivity");
        for (i, d) in DRUMS.iter().enumerate() {
            slider(ui, &format!("  {}", d.name()), &mut self.sensitivity[i], 0.3..=3.0, "×", 0.1);
        }
        slider(ui, "Kick strictness", &mut self.kick_strictness, 1.0..=12.0, " dB", 0.5)
            .on_hover_text("A kick must fade by this much within ~85 ms. Raise it if bass notes show up as kicks; lower it if boomy kicks are missed.");
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Drums::default();
        }
    }
}
