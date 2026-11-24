//! Chroma (how much of each of the 12 notes is sounding, any octave) and the detected key.

use egui::{Align2, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::{FxSettings, ViewCtx, choice, slider};
use crate::gpu::bars::{Bar, BarBatch};
use crate::gpu::{Layer, SceneCallback, size_px};
use crate::music::PITCH_CLASSES;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Style {
    /// Circle of fifths: neighbors are related keys, so harmony shows as clusters.
    Wheel,
    Bars,
    /// Scrolling history (time → right).
    History,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Chroma {
    pub style: Style,
    /// Order notes by fifths (C G D A …) instead of chromatically, for bars and history.
    pub fifths_order: bool,
    pub history_secs: f32,
    pub show_key: bool,
    /// Sharpen: raise chroma to this power so the dominant notes stand out.
    pub contrast: f32,
    pub fx: FxSettings,
}

impl Default for Chroma {
    fn default() -> Self {
        Chroma { style: Style::Wheel, fifths_order: false, history_secs: 15.0, show_key: true, contrast: 2.0, fx: FxSettings::default() }
    }
}

const FIFTHS: [usize; 12] = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5];

impl Chroma {
    fn order(&self) -> [usize; 12] {
        if self.fifths_order { FIFTHS } else { std::array::from_fn(|i| i) }
    }

    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 20.0 || rect.height() < 20.0 {
            return resp;
        }
        let theme = cx.theme;
        let (chroma, key, hist) = {
            let a = cx.analysis.lock();
            let m = &a.music;
            let now = a.now_hop();
            let n = if self.style == Style::History { (self.history_secs * m.hop_rate) as usize } else { 1 };
            let hist: Vec<[f32; 12]> = m.recent(&m.chroma_hist, now, n);
            // Current chroma: average of the last ~120 ms heard.
            let last = m.recent(&m.chroma_hist, now, (0.12 * m.hop_rate).max(1.0) as usize);
            let mut cur = [0.0f32; 12];
            for c in &last {
                for i in 0..12 {
                    cur[i] += c[i] / last.len() as f32;
                }
            }
            (cur, m.key, hist)
        };
        let shape = |v: f32| v.clamp(0.0, 1.0).powf(self.contrast.max(0.1));
        let painter = ui.painter_at(rect);
        let font = FontId::proportional(theme.style.font_size * 0.8);
        let dim = theme.colors.text_dim.c32();
        let key_h = if self.show_key { theme.style.font_size * 1.8 } else { 0.0 };
        let body = Rect::from_min_max(pos2(rect.left(), rect.top() + key_h), rect.max).shrink(4.0);

        match self.style {
            Style::Wheel => {
                let c = body.center();
                let r_max = body.width().min(body.height()) * 0.5 - font.size * 1.2;
                let r_min = r_max * 0.25;
                let step = std::f32::consts::TAU / 12.0;
                for (slot, &pc) in FIFTHS.iter().enumerate() {
                    let a0 = -std::f32::consts::FRAC_PI_2 + (slot as f32 - 0.5) * step;
                    let v = shape(chroma[pc]);
                    let r = r_min + (r_max - r_min) * v;
                    // Pie wedge out to radius r; the hole in the middle is painted over below.
                    let pts: Vec<Pos2> = (0..=8)
                        .map(|k| {
                            let a = a0 + step * k as f32 / 8.0;
                            c + vec2(a.cos(), a.sin()) * r
                        })
                        .chain([c])
                        .collect();
                    let col = theme.notes[pc].with_alpha_mul(0.25 + 0.75 * v);
                    painter.add(Shape::convex_polygon(pts, col, Stroke::NONE));
                    let mid = a0 + step * 0.5;
                    let is_tonic = key.is_some_and(|k| k.tonic == pc);
                    let lab_col = if is_tonic { theme.notes[pc].c32() } else { dim };
                    painter.text(c + vec2(mid.cos(), mid.sin()) * (r_max + font.size * 0.7), Align2::CENTER_CENTER, PITCH_CLASSES[pc], font.clone(), lab_col);
                }
                painter.circle_filled(c, r_min, theme.colors.background.c32());
                painter.circle_stroke(c, r_max, Stroke::new(1.0, theme.colors.grid.c32()));
            }
            Style::Bars => {
                let w = body.width() / 12.0;
                for (slot, pc) in self.order().into_iter().enumerate() {
                    let v = shape(chroma[pc]);
                    let x = body.left() + slot as f32 * w;
                    let bar_area = Rect::from_min_max(pos2(x + w * 0.12, body.top()), pos2(x + w * 0.88, body.bottom() - font.size * 1.2));
                    let r = Rect::from_min_max(pos2(bar_area.left(), bar_area.bottom() - bar_area.height() * v), bar_area.max);
                    painter.rect_filled(bar_area, 3.0, theme.meter.track.c32());
                    painter.rect_filled(r, 3.0, theme.notes[pc].with_alpha_mul(0.4 + 0.6 * v));
                    painter.text(pos2(x + w * 0.5, body.bottom()), Align2::CENTER_BOTTOM, PITCH_CLASSES[pc], font.clone(), dim);
                }
            }
            Style::History => {
                let label_w = font.size * 2.0;
                let area = Rect::from_min_max(pos2(body.left() + label_w, body.top()), body.max);
                let order = self.order();
                let row_h = 2.0 / 12.0;
                let n = hist.len().max(1);
                let cols = (area.width() as usize).min(n).max(1);
                let mut bars = Vec::with_capacity(cols * 12);
                for col in 0..cols {
                    let i0 = col * n / cols;
                    let i1 = ((col + 1) * n / cols).max(i0 + 1).min(n);
                    let x0 = -1.0 + 2.0 * col as f32 / cols as f32;
                    let x1 = -1.0 + 2.0 * (col + 1) as f32 / cols as f32;
                    for (row, &pc) in order.iter().enumerate() {
                        let v = hist.get(i0..i1).map_or(0.0, |s| s.iter().map(|h| h[pc]).fold(0.0, f32::max));
                        let v = shape(v);
                        if v < 0.02 {
                            continue;
                        }
                        let mut c = theme.notes[pc].f32();
                        c[3] *= v;
                        let y0 = -1.0 + row as f32 * row_h;
                        bars.push(Bar { rect: [x0, y0, x1, y0 + row_h * 0.9], color: c });
                    }
                }
                for (row, &pc) in order.iter().enumerate() {
                    let y = area.bottom() - (row as f32 + 0.5) * area.height() / 12.0;
                    painter.text(pos2(body.left(), y), Align2::LEFT_CENTER, PITCH_CLASSES[pc], font.clone(), dim);
                }
                let ppp = ui.ctx().pixels_per_point();
                let layers = vec![Layer::Bars(BarBatch { bars, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 })];
                let fx = self.fx.params(ui, theme, 1.0);
                ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(area, SceneCallback { id, size: size_px(area, ppp), fx, layers }));
            }
        }

        if self.show_key {
            let (text, col) = match key {
                Some(k) if k.confidence > 0.02 => (format!("{}  ·  {:.0}%", k.label(), k.confidence * 100.0), theme.notes[k.tonic].c32()),
                _ => ("Key: listening…".to_string(), dim),
            };
            painter.text(pos2(rect.center().x, rect.top() + 2.0), Align2::CENTER_TOP, text, FontId::proportional(theme.style.font_size * 1.2), col);
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Chroma & key");
        choice(ui, "Style", &mut self.style, &[(Style::Wheel, "Circle of fifths"), (Style::Bars, "Bars"), (Style::History, "History")]);
        ui.checkbox(&mut self.fifths_order, "Order by fifths (bars, history)");
        slider(ui, "Contrast", &mut self.contrast, 0.5..=4.0, "", 0.1);
        slider(ui, "History", &mut self.history_secs, 3.0..=30.0, " s", 1.0);
        ui.checkbox(&mut self.show_key, "Show key").on_hover_text("Estimated from the last ~20 s of harmony.");
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Chroma::default();
        }
    }
}
