//! Vectorscope (goniometer) with stereo correlation meter.
//!
//! Mono sits on the vertical axis; wide stereo spreads sideways; out-of-phase content lies
//! along the horizontal axis.

use egui::{Align2, FontId, Response, Sense, Stroke, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::{FxSettings, ViewCtx, choice, slider, wheel_steps};
use crate::gpu::lines::LineBatch;
use crate::gpu::{Layer, SceneCallback, size_px};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Style {
    Lines,
    Dots,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Vectorscope {
    pub style: Style,
    /// History drawn each frame when trails are off; also the minimum drawn with trails.
    pub window_ms: f32,
    pub gain_db: f32,
    pub auto_gain: bool,
    /// Logarithmic radius: quiet material stays visible.
    pub log_scale: bool,
    pub log_range_db: f32,
    pub show_grid: bool,
    pub show_correlation: bool,
    pub correlation_ms: f32,
    pub fx: FxSettings,
    #[serde(skip)]
    rt: Runtime,
}

impl Default for Vectorscope {
    fn default() -> Self {
        Vectorscope {
            style: Style::Lines,
            window_ms: 20.0,
            gain_db: 0.0,
            auto_gain: true,
            log_scale: false,
            log_range_db: 40.0,
            show_grid: true,
            show_correlation: true,
            correlation_ms: 300.0,
            fx: FxSettings::with_trails(0.25),
            rt: Runtime::default(),
        }
    }
}

#[derive(Default, Clone)]
struct Runtime {
    frames: Vec<[f32; 2]>,
    last_frame: u64,
    correlation: f32,
    gain_shown_at: f64,
}

impl Vectorscope {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 4.0 || rect.height() < 4.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let now = ui.input(|i| i.time);
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        let (steps, fine) = wheel_steps(ui, &resp);
        if steps != 0.0 {
            self.gain_db = (self.gain_db + steps * if fine { 0.1 } else { 1.0 }).clamp(-30.0, 40.0);
            self.rt.gain_shown_at = now;
        }

        let corr_h = if self.show_correlation { theme.style.font_size + 8.0 } else { 0.0 };
        let plot = egui::Rect::from_min_max(rect.min, pos2(rect.max.x, rect.max.y - corr_h));
        let size = size_px(plot, ppp);
        let trails = self.fx.trails_secs * theme.fx.trail_scale > 0.0;

        // Samples: everything new since last frame (continuous trace with trails), at least `window_ms`.
        let mut new_corr = None;
        let rate = {
            let a = cx.analysis.lock();
            if a.rate > 0 {
                let window = (self.window_ms / 1000.0 * a.rate as f32) as u64;
                let max_new = a.rate as u64 / 5;
                let from = if trails && self.rt.last_frame > 0 && a.now_frame() - self.rt.last_frame.min(a.now_frame()) < max_new {
                    self.rt.last_frame.saturating_sub(1).min(a.now_frame().saturating_sub(window))
                } else {
                    a.now_frame().saturating_sub(window)
                };
                self.rt.frames.clear();
                a.copy_frames(from, a.now_frame(), &mut self.rt.frames);
                self.rt.last_frame = a.now_frame();

                if self.show_correlation {
                    let n = (self.correlation_ms / 1000.0 * a.rate as f32) as usize;
                    let mut buf = Vec::with_capacity(n);
                    a.copy_recent(n, &mut buf);
                    let (mut lr, mut ll, mut rr) = (0.0f64, 0.0f64, 0.0f64);
                    for f in &buf {
                        lr += (f[0] * f[1]) as f64;
                        ll += (f[0] * f[0]) as f64;
                        rr += (f[1] * f[1]) as f64;
                    }
                    let den = (ll * rr).sqrt();
                    new_corr = Some(if den > 1e-12 { (lr / den) as f32 } else { 0.0 });
                }
            }
            a.rate
        };
        if let Some(c) = new_corr {
            self.rt.correlation += (c - self.rt.correlation) * (1.0 - (-dt / 0.1).exp());
        }

        // Fit a square plot area into the (possibly wide) view, leaving room for axis labels.
        let label_margin = theme.style.font_size * 1.6;
        let side = (plot.width().min(plot.height()) - label_margin).max(8.0);
        let sx = side / plot.width();
        let sy = side / plot.height();
        let painter = ui.painter_at(rect);
        let c = &theme.colors;
        if self.show_grid {
            let stroke = Stroke::new(theme.style.line_width, c.grid.c32());
            let center = plot.center();
            let r = side * 0.5;
            painter.circle_stroke(center, r, stroke);
            painter.circle_stroke(center, r * 0.5, stroke);
            painter.line_segment([center - vec2(0.0, r), center + vec2(0.0, r)], stroke);
            painter.line_segment([center - vec2(r, 0.0), center + vec2(r, 0.0)], stroke);
            let d = r * std::f32::consts::FRAC_1_SQRT_2;
            painter.line_segment([center + vec2(-d, -d), center + vec2(d, d)], stroke);
            painter.line_segment([center + vec2(d, -d), center + vec2(-d, d)], stroke);
            let font = FontId::proportional(theme.style.font_size * 0.75);
            let dim = c.text_dim.c32();
            painter.text(center + vec2(0.0, -r - 2.0), Align2::CENTER_BOTTOM, "M", font.clone(), dim);
            painter.text(center + vec2(r + 4.0, 0.0), Align2::LEFT_CENTER, "S", font.clone(), dim);
            painter.text(center + vec2(-d - 4.0, -d - 2.0), Align2::RIGHT_BOTTOM, "L", font.clone(), dim);
            painter.text(center + vec2(d + 4.0, -d - 2.0), Align2::LEFT_BOTTOM, "R", font, dim);
        }

        let mut layers = Vec::new();
        if rate > 0 && !self.rt.frames.is_empty() {
            let gain = 10f32.powf((self.gain_db + if self.auto_gain { cx.auto_gain_db } else { 0.0 }) / 20.0);
            let vs = &theme.vectorscope;
            // With trails, each frame adds to the fading earlier ones; steady-state brightness
            // grows with trail time. Scale so a trace looks as bright as `window_ms` of history
            // would without trails.
            let tau = self.fx.trails_secs * theme.fx.trail_scale;
            let norm = if tau > 0.0 { (self.window_ms / 1000.0 / tau).min(1.0) } else { 1.0 };
            let alpha = vs.intensity * norm;
            // Additive "light" only makes sense on dark backgrounds; light themes draw like ink.
            let mut line = LineBatch::new(vs.color.f32(), vs.line_width * ppp, theme.dark);
            line.dots = self.style == Style::Dots;
            for f in &self.rt.frames {
                let (l, r) = (f[0] * gain, f[1] * gain);
                let (mut x, mut y) = ((r - l) * 0.5, (l + r) * 0.5);
                if self.log_scale {
                    let rad = (x * x + y * y).sqrt();
                    if rad > 1e-9 {
                        let k = ((20.0 * rad.log10() + self.log_range_db) / self.log_range_db).clamp(0.0, 1.0) / rad;
                        x *= k;
                        y *= k;
                    }
                }
                line.push(x * sx, y * sy, alpha);
            }
            layers.push(Layer::Lines(line));
        }
        let fx = self.fx.params(ui, theme, theme.vectorscope.glow);
        ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(plot, SceneCallback { id, size, fx, layers }));

        if self.show_correlation {
            let bar = egui::Rect::from_min_max(pos2(rect.left() + 24.0, plot.bottom() + 6.0), pos2(rect.right() - 24.0, rect.bottom() - 4.0));
            let radius = theme.style.corner_radius * 0.5;
            painter.rect_filled(bar, radius, theme.meter.track.c32());
            let mid = bar.center().x;
            let v = self.rt.correlation.clamp(-1.0, 1.0);
            let x = mid + v * bar.width() * 0.5;
            let fill = egui::Rect::from_x_y_ranges(mid.min(x)..=mid.max(x), bar.y_range());
            painter.rect_filled(fill, radius, if v >= 0.0 { c.accent.c32() } else { c.clip.c32() });
            painter.vline(mid, bar.y_range(), Stroke::new(1.0, c.text_dim.c32()));
            let font = FontId::proportional(theme.style.font_size * 0.7);
            painter.text(pos2(bar.left() - 4.0, bar.center().y), Align2::RIGHT_CENTER, "−1", font.clone(), c.text_dim.c32());
            painter.text(pos2(bar.right() + 4.0, bar.center().y), Align2::LEFT_CENTER, "+1", font, c.text_dim.c32());
        }
        let since = (now - self.rt.gain_shown_at) as f32;
        if resp.hovered() || since < 1.5 {
            painter.text(
                rect.right_top() + vec2(-6.0, 4.0),
                Align2::RIGHT_TOP,
                format!("Gain {:+.1} dB · corr {:+.2}", self.gain_db, self.rt.correlation),
                FontId::proportional(theme.style.font_size * 0.75),
                c.text_dim.c32(),
            );
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Vectorscope");
        choice(ui, "Style", &mut self.style, &[(Style::Lines, "Lines"), (Style::Dots, "Dots")]);
        ui.checkbox(&mut self.auto_gain, "Auto gain").on_hover_text("Follow the song's loudness (Settings in the top bar).");
        slider(ui, "Gain", &mut self.gain_db, -30.0..=40.0, " dB", 1.0);
        slider(ui, "History", &mut self.window_ms, 2.0..=200.0, " ms", 2.0);
        ui.checkbox(&mut self.log_scale, "Logarithmic radius");
        ui.add_enabled_ui(self.log_scale, |ui| {
            slider(ui, "  Range", &mut self.log_range_db, 12.0..=80.0, " dB", 3.0);
        });
        ui.checkbox(&mut self.show_grid, "Grid");
        ui.checkbox(&mut self.show_correlation, "Correlation meter");
        ui.add_enabled_ui(self.show_correlation, |ui| {
            slider(ui, "  Window", &mut self.correlation_ms, 20.0..=3000.0, " ms", 20.0);
        });
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Vectorscope::default();
        }
    }
}
