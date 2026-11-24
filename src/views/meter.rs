//! Peak/RMS level meter with peak hold and clip indicators.

use egui::{Color32, FontId, Mesh, Pos2, Rect, Response, Sense, Stroke, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::{GRIP_CLEARANCE, ViewCtx, choice, slider};
use crate::analysis::{BLOCK, CH_L, CH_R};
use crate::theme::Gradient;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Ballistics {
    /// Instant attack: shows every sample peak.
    Digital,
    /// Peak programme meter: short integration, so single-sample spikes read lower.
    Ppm,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Meter {
    pub ballistics: Ballistics,
    /// PPM integration time.
    pub ppm_attack_ms: f32,
    /// Span of the scale below its top.
    pub range_db: f32,
    /// Top of the scale (dBFS). Raise it to give loud songs headroom; scroll over the meter.
    pub ceiling_db: f32,
    /// Raise the top for loud songs (and lower it for quiet ones) using the global auto gain.
    pub auto_ceiling: bool,
    /// How fast the bar falls.
    pub release_db_per_s: f32,
    pub hold_secs: f32,
    pub rms_window_ms: f32,
    pub show_rms: bool,
    pub show_scale: bool,
    pub show_readout: bool,
    pub horizontal: bool,
    pub scale_step_db: f32,
    /// Gap between the two channel bars, as a fraction of bar thickness.
    pub bar_gap: f32,
    #[serde(skip)]
    rt: Runtime,
}

impl Default for Meter {
    fn default() -> Self {
        Meter {
            ballistics: Ballistics::Digital,
            ppm_attack_ms: 5.0,
            range_db: -60.0,
            ceiling_db: 0.0,
            auto_ceiling: false,
            release_db_per_s: 24.0,
            hold_secs: 1.5,
            rms_window_ms: 300.0,
            show_rms: true,
            show_scale: true,
            show_readout: true,
            horizontal: false,
            scale_step_db: 6.0,
            bar_gap: 0.25,
            rt: Runtime::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Runtime {
    started: bool,
    generation: u64,
    last_block: u64,
    peak_db: [f32; 2],
    rms_db: [f32; 2],
    hold_db: [f32; 2],
    hold_time: [f64; 2],
    clip: [bool; 2],
    ppm: [f32; 2],
}

fn db(x: f32) -> f32 {
    20.0 * x.max(1e-9).log10()
}

impl Meter {
    fn update(&mut self, ui: &Ui, cx: &ViewCtx) {
        let now = ui.input(|i| i.time);
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        // Internal floor, well below any scale bottom.
        let floor = -120.0;
        let rt = &mut self.rt;
        if !rt.started {
            *rt = Runtime { started: true, peak_db: [floor; 2], rms_db: [floor; 2], hold_db: [floor; 2], ..Default::default() };
        }

        // Gather everything new since last frame.
        let mut new_peak = [0.0f32; 2];
        let mut new_rms: Option<[f32; 2]> = None;
        {
            let a = cx.analysis.lock();
            if a.generation != rt.generation {
                rt.generation = a.generation;
                rt.last_block = a.now_block();
            }
            if a.now_block() > rt.last_block {
                let block_dt = BLOCK as f32 / a.rate.max(1) as f32;
                let k = 1.0 - (-block_dt * 1000.0 / self.ppm_attack_ms.max(0.1)).exp();
                for b in a.range(rt.last_block, a.now_block()) {
                    for (i, ch) in [CH_L, CH_R].into_iter().enumerate() {
                        let p = b.peak(ch);
                        if self.ballistics == Ballistics::Ppm {
                            // Integrate toward the peak instead of jumping to it.
                            if p > rt.ppm[i] {
                                rt.ppm[i] += (p - rt.ppm[i]) * k;
                            }
                            new_peak[i] = new_peak[i].max(rt.ppm[i]);
                        } else {
                            new_peak[i] = new_peak[i].max(p);
                        }
                        if p >= 1.0 {
                            rt.clip[i] = true;
                        }
                    }
                }
                let n = ((self.rms_window_ms / 1000.0) as f64 * a.blocks_per_sec()).max(1.0) as u64;
                let mut ss = [0.0f32; 2];
                let mut count = 0usize;
                for b in a.range(a.now_block().saturating_sub(n), a.now_block()) {
                    ss[0] += b.sumsq[CH_L];
                    ss[1] += b.sumsq[CH_R];
                    count += 1;
                }
                if count > 0 {
                    new_rms = Some(ss.map(|s| db((s / (count * BLOCK) as f32).sqrt())));
                }
                rt.last_block = a.now_block();
            }
        }

        let fall = self.release_db_per_s * dt;
        for i in 0..2 {
            // With no new audio (e.g. paused) the bars simply fall.
            rt.peak_db[i] = db(new_peak[i]).max(rt.peak_db[i] - fall).max(floor);
            let r = new_rms.map_or(floor, |r| r[i]);
            rt.rms_db[i] = r.max(rt.rms_db[i] - fall).max(floor);
            if rt.peak_db[i] >= rt.hold_db[i] {
                rt.hold_db[i] = rt.peak_db[i];
                rt.hold_time[i] = now;
            } else if now - rt.hold_time[i] > self.hold_secs as f64 {
                rt.hold_db[i] = (rt.hold_db[i] - fall).max(rt.peak_db[i]);
            }
            // The PPM integrator releases along with the displayed level.
            rt.ppm[i] = rt.ppm[i].min(10f32.powf(rt.peak_db[i] / 20.0));
        }
    }

    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx) -> Response {
        self.update(ui, cx);
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        // Scroll: move the top of the scale (1 dB per notch, Shift: 0.1 dB).
        let (steps, fine) = super::wheel_steps(ui, &resp);
        if steps != 0.0 {
            self.ceiling_db = (self.ceiling_db + steps * if fine { 0.1 } else { 1.0 }).clamp(-24.0, 24.0);
        }
        let top = self.ceiling_db - if self.auto_ceiling { cx.auto_gain_db } else { 0.0 };
        let bottom = top + self.range_db;
        if resp.clicked() {
            self.rt.clip = [false; 2]; // click to reset clip lights
        }
        let theme = cx.theme;
        let painter = ui.painter_at(rect);
        let font = FontId::proportional(theme.style.font_size * 0.75);
        let dim = theme.colors.text_dim.c32();
        let h = self.horizontal;

        // Carve out space for scale and readout. "along" = level axis, "across" = bar axis.
        let pad = 6.0;
        let mut area = rect.shrink(pad);
        area.min.y += GRIP_CLEARANCE - pad;
        let scale_w = if self.show_scale { if h { font.size + 6.0 } else { font.size * 2.2 } } else { 0.0 };
        let readout_w = if self.show_readout { if h { font.size * 3.2 } else { font.size + 6.0 } } else { 0.0 };
        let clip_w = 6.0;
        let (scale_rect, bars_rect, readout_rect) = if h {
            let readout = Rect::from_min_max(pos2(area.right() - readout_w, area.top()), area.right_bottom());
            area.max.x -= readout_w;
            let scale = Rect::from_min_max(pos2(area.left(), area.bottom() - scale_w), area.right_bottom());
            area.max.y -= scale_w;
            (scale, area, readout)
        } else {
            let readout = Rect::from_min_max(pos2(area.left(), area.bottom() - readout_w), area.right_bottom());
            area.max.y -= readout_w;
            let scale = Rect::from_min_max(area.left_top(), pos2(area.left() + scale_w, area.bottom()));
            area.min.x += scale_w;
            (scale, area, readout)
        };
        if bars_rect.width() < 4.0 || bars_rect.height() < 4.0 {
            return resp;
        }

        let to_t = |d: f32| ((d - bottom) / (top - bottom)).clamp(0.0, 1.0);
        // Level range excludes the clip light at the far end.
        let level_rect = if h {
            Rect::from_min_max(bars_rect.min, pos2(bars_rect.right() - clip_w - 2.0, bars_rect.bottom()))
        } else {
            Rect::from_min_max(pos2(bars_rect.left(), bars_rect.top() + clip_w + 2.0), bars_rect.max)
        };
        let across = if h { level_rect.height() } else { level_rect.width() };
        let thick = across / (2.0 + self.bar_gap);
        let bar = |i: usize| -> Rect {
            let off = i as f32 * thick * (1.0 + self.bar_gap);
            if h {
                Rect::from_min_size(pos2(level_rect.left(), level_rect.top() + off), vec2(level_rect.width(), thick))
            } else {
                Rect::from_min_size(pos2(level_rect.left() + off, level_rect.top()), vec2(thick, level_rect.height()))
            }
        };
        let along_pos = |r: Rect, t: f32| -> f32 { if h { r.left() + t * r.width() } else { r.bottom() - t * r.height() } };

        let m = &theme.meter;
        let radius = (theme.style.corner_radius * 0.5).min(thick * 0.5);
        for i in 0..2 {
            let r = bar(i);
            painter.rect_filled(r, radius, m.track.c32());
            let peak_alpha = if self.show_rms { m.peak_alpha } else { 1.0 };
            gradient_bar(&painter, r, h, to_t(self.rt.peak_db[i]), &m.gradient, peak_alpha);
            if self.show_rms {
                gradient_bar(&painter, r, h, to_t(self.rt.rms_db[i]), &m.gradient, 1.0);
            }
            // Peak hold line.
            if self.rt.hold_db[i] > bottom {
                let p = along_pos(r, to_t(self.rt.hold_db[i]));
                let stroke = Stroke::new(2.0, m.peak_hold.c32());
                if h {
                    painter.vline(p, r.y_range(), stroke);
                } else {
                    painter.hline(r.x_range(), p, stroke);
                }
            }
            // Clip light.
            let clip_rect = if h {
                Rect::from_min_size(pos2(bars_rect.right() - clip_w, r.top()), vec2(clip_w, r.height()))
            } else {
                Rect::from_min_size(pos2(r.left(), bars_rect.top()), vec2(r.width(), clip_w))
            };
            let clip_col = if self.rt.clip[i] { theme.colors.clip.c32() } else { m.track.c32() };
            painter.rect_filled(clip_rect, radius, clip_col);

            if self.show_readout {
                let v = self.rt.hold_db[i];
                let text = if v <= bottom { "-inf".to_string() } else { format!("{v:.1}") };
                let pos = if h {
                    pos2(readout_rect.right(), r.center().y)
                } else {
                    pos2(r.center().x, readout_rect.center().y)
                };
                let align = if h { egui::Align2::RIGHT_CENTER } else { egui::Align2::CENTER_CENTER };
                let col = if v > -0.1 { theme.colors.clip.c32() } else { dim };
                painter.text(pos, align, text, font.clone(), col);
            }
        }

        if self.show_scale && self.scale_step_db > 0.5 {
            let grid = Stroke::new(theme.style.line_width, theme.colors.grid.c32());
            // Labels stay in true dBFS; they just move when the top moves.
            let mut d = (top / self.scale_step_db).floor() * self.scale_step_db;
            while d >= bottom - 0.01 {
                let p = along_pos(level_rect, to_t(d));
                let label = format!("{}", d as i32);
                if h {
                    painter.vline(p, level_rect.y_range(), grid);
                    painter.text(pos2(p, scale_rect.center().y), egui::Align2::CENTER_CENTER, label, font.clone(), dim);
                } else {
                    painter.hline(level_rect.x_range(), p, grid);
                    painter.text(pos2(scale_rect.right() - 3.0, p), egui::Align2::RIGHT_CENTER, label, font.clone(), dim);
                }
                d -= self.scale_step_db;
            }
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Peak meter");
        choice(ui, "Ballistics", &mut self.ballistics, &[(Ballistics::Digital, "Digital peak (instant)"), (Ballistics::Ppm, "PPM (integrating)")]);
        ui.add_enabled_ui(self.ballistics == Ballistics::Ppm, |ui| {
            slider(ui, "  Integration", &mut self.ppm_attack_ms, 0.5..=50.0, " ms", 0.5);
        });
        slider(ui, "Top of scale", &mut self.ceiling_db, -24.0..=24.0, " dB", 1.0)
            .on_hover_text("Raise above 0 so loud songs don't sit pinned at the top. Scroll over the meter to change it.");
        ui.checkbox(&mut self.auto_ceiling, "Auto (follow song loudness)")
            .on_hover_text("Loud songs raise the top, quiet ones lower it (Settings → Auto gain).");
        slider(ui, "Range", &mut self.range_db, -96.0..=-12.0, " dB", 6.0);
        slider(ui, "Release", &mut self.release_db_per_s, 2.0..=120.0, " dB/s", 2.0);
        slider(ui, "Peak hold", &mut self.hold_secs, 0.0..=10.0, " s", 0.5);
        slider(ui, "RMS window", &mut self.rms_window_ms, 10.0..=3000.0, " ms", 50.0);
        slider(ui, "Scale step", &mut self.scale_step_db, 1.0..=20.0, " dB", 1.0);
        slider(ui, "Bar gap", &mut self.bar_gap, 0.0..=2.0, "", 0.05);
        ui.checkbox(&mut self.show_rms, "RMS bar");
        ui.checkbox(&mut self.show_scale, "Scale");
        ui.checkbox(&mut self.show_readout, "Peak readout");
        ui.checkbox(&mut self.horizontal, "Horizontal");
        if ui.button("Reset to defaults").clicked() {
            *self = Meter::default();
        }
    }
}

/// Fill `r` from its start up to fraction `t_end` with the gradient (sampled at its own stops).
fn gradient_bar(painter: &egui::Painter, r: Rect, horizontal: bool, t_end: f32, g: &Gradient, alpha: f32) {
    if t_end <= 0.0 {
        return;
    }
    let mut ts: Vec<f32> = vec![0.0];
    ts.extend(g.stops.iter().map(|s| s.0).filter(|&p| p > 0.0 && p < t_end));
    ts.push(t_end);
    let point = |t: f32, side: f32| -> Pos2 {
        if horizontal {
            pos2(r.left() + t * r.width(), r.top() + side * r.height())
        } else {
            pos2(r.left() + side * r.width(), r.bottom() - t * r.height())
        }
    };
    let col = |t: f32| -> Color32 { g.sample(t).gamma_multiply(alpha) };
    let mut mesh = Mesh::default();
    for w in ts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(point(a, 0.0), col(a));
        mesh.colored_vertex(point(a, 1.0), col(a));
        mesh.colored_vertex(point(b, 1.0), col(b));
        mesh.colored_vertex(point(b, 0.0), col(b));
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base, base + 2, base + 3);
    }
    painter.add(mesh);
}
