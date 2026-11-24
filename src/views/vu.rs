//! Analog VU meter: needles with mass-spring ballistics (≈300 ms rise, ~1.5% overshoot) on a
//! classic −20…+3 VU scale.

use egui::{Align2, FontId, Pos2, Response, Sense, Shape, Stroke, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::{GRIP_CLEARANCE, ViewCtx, choice, slider};
use crate::analysis::{BLOCK, CH_L, CH_MID, CH_R};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dials {
    Stereo,
    Mono,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Vu {
    /// Level (dBFS RMS) that reads 0 VU.
    pub reference_dbfs: f32,
    /// Shift the reference with the global auto gain so loud songs don't pin the needles.
    pub auto_gain: bool,
    pub dials: Dials,
    /// Needle rise time to 99%.
    pub response_ms: f32,
    /// Damping ratio; below 1 overshoots slightly like a real meter.
    pub damping: f32,
    #[serde(skip)]
    rt: Runtime,
}

impl Default for Vu {
    fn default() -> Self {
        Vu { reference_dbfs: -18.0, auto_gain: true, dials: Dials::Stereo, response_ms: 300.0, damping: 0.81, rt: Runtime::default() }
    }
}

#[derive(Default, Clone)]
struct Runtime {
    generation: u64,
    last_block: u64,
    pos: [f32; 2],
    vel: [f32; 2],
}

/// Scale marks in VU (dB relative to the reference).
const MARKS: &[f32] = &[-20.0, -10.0, -7.0, -5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
/// Marks that keep their label on small dials.
const MAIN_MARKS: &[f32] = &[-20.0, -10.0, -5.0, 0.0, 3.0];
/// Full-scale deflection is +3 VU.
const FULL_SCALE: f32 = 1.412_537_5;
/// Needle swing either side of vertical, radians.
const SWING: f32 = 0.85;

fn vu_pos(db: f32) -> f32 {
    10f32.powf(db / 20.0) / FULL_SCALE
}

impl Vu {
    fn step(&mut self, drive: [f32; 2], dt: f32) {
        // Critically-ish damped spring: x'' = w²(target - x) - 2ζw x'
        let w = 4.6 / (self.damping.clamp(0.3, 2.0) * (self.response_ms / 1000.0).max(0.02));
        let z = self.damping.clamp(0.3, 2.0);
        for c in 0..2 {
            let target = drive[c].min(1.1);
            let acc = w * w * (target - self.rt.pos[c]) - 2.0 * z * w * self.rt.vel[c];
            self.rt.vel[c] += acc * dt;
            self.rt.pos[c] = (self.rt.pos[c] + self.rt.vel[c] * dt).clamp(-0.02, 1.08);
        }
    }

    fn update(&mut self, ui: &Ui, cx: &ViewCtx) {
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        let auto = if self.auto_gain { cx.auto_gain_db } else { 0.0 };
        let reference = 10f32.powf((self.reference_dbfs - auto) / 20.0);
        let chans = if self.dials == Dials::Stereo { [CH_L, CH_R] } else { [CH_MID, CH_MID] };
        let (drives, block_dt): (Vec<[f32; 2]>, f32) = {
            let a = cx.analysis.lock();
            if a.generation != self.rt.generation {
                self.rt.generation = a.generation;
                self.rt.last_block = a.now_block();
            }
            let from = self.rt.last_block.max(a.oldest());
            let d = a
                .range(from, a.now_block())
                .map(|b| chans.map(|ch| (b.sumsq[ch] / BLOCK as f32).sqrt() / reference / FULL_SCALE))
                .collect();
            self.rt.last_block = a.now_block();
            (d, if a.rate > 0 { BLOCK as f32 / a.rate as f32 } else { 0.001 })
        };
        if drives.is_empty() {
            // No audio (paused): needles fall back in real time.
            let steps = (dt / 0.001).ceil().max(1.0) as usize;
            for _ in 0..steps {
                self.step([0.0; 2], dt / steps as f32);
            }
        } else {
            for d in drives {
                self.step(d, block_dt);
            }
        }
    }

    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx) -> Response {
        self.update(ui, cx);
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        // Scroll: move 0 VU (1 dB per notch, Shift: 0.1 dB).
        let (steps, fine) = super::wheel_steps(ui, &resp);
        if steps != 0.0 {
            self.reference_dbfs = (self.reference_dbfs + steps * if fine { 0.1 } else { 1.0 }).clamp(-40.0, 0.0);
        }
        let theme = cx.theme;
        let painter = ui.painter_at(rect);
        let area = egui::Rect::from_min_max(pos2(rect.left(), rect.top() + GRIP_CLEARANCE), rect.max).shrink(4.0);
        let n = if self.dials == Dials::Stereo { 2 } else { 1 };
        let gap = 8.0;
        // Side by side or stacked, whichever gives the bigger dials.
        let side_w = (area.width() - gap * (n - 1) as f32) / n as f32;
        let stack_h = (area.height() - gap * (n - 1) as f32) / n as f32;
        let radius_for = |w: f32, h: f32| (h * 0.95).min(w * 0.62);
        let stacked = n > 1 && radius_for(area.width(), stack_h) > radius_for(side_w, area.height());
        for i in 0..n {
            let r = if stacked {
                egui::Rect::from_min_size(pos2(area.left(), area.top() + i as f32 * (stack_h + gap)), vec2(area.width(), stack_h))
            } else {
                egui::Rect::from_min_size(pos2(area.left() + i as f32 * (side_w + gap), area.top()), vec2(side_w, area.height()))
            };
            let label = match (self.dials, i) {
                (Dials::Mono, _) => "VU",
                (_, 0) => "L",
                _ => "R",
            };
            self.dial(&painter, r, self.rt.pos[i], label, theme);
        }
        resp
    }

    fn dial(&self, painter: &egui::Painter, r: egui::Rect, pos: f32, label: &str, theme: &crate::theme::Theme) {
        let v = &theme.vu;
        let radius_r = theme.style.corner_radius;
        painter.rect_filled(r, radius_r, v.face.c32());
        // Pivot sits below the face so the scale is a shallow arc.
        let radius = (r.height() * 0.95).min(r.width() * 0.62);
        if radius < 20.0 {
            return;
        }
        let pivot = pos2(r.center().x, r.top() + radius * 1.12);
        let at = |p: f32, rad: f32| -> Pos2 {
            let a = -SWING + 2.0 * SWING * p;
            pivot + vec2(a.sin(), -a.cos()) * rad
        };
        let ink = v.ink.c32();
        let font = FontId::proportional((radius * 0.09).clamp(8.0, theme.style.font_size));
        // Arc: normal zone in ink, 0…+3 in red.
        let arc = |p0: f32, p1: f32, col, width: f32| {
            let pts: Vec<Pos2> = (0..=32).map(|k| at(p0 + (p1 - p0) * k as f32 / 32.0, radius * 0.82)).collect();
            painter.add(Shape::line(pts, Stroke::new(width, col)));
        };
        arc(0.0, vu_pos(0.0), ink, 1.5);
        arc(vu_pos(0.0), 1.0, v.red.c32(), 4.0);
        // Small dials: label only the main marks so they don't collide.
        let crowded = radius < 110.0;
        for &db in MARKS {
            let p = vu_pos(db);
            let col = if db > 0.0 { v.red.c32() } else { ink };
            painter.line_segment([at(p, radius * 0.82), at(p, radius * 0.88)], Stroke::new(1.5, col));
            if crowded && !MAIN_MARKS.contains(&db) {
                continue;
            }
            let text = if db > 0.0 { format!("+{db:.0}") } else { format!("{db:.0}") };
            painter.text(at(p, radius * 0.95), Align2::CENTER_CENTER, text, font.clone(), col);
        }
        painter.text(at(0.5, radius * 0.55), Align2::CENTER_CENTER, label, FontId::proportional(font.size * 1.4), ink);
        // Needle, clipped to the face.
        let p = pos.clamp(-0.02, 1.06);
        let tip = at(p, radius * 0.9);
        let base = at(p, radius * 0.3);
        painter.line_segment([base, tip], Stroke::new(2.0, v.needle.c32()));
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("VU meter");
        slider(ui, "0 VU =", &mut self.reference_dbfs, -30.0..=0.0, " dBFS", 1.0)
            .on_hover_text("Level that reads 0 VU. −18 dBFS is the common digital reference; raise it for loud masters. Scroll over the meter to change it.");
        ui.checkbox(&mut self.auto_gain, "Auto gain").on_hover_text("Follow the song's loudness (Settings in the top bar).");
        choice(ui, "Dials", &mut self.dials, &[(Dials::Stereo, "Stereo (L / R)"), (Dials::Mono, "Mono")]);
        slider(ui, "Response", &mut self.response_ms, 50.0..=1000.0, " ms", 25.0);
        slider(ui, "Damping", &mut self.damping, 0.4..=1.5, "", 0.05);
        if ui.button("Reset to defaults").clicked() {
            *self = Vu::default();
        }
    }
}
