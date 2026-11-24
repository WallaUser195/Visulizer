//! EBU R128 loudness: momentary / short-term / integrated LUFS, loudness range, true peak,
//! and a short-term history graph against a target level.

use egui::{Align2, Color32, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::{GRIP_CLEARANCE, ViewCtx, slider};
use crate::analysis::{LOUDNESS_RATE, LUFS_FLOOR};

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LoudnessView {
    /// Reference loudness (Spotify normalizes to about −14 LUFS).
    pub target_lufs: f32,
    pub history_secs: f32,
    /// Bottom of the graph and bars.
    pub scale_min: f32,
    pub show_momentary: bool,
    pub show_graph: bool,
    /// Start a new integrated measurement after this much silence (between songs). 0 = never.
    pub auto_reset_secs: f32,
}

impl Default for LoudnessView {
    fn default() -> Self {
        LoudnessView {
            target_lufs: -14.0,
            history_secs: 60.0,
            scale_min: -36.0,
            show_momentary: true,
            show_graph: true,
            auto_reset_secs: 1.5,
        }
    }
}

const HELP: [&str; 5] = [
    "Loudness of the last 0.4 seconds, in LUFS.",
    "Loudness of the last 3 seconds, in LUFS.",
    "Loudness of the whole song so far, in LUFS. Spotify plays songs at about −14.",
    "Loudness range: how much the loudness varies over the song, in LU. Low = heavily compressed.",
    "Highest true (inter-sample) peak since the reset, in dBTP. Above −1 can distort once encoded.",
];

fn fmt_lufs(v: f32) -> String {
    if v <= LUFS_FLOOR + 0.05 { "–".into() } else { format!("{v:.1}") }
}

impl LoudnessView {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        let theme = cx.theme;
        let c = &theme.colors;
        let lt = &theme.loudness;
        let (l, history) = {
            let mut a = cx.analysis.lock();
            a.loudness_ctl.auto_reset_silence_secs = self.auto_reset_secs;
            let n = (self.history_secs as f64 * LOUDNESS_RATE) as usize;
            let all: Vec<(f32, f32)> = a.loudness_history_now().copied().collect();
            let history: Vec<(f32, f32)> = all[all.len().saturating_sub(n)..].to_vec();
            let mut l = a.loudness.clone_summary();
            // Readouts for what's heard now (Deep mode delays the audio).
            if let Some(&(m, s)) = all.last()
                && a.delay_frames > 0
            {
                l.momentary = m;
                l.short_term = s;
            }
            (l, history)
        };

        let painter = ui.painter_at(rect);
        let area = Rect::from_min_max(pos2(rect.left(), rect.top() + GRIP_CLEARANCE), rect.max).shrink(6.0);
        let fs = theme.style.font_size;
        let dim = c.text_dim.c32();

        // Readouts: label above value. Fonts and labels shrink to fit narrow modules.
        let tp = l.true_peak_max[0].max(l.true_peak_max[1]);
        // (long label, short label, value, color, explanation)
        let readouts: [(&str, &str, String, Color32); 5] = [
            ("MOMENTARY", "M", fmt_lufs(l.momentary), lt.momentary.c32()),
            ("SHORT-TERM", "S", fmt_lufs(l.short_term), lt.short_term.c32()),
            ("INTEGRATED", "I", fmt_lufs(l.integrated), lt.integrated.c32()),
            ("RANGE LU", "LRA", if l.integrated > LUFS_FLOOR { format!("{:.1}", l.range) } else { "–".into() }, c.text.c32()),
            ("TRUE PEAK", "TP", if tp > -100.0 { format!("{tp:.1}") } else { "–".into() }, if tp > -1.0 { c.clip.c32() } else { c.text.c32() }),
        ];
        let col_w = area.width() / readouts.len() as f32;
        // "-23.4" is about 2.6 em wide.
        let big = FontId::proportional((col_w / 2.8).clamp(fs * 0.8, fs * 1.9));
        let small = FontId::proportional(fs * 0.75);
        let short_labels = col_w < small.size * 7.5;
        let row_h = fs * 0.9 + big.size + 6.0;
        for (i, (label, short, value, col)) in readouts.iter().enumerate() {
            let x = area.left() + col_w * (i as f32 + 0.5);
            let shown = if short_labels { *short } else { *label };
            painter.text(pos2(x, area.top()), Align2::CENTER_TOP, shown, small.clone(), dim);
            painter.text(pos2(x, area.top() + fs * 0.9), Align2::CENTER_TOP, value, big.clone(), *col);
            let cell = Rect::from_min_size(pos2(x - col_w * 0.5, area.top()), vec2(col_w, row_h));
            ui.interact(cell, ui.scope_id().with(("loudness_help", i)), Sense::hover())
                .on_hover_text(format!("{label}\n{}", HELP[i]));
        }
        let mins = l.since_reset / 60.0;
        let info = if short_labels {
            format!("LUFS · {:.0}:{:02.0}", mins.floor(), l.since_reset % 60.0)
        } else {
            format!("LUFS · integrated over {:.0}:{:02.0} · click to reset", mins.floor(), l.since_reset % 60.0)
        };
        painter.text(pos2(area.center().x, area.top() + row_h), Align2::CENTER_TOP, info, small.clone(), dim);
        if resp.clicked() {
            cx.analysis.lock().loudness_ctl.reset_requested = true;
        }

        // Bars for momentary and short-term along the bottom, with a target marker.
        let bar_h = (fs * 0.7).max(6.0);
        let bars_top = area.bottom() - 2.0 * bar_h - 4.0;
        let to_t = |v: f32| ((v - self.scale_min) / -self.scale_min).clamp(0.0, 1.0);
        let track = theme.meter.track.c32();
        let radius = theme.style.corner_radius * 0.5;
        for (k, (v, col)) in [(l.momentary, lt.momentary.c32()), (l.short_term, lt.short_term.c32())].into_iter().enumerate() {
            let r = Rect::from_min_size(pos2(area.left(), bars_top + k as f32 * (bar_h + 4.0)), vec2(area.width(), bar_h));
            painter.rect_filled(r, radius, track);
            let fill = Rect::from_min_size(r.min, vec2(r.width() * to_t(v), r.height()));
            painter.rect_filled(fill, radius, col);
        }
        let tx = area.left() + area.width() * to_t(self.target_lufs);
        painter.vline(tx, bars_top - 2.0..=area.bottom(), Stroke::new(2.0, lt.target.c32()));
        let graph_top = area.top() + row_h + fs + 4.0;
        let graph_bottom = bars_top - 8.0;

        // History graph.
        if self.show_graph {
            let g = Rect::from_min_max(pos2(area.left(), graph_top), pos2(area.right(), graph_bottom));
            if g.height() > 30.0 {
                let grid = Stroke::new(theme.style.line_width, c.grid.c32());
                let y_of = |v: f32| g.bottom() - to_t(v) * g.height();
                // Grid every 6 LU; labels only as often as they fit.
                let step_px = g.height() * 6.0 / -self.scale_min;
                let label_every = (small.size * 1.3 / step_px).ceil().max(1.0) as i32;
                let mut d = 0.0;
                let mut k = 0;
                while d >= self.scale_min {
                    let y = y_of(d);
                    painter.hline(g.x_range(), y, grid);
                    if k % label_every == 0 {
                        painter.text(pos2(g.left() + 2.0, y - 1.0), Align2::LEFT_BOTTOM, format!("{d:.0}"), small.clone(), dim);
                    }
                    d -= 6.0;
                    k += 1;
                }
                painter.hline(g.x_range(), y_of(self.target_lufs), Stroke::new(1.5, lt.target.c32().gamma_multiply(0.8)));
                if l.integrated > LUFS_FLOOR {
                    painter.hline(g.x_range(), y_of(l.integrated), Stroke::new(1.0, lt.integrated.c32()));
                }
                let n = (self.history_secs as f64 * LOUDNESS_RATE).max(2.0) as usize;
                let x_of = |i: usize| g.right() - (history.len() - 1 - i) as f32 / (n - 1) as f32 * g.width();
                let series = |pick: fn(&(f32, f32)) -> f32, col: Color32, w: f32| {
                    let pts: Vec<Pos2> = history.iter().enumerate().map(|(i, h)| pos2(x_of(i), y_of(pick(h)))).collect();
                    if pts.len() > 1 {
                        painter.add(Shape::line(pts, Stroke::new(w, col)));
                    }
                };
                if self.show_momentary {
                    series(|h| h.0, lt.momentary.c32().gamma_multiply(0.5), 1.0);
                }
                series(|h| h.1, lt.short_term.c32(), 2.0);
            }
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Loudness (EBU R128)");
        slider(ui, "Target", &mut self.target_lufs, -30.0..=-5.0, " LUFS", 1.0)
            .on_hover_text("Spotify normalizes to about −14 LUFS.");
        slider(ui, "History", &mut self.history_secs, 10.0..=600.0, " s", 10.0);
        slider(ui, "Scale bottom", &mut self.scale_min, -60.0..=-18.0, " LUFS", 3.0);
        slider(ui, "Auto reset after silence", &mut self.auto_reset_secs, 0.0..=10.0, " s", 0.5)
            .on_hover_text("Starts a fresh integrated measurement for each song. 0 = never.");
        ui.checkbox(&mut self.show_graph, "History graph");
        ui.checkbox(&mut self.show_momentary, "Momentary in graph");
        if ui.button("Reset to defaults").clicked() {
            *self = LoudnessView::default();
        }
    }
}
