//! Beat & tempo: BPM, a pulse on every beat, bar position, and the onset curve with beat marks.

use egui::{Align2, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::{GRIP_CLEARANCE, ViewCtx, slider};

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Beat {
    pub beats_per_bar: f32,
    /// How long the pulse takes to fade after each beat.
    pub pulse_ms: f32,
    pub show_graph: bool,
    pub graph_secs: f32,
}

impl Default for Beat {
    fn default() -> Self {
        Beat { beats_per_bar: 4.0, pulse_ms: 250.0, show_graph: true, graph_secs: 6.0 }
    }
}

impl Beat {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        let theme = cx.theme;
        let c = &theme.colors;
        let (tempo, beats, onset, now, hop_rate, hops) = {
            let a = cx.analysis.lock();
            let m = &a.music;
            let n = (self.graph_secs * m.hop_rate) as usize;
            let now = a.now_hop();
            let onset: Vec<f32> = m.recent(&m.onset, now, n);
            let mut tempo = m.tempo.clone();
            // Only beats that have been heard; the bar counter excludes the ones still ahead.
            let ahead = m.beats.iter().filter(|b| **b > now).count() as u64;
            tempo.count = tempo.count.saturating_sub(ahead);
            let mut heard: Vec<f64> = m.beats.iter().copied().filter(|b| *b <= now).collect();
            // Deep mode: beats and downbeats from the beat model.
            let now_frame = a.now_frame();
            if a.delay_frames > 0 && a.deep.covers(now_frame) && a.deep.beats.len() >= 3 {
                let to_hop = |f: u64| f.saturating_sub(m.base_frame) as f64 / crate::music::HOP as f64;
                let b: Vec<(u64, bool)> = a.deep.beats.iter().copied().filter(|b| b.0 <= now_frame).collect();
                if b.len() >= 3 {
                    let mut gaps: Vec<u64> = b.windows(2).rev().take(8).map(|w| w[1].0 - w[0].0).collect();
                    gaps.sort_unstable();
                    let median = gaps[gaps.len() / 2].max(1) as f32;
                    tempo.period = median / crate::music::HOP as f32;
                    tempo.bpm = 60.0 * crate::audio::DEEP_RATE as f32 / median;
                    tempo.confidence = 1.0;
                    // Bar position from the last downbeat.
                    let since_down = b.iter().rev().take_while(|x| !x.1).count() as u64;
                    tempo.count = since_down + 1;
                    heard = b.iter().map(|x| to_hop(x.0)).collect();
                }
            }
            (tempo, heard, onset, now, m.hop_rate.max(1.0), now.floor() as u64 + 1)
        };
        let painter = ui.painter_at(rect);
        let area = Rect::from_min_max(pos2(rect.left(), rect.top() + GRIP_CLEARANCE), rect.max).shrink(6.0);
        let has_tempo = tempo.period > 0.0 && tempo.confidence > 0.05;

        // Top row: BPM and confidence.
        let fs = theme.style.font_size;
        let big = FontId::proportional(fs * 2.2);
        let bpm_text = if has_tempo { format!("{:.0}", tempo.bpm) } else { "–".into() };
        painter.text(area.left_top(), Align2::LEFT_TOP, bpm_text, big.clone(), c.text.c32());
        painter.text(
            area.left_top() + vec2(0.0, big.size + 2.0),
            Align2::LEFT_TOP,
            format!("BPM · {:.0}% sure", tempo.confidence * 100.0),
            FontId::proportional(fs * 0.75),
            c.text_dim.c32(),
        );

        // Pulse: bright on the beat, fading over pulse_ms. Downbeat (beat 1) in the accent color.
        let last = beats.last().copied();
        let since_ms = last.map_or(f32::MAX, |b| ((now - b) / hop_rate as f64 * 1000.0) as f32);
        let pulse = if has_tempo { (1.0 - since_ms / self.pulse_ms.max(1.0)).clamp(0.0, 1.0) } else { 0.0 };
        let per_bar = self.beats_per_bar.round().max(1.0) as u64;
        let beat_in_bar = tempo.count.saturating_sub(1) % per_bar;
        let downbeat = beat_in_bar == 0;
        let graph_h = if self.show_graph { (area.height() * 0.4).max(30.0) } else { 0.0 };
        let pulse_area = Rect::from_min_max(pos2(area.left(), area.top() + big.size + fs + 4.0), pos2(area.right(), area.bottom() - graph_h - 4.0));
        let center = pulse_area.center();
        let r_max = (pulse_area.width().min(pulse_area.height()) * 0.42).max(4.0);
        let col = if downbeat { c.accent.c32() } else { theme.loudness.short_term.c32() };
        painter.circle_stroke(center, r_max, Stroke::new(1.0, c.grid.c32()));
        painter.circle_filled(center, r_max * (0.35 + 0.65 * pulse), col.gamma_multiply(0.15 + 0.85 * pulse));

        // Bar position dots.
        let dot_r = (r_max * 0.07).clamp(3.0, 7.0);
        let spacing = dot_r * 3.2;
        let start = center.x - spacing * (per_bar as f32 - 1.0) * 0.5;
        for i in 0..per_bar {
            let p = pos2(start + spacing * i as f32, pulse_area.bottom() - dot_r - 2.0);
            let on = has_tempo && i == beat_in_bar;
            painter.circle_filled(p, dot_r, if on { col } else { c.grid.c32() });
        }

        // Onset curve with beat markers (past = solid, predicted = faint).
        if self.show_graph && !onset.is_empty() {
            let g = Rect::from_min_max(pos2(area.left(), area.bottom() - graph_h), area.max);
            painter.rect_filled(g, theme.style.corner_radius * 0.5, theme.meter.track.c32());
            let n = (self.graph_secs * hop_rate) as usize;
            let max = onset.iter().copied().fold(1e-6, f32::max);
            let first_hop = hops as f64 - onset.len() as f64;
            let x_of = |hop: f64| -> f32 { g.right() - ((now - hop) / n.max(1) as f64) as f32 * g.width() };
            let pts: Vec<Pos2> = onset.iter().enumerate().map(|(i, v)| pos2(x_of(first_hop + i as f64), g.bottom() - v / max * g.height() * 0.9)).collect();
            painter.add(Shape::line(pts, Stroke::new(1.5, theme.loudness.momentary.c32())));
            for b in &beats {
                let x = x_of(*b);
                if x >= g.left() {
                    painter.vline(x, g.y_range(), Stroke::new(1.5, c.accent.with_alpha_mul(0.8)));
                }
            }
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Beat & tempo");
        slider(ui, "Beats per bar", &mut self.beats_per_bar, 2.0..=12.0, "", 1.0);
        slider(ui, "Pulse length", &mut self.pulse_ms, 50.0..=1000.0, " ms", 25.0);
        ui.checkbox(&mut self.show_graph, "Onset graph");
        slider(ui, "Graph length", &mut self.graph_secs, 2.0..=20.0, " s", 1.0);
        ui.label(
            egui::RichText::new("The first beat of the bar is a guess; tempo needs a few seconds to lock on.")
                .small()
                .color(ui.visuals().weak_text_color()),
        );
        if ui.button("Reset to defaults").clicked() {
            *self = Beat::default();
        }
    }
}
