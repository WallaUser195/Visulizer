//! Beat & tempo: BPM, a pulse on every beat, bar position, and the onset curve with beat marks.

use egui::{Align2, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::{GRIP_CLEARANCE, ViewCtx, choice, slider};

/// Other readings of the tempo shown beside the main number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AltTempo {
    Off,
    Half,
    Double,
    Both,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Beat {
    pub beats_per_bar: f32,
    /// How long the pulse takes to fade after each beat.
    pub pulse_ms: f32,
    pub show_graph: bool,
    pub graph_secs: f32,
    /// Shown tempo range: faster tempos are shown at half, slower at double (pulse follows).
    pub slowest_bpm: f32,
    pub fastest_bpm: f32,
    /// Half / double time shown beside the main number.
    pub alt: AltTempo,
}

impl Default for Beat {
    fn default() -> Self {
        Beat {
            beats_per_bar: 4.0,
            pulse_ms: 250.0,
            show_graph: true,
            graph_secs: 6.0,
            slowest_bpm: 60.0,
            fastest_bpm: 180.0,
            alt: AltTempo::Both,
        }
    }
}

/// Alternate readings outside this range aren't shown (nobody counts 340 BPM).
const ALT_RANGE: std::ops::RangeInclusive<f32> = 40.0..=260.0;

impl Beat {
    /// Factor (a power of two) that brings `bpm` into the shown range.
    fn factor(&self, bpm: f32) -> f64 {
        if bpm <= 0.0 {
            return 1.0;
        }
        let lo = self.slowest_bpm.max(20.0);
        let hi = self.fastest_bpm.max(lo * 2.0);
        let mut f = 1.0f32;
        while bpm * f > hi {
            f /= 2.0;
        }
        while bpm * f < lo {
            f *= 2.0;
        }
        f as f64
    }

    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        let theme = cx.theme;
        let c = &theme.colors;
        let (tempo, beats, onset, now, hop_rate, hops, deep_bar, position) = {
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
            let mut bar_len = None;
            let dt = &a.deep.tempo;
            if a.deep_at(now_frame) && dt.locked {
                // Beat grid from the committed tempo, anchored on the latest heard downbeat (or
                // beat): steady even when the model's own beats waver.
                let to_hop = |f: f64| (f - m.base_frame as f64) / crate::music::HOP as f64;
                let anchor = a
                    .deep
                    .beats
                    .iter()
                    .rev()
                    .find(|b| b.1 && b.0 <= now_frame)
                    .or_else(|| a.deep.beats.iter().rev().find(|b| b.0 <= now_frame))
                    .map(|b| b.0 as f64);
                if let Some(anchor) = anchor {
                    // Study mode: the user set the tempo; show it as is.
                    let f = if a.deep.grid.is_some() { 1.0 } else { self.factor(dt.bpm()) };
                    let p = dt.period / f;
                    let per_bar = ((dt.beats_per_bar.max(1) as f64 * f).round() as u64).clamp(1, 16);
                    let window = (self.graph_secs * crate::audio::DEEP_RATE as f32) as f64;
                    let k_now = ((now_frame as f64 - anchor) / p).floor();
                    heard = ((k_now - window / p).floor() as i64..=k_now as i64).map(|k| to_hop(anchor + k as f64 * p)).collect();
                    tempo.period = (p / crate::music::HOP as f64) as f32;
                    tempo.bpm = dt.bpm() * f as f32;
                    tempo.confidence = 1.0;
                    tempo.count = k_now.max(0.0) as u64 % per_bar + 1;
                    bar_len = Some(per_bar);
                }
            } else if let Some(&last) = heard.last()
                && tempo.period > 0.0
                && tempo.count > 0
            {
                // Live: outside the shown range, rebuild the beats at half or double speed from
                // the last heard beat, keeping the bar count in step.
                let f = self.factor(tempo.bpm);
                if f != 1.0 {
                    let p = tempo.period as f64;
                    let b0 = tempo.count - 1; // index of the last heard beat
                    let (anchor, idx0) = if f > 1.0 {
                        (last, b0 * f as u64)
                    } else {
                        let step = (1.0 / f).round() as u64;
                        (last - (b0 % step) as f64 * p, b0 / step)
                    };
                    let pd = p / f;
                    let k_now = ((now - anchor) / pd).floor().max(0.0);
                    let n = (self.graph_secs as f64 * m.hop_rate as f64 / pd).ceil();
                    heard = ((k_now - n) as i64..=k_now as i64).map(|k| anchor + k as f64 * pd).collect();
                    tempo.period = pd as f32;
                    tempo.bpm *= f as f32;
                    tempo.count = idx0 + k_now as u64 + 1;
                }
            }
            // File / Study: bar and beat from the song's beat grid.
            let position = a.deep.grid.as_ref().and_then(|g| g.position(now_frame));
            (tempo, heard, onset, now, m.hop_rate.max(1.0), now.floor() as u64 + 1, bar_len, position)
        };
        let painter = ui.painter_at(rect);
        let area = Rect::from_min_max(pos2(rect.left(), rect.top() + GRIP_CLEARANCE), rect.max).shrink(6.0);
        let has_tempo = tempo.period > 0.0 && tempo.confidence > 0.05;

        // Top row: BPM and confidence.
        let fs = theme.style.font_size;
        let big = FontId::proportional(fs * 2.2);
        let bpm_text = if has_tempo { format!("{:.0}", tempo.bpm) } else { "–".into() };
        let main = painter.text(area.left_top(), Align2::LEFT_TOP, bpm_text, big.clone(), c.text.c32());
        // Half / double time beside it.
        if has_tempo {
            let mut alts = Vec::new();
            if matches!(self.alt, AltTempo::Half | AltTempo::Both) && ALT_RANGE.contains(&(tempo.bpm / 2.0)) {
                alts.push(format!("half {:.0}", tempo.bpm / 2.0));
            }
            if matches!(self.alt, AltTempo::Double | AltTempo::Both) && ALT_RANGE.contains(&(tempo.bpm * 2.0)) {
                alts.push(format!("double {:.0}", tempo.bpm * 2.0));
            }
            let mid = FontId::proportional(fs * 0.85);
            for (i, t) in alts.iter().enumerate() {
                painter.text(
                    pos2(main.right() + fs * 0.8, main.top() + fs * 0.2 + i as f32 * (mid.size + 2.0)),
                    Align2::LEFT_TOP,
                    t,
                    mid.clone(),
                    c.text_dim.c32(),
                );
            }
        }
        painter.text(
            area.left_top() + vec2(0.0, big.size + 2.0),
            Align2::LEFT_TOP,
            match deep_bar {
                Some(b) => format!("BPM · {b} beats per bar"),
                None => format!("BPM · {:.0}% sure", tempo.confidence * 100.0),
            },
            FontId::proportional(fs * 0.75),
            c.text_dim.c32(),
        );
        if let Some((bar, beat)) = position {
            painter.text(area.right_top(), Align2::RIGHT_TOP, format!("Bar {bar}"), FontId::proportional(fs * 1.4), c.text.c32());
            painter.text(
                area.right_top() + vec2(0.0, fs * 1.6),
                Align2::RIGHT_TOP,
                format!("beat {beat}"),
                FontId::proportional(fs * 0.9),
                c.text_dim.c32(),
            );
        }

        // Pulse: bright on the beat, fading over pulse_ms. Downbeat (beat 1) in the accent color.
        let last = beats.last().copied();
        let since_ms = last.map_or(f32::MAX, |b| ((now - b) / hop_rate as f64 * 1000.0) as f32);
        let pulse = if has_tempo { (1.0 - since_ms / self.pulse_ms.max(1.0)).clamp(0.0, 1.0) } else { 0.0 };
        // Deep mode detects the bar length; otherwise the setting decides.
        let per_bar = deep_bar.unwrap_or(self.beats_per_bar.round().max(1.0) as u64);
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
        slider(ui, "Slowest tempo", &mut self.slowest_bpm, 30.0..=120.0, " BPM", 5.0)
            .on_hover_text("Slower tempos are shown at double time.");
        slider(ui, "Fastest tempo", &mut self.fastest_bpm, 90.0..=300.0, " BPM", 5.0)
            .on_hover_text("Faster tempos are shown at half time. At least twice the slowest.");
        self.fastest_bpm = self.fastest_bpm.max(self.slowest_bpm * 2.0);
        choice(
            ui,
            "Also show",
            &mut self.alt,
            &[(AltTempo::Both, "Half and double time"), (AltTempo::Half, "Half time"), (AltTempo::Double, "Double time"), (AltTempo::Off, "Nothing")],
        );
        slider(ui, "Beats per bar", &mut self.beats_per_bar, 2.0..=12.0, "", 1.0)
            .on_hover_text("Live mode only; Deep mode detects the bar length.");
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
