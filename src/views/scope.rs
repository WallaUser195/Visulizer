//! Oscilloscope with a filtered rising-edge trigger, so periodic material holds still.

use egui::{Response, Sense, Stroke, Ui};
use serde::{Deserialize, Serialize};

use super::{AudioSource, Channel, FxSettings, ViewCtx, choice, slider, wheel_steps};
use crate::gpu::lines::LineBatch;
use crate::gpu::{Layer, SceneCallback, size_px};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Trigger {
    /// Free-running: always shows the newest audio.
    Off,
    /// Align to the most recent rising crossing of the trigger level.
    Rising,
    /// Show a whole number of periods of the detected pitch and trigger on it: sustained
    /// notes stand perfectly still.
    Pitch,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Scope {
    /// Whole mix, or one Deep mode stem.
    pub source: AudioSource,
    pub window_ms: f32,
    pub channel: Channel,
    pub trigger: Trigger,
    pub trigger_level: f32,
    /// The trigger looks at a low-passed copy of the signal; lower = locks to bass notes.
    pub trigger_filter_hz: f32,
    pub gain_db: f32,
    /// Periods shown in pitch-lock mode.
    pub pitch_periods: f32,
    pub auto_gain: bool,
    pub show_grid: bool,
    pub fx: FxSettings,
    #[serde(skip)]
    rt: Runtime,
}

impl Default for Scope {
    fn default() -> Self {
        Scope {
            source: AudioSource::Mix,
            window_ms: 25.0,
            channel: Channel::Mid,
            trigger: Trigger::Rising,
            trigger_level: 0.0,
            trigger_filter_hz: 250.0,
            gain_db: 0.0,
            pitch_periods: 2.0,
            auto_gain: true,
            show_grid: true,
            fx: FxSettings::with_trails(0.06),
            rt: Runtime::default(),
        }
    }
}

#[derive(Default, Clone)]
struct Runtime {
    frames: Vec<[f32; 2]>,
    filtered: Vec<f32>,
    gain_shown_at: f64,
}

impl Scope {
    fn window_frames(&self, rate: u32, pitch_hz: Option<f32>) -> usize {
        match pitch_hz {
            Some(f) => (self.pitch_periods.max(1.0) * rate as f32 / f) as usize,
            None => (self.window_ms / 1000.0 * rate as f32) as usize,
        }
    }

    /// Index into `frames` where the display window starts.
    fn find_trigger(&mut self, n: usize, rate: u32, filter_hz: f32) -> usize {
        let frames = &self.rt.frames;
        let latest = frames.len().saturating_sub(n);
        if self.trigger == Trigger::Off || latest < 2 {
            return latest;
        }
        let a = 1.0 - (-2.0 * std::f32::consts::PI * filter_hz / rate as f32).exp();
        let f = &mut self.rt.filtered;
        f.clear();
        let mut y = frames.first().map_or(0.0, |fr| self.channel.sample(*fr, 0));
        for fr in frames {
            y += a * (self.channel.sample(*fr, 0) - y);
            f.push(y);
        }
        // Small hysteresis so noise riding on the crossing doesn't count.
        let hyst = 0.002;
        let level = self.trigger_level;
        let mut armed = false;
        let mut found = None;
        for i in 1..=latest {
            if f[i] < level - hyst {
                armed = true;
            }
            if armed && f[i - 1] < level && f[i] >= level {
                found = Some(i);
                armed = false;
            }
        }
        found.unwrap_or(latest)
    }

    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 4.0 || rect.height() < 4.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let size = size_px(rect, ppp);
        let now = ui.input(|i| i.time);
        let (steps, fine) = wheel_steps(ui, &resp);
        if steps != 0.0 {
            self.gain_db = (self.gain_db + steps * if fine { 0.1 } else { 1.0 }).clamp(-30.0, 40.0);
            self.rt.gain_shown_at = now;
        }

        // Pitch lock: latest confident pitch from the analysis, if any.
        let mut pitch_hz = None;
        let rate = {
            let a = cx.analysis.lock();
            if self.trigger == Trigger::Pitch {
                let recent = (0.2 * a.music.hop_rate) as usize;
                // The scope shows the whole mix, which the bass dominates: lock to the bass line.
                pitch_hz = a.music.recent(&a.music.bass, a.now_hop(), recent).into_iter().rev().find(|p| p.f0 > 0.0 && p.confidence > 0.4).map(|p| p.f0);
            }
            if a.rate > 0 {
                let n = self.window_frames(a.rate, pitch_hz);
                // Search back up to one window or 50 ms (one period of 20 Hz) for a trigger.
                let search = n.max(a.rate as usize / 20);
                self.rt.frames.clear();
                a.copy_recent_from(self.source.stem(), n + search, &mut self.rt.frames);
            }
            a.rate
        };

        if self.show_grid {
            let painter = ui.painter_at(rect);
            let stroke = Stroke::new(theme.style.line_width, theme.colors.grid.c32());
            for i in 1..4 {
                painter.hline(rect.x_range(), rect.top() + rect.height() * i as f32 / 4.0, stroke);
            }
            for i in 1..10 {
                painter.vline(rect.left() + rect.width() * i as f32 / 10.0, rect.y_range(), stroke);
            }
        }

        let mut layers = Vec::new();
        if rate > 0 && !self.rt.frames.is_empty() {
            let n = self.window_frames(rate, pitch_hz).clamp(2, self.rt.frames.len());
            let filter = pitch_hz.map_or(self.trigger_filter_hz, |f| f * 1.5);
            let start = self.find_trigger(n, rate, filter);
            let gain = 10f32.powf((self.gain_db + if self.auto_gain { cx.auto_gain_db } else { 0.0 }) / 20.0);
            let window = &self.rt.frames[start..(start + n).min(self.rt.frames.len())];
            let cols = size[0] as usize;
            for c in 0..self.channel.count() {
                let color = match (self.channel, c) {
                    (super::Channel::Stereo, 0) => theme.colors.left.f32(),
                    (super::Channel::Stereo, _) => theme.colors.right.f32(),
                    _ => theme.scope.color.f32(),
                };
                let mut line = LineBatch::new(color, theme.scope.line_width * ppp, false);
                let x_of = |i: usize| -1.0 + 2.0 * i as f32 / (n - 1).max(1) as f32;
                let y_of = |v: f32| (v * gain).clamp(-1.05, 1.05);
                if window.len() > cols * 2 {
                    // More samples than pixels: draw each column's min and max (in time order).
                    let per = window.len() as f32 / cols as f32;
                    for col in 0..cols {
                        let s = (col as f32 * per) as usize;
                        let e = (((col + 1) as f32 * per) as usize).min(window.len()).max(s + 1);
                        let (mut lo, mut hi, mut lo_i, mut hi_i) = (f32::MAX, f32::MIN, s, s);
                        for (k, fr) in window[s..e].iter().enumerate() {
                            let v = self.channel.sample(*fr, c);
                            if v < lo {
                                lo = v;
                                lo_i = s + k;
                            }
                            if v > hi {
                                hi = v;
                                hi_i = s + k;
                            }
                        }
                        let (a, b) = if lo_i <= hi_i { ((lo_i, lo), (hi_i, hi)) } else { ((hi_i, hi), (lo_i, lo)) };
                        line.push(x_of(a.0), y_of(a.1), 1.0);
                        line.push(x_of(b.0), y_of(b.1), 1.0);
                    }
                } else {
                    for (i, fr) in window.iter().enumerate() {
                        line.push(x_of(i), y_of(self.channel.sample(*fr, c)), 1.0);
                    }
                }
                layers.push(Layer::Lines(line));
            }
        }
        let fx = self.fx.params(ui, theme, theme.scope.glow);
        ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(rect, SceneCallback { id, size, fx, layers }));

        let since = (now - self.rt.gain_shown_at) as f32;
        let font = egui::FontId::proportional(theme.style.font_size * 0.75);
        let dim = theme.colors.text_dim.c32();
        let label = match pitch_hz {
            Some(f) => format!("{} · {:.0} periods", super::note_name(super::hz_to_midi(f).round() as i32), self.pitch_periods),
            None => format!("{:.0} ms", self.window_ms),
        };
        ui.painter().text(rect.left_bottom() + egui::vec2(4.0, -3.0), egui::Align2::LEFT_BOTTOM, label, font.clone(), dim);
        if resp.hovered() || since < 1.5 {
            ui.painter().text(
                rect.right_top() + egui::vec2(-6.0, 4.0),
                egui::Align2::RIGHT_TOP,
                format!("Gain {:+.1} dB", self.gain_db),
                font,
                dim,
            );
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Oscilloscope");
        slider(ui, "Time window", &mut self.window_ms, 1.0..=200.0, " ms", 1.0);
        slider(ui, "Gain", &mut self.gain_db, -30.0..=40.0, " dB", 1.0);
        self.source.choice(ui);
        self.channel.choice(ui, true);
        ui.checkbox(&mut self.auto_gain, "Auto gain").on_hover_text("Follow the song's loudness (Settings in the top bar).");
        choice(
            ui,
            "Trigger",
            &mut self.trigger,
            &[(Trigger::Rising, "Rising edge"), (Trigger::Pitch, "Pitch lock"), (Trigger::Off, "Off (free-running)")],
        );
        if self.trigger == Trigger::Pitch {
            slider(ui, "  Periods", &mut self.pitch_periods, 1.0..=8.0, "", 1.0);
        }
        ui.add_enabled_ui(self.trigger != Trigger::Off, |ui| {
            slider(ui, "  Level", &mut self.trigger_level, -0.5..=0.5, "", 0.01);
            slider(ui, "  Trigger filter", &mut self.trigger_filter_hz, 20.0..=5000.0, " Hz", 10.0);
        });
        ui.checkbox(&mut self.show_grid, "Grid");
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Scope::default();
        }
    }
}
