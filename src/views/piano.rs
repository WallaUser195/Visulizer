//! Piano: the spectrum folded onto a keyboard. Each key lights up in its note color by how much
//! of that note is sounding, with bars above.

use egui::{Color32, Rect, Response, Sense, Stroke, Ui, pos2};
use serde::{Deserialize, Serialize};

use super::fft::{self, Analyzer};
use super::{FxSettings, ViewCtx, is_black_key, midi_to_hz, note_name, slider};
use crate::gpu::bars::{Bar, BarBatch};
use crate::gpu::{Layer, SceneCallback, size_px};

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Piano {
    pub low_key: f32,
    pub high_key: f32,
    pub fft_log2: u32,
    pub db_min: f32,
    pub db_max: f32,
    pub release_db_per_s: f32,
    /// Only light a note when it's louder than both neighbors (cuts smear between semitones).
    pub peaks_only: bool,
    pub show_bars: bool,
    pub show_labels: bool,
    pub auto_gain: bool,
    pub fx: FxSettings,
    #[serde(skip)]
    rt: Runtime,
}

impl Default for Piano {
    fn default() -> Self {
        Piano {
            low_key: 28.0, // E1
            high_key: 96.0, // C7
            fft_log2: 14,
            db_min: -60.0,
            db_max: -15.0,
            release_db_per_s: 40.0,
            peaks_only: true,
            show_bars: true,
            show_labels: true,
            auto_gain: true,
            fx: FxSettings::default(),
            rt: Runtime::default(),
        }
    }
}

#[derive(Default)]
struct Runtime {
    analyzer: Option<Analyzer>,
    frames: Vec<[f32; 2]>,
    mags: Vec<f32>,
    level: Vec<f32>,
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Runtime::default()
    }
}

/// Horizontal extent of every key (in white-key units) for a range.
fn key_layout(low: i32, high: i32) -> (Vec<(i32, f32, f32)>, f32) {
    let mut keys = Vec::new();
    let mut white = 0.0f32;
    for m in low..=high {
        if is_black_key(m) {
            keys.push((m, white - 0.3, white + 0.3));
        } else {
            keys.push((m, white, white + 1.0));
            white += 1.0;
        }
    }
    (keys, white.max(1.0))
}

impl Piano {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 20.0 || rect.height() < 20.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        let (low, high) = (self.low_key.round() as i32, self.high_key.round().max(self.low_key + 12.0) as i32);
        let n_keys = (high - low + 1) as usize;
        let n_fft = 1usize << self.fft_log2.clamp(12, fft::MAX_LOG2);

        let rt = &mut self.rt;
        if rt.analyzer.as_ref().is_none_or(|a| a.size != n_fft) {
            rt.analyzer = Some(Analyzer::new(n_fft));
        }
        if rt.level.len() != n_keys {
            rt.level = vec![self.db_min; n_keys];
        }
        rt.frames.clear();
        let rate = {
            let a = cx.analysis.lock();
            a.copy_latest(n_fft, &mut rt.frames);
            a.rate
        };
        let auto = if self.auto_gain { cx.auto_gain_db } else { 0.0 };
        let mut now = vec![self.db_min - 1.0; n_keys];
        if rate > 0 && !rt.frames.is_empty() {
            let pad = n_fft.saturating_sub(rt.frames.len());
            let input = std::iter::repeat_n(0.0, pad).chain(rt.frames.iter().map(|f| 0.5 * (f[0] + f[1])));
            rt.analyzer.as_mut().expect("created").magnitudes_db(input, &mut rt.mags);
            let bin_hz = rate as f32 / n_fft as f32;
            for (i, v) in now.iter_mut().enumerate() {
                let m = (low + i as i32) as f32;
                *v = fft::span_db(&rt.mags, bin_hz, midi_to_hz(m - 0.5), midi_to_hz(m + 0.5)) + auto;
            }
            if self.peaks_only {
                let raw = now.clone();
                for i in 0..n_keys {
                    let l = if i > 0 { raw[i - 1] } else { f32::MIN };
                    let r = raw.get(i + 1).copied().unwrap_or(f32::MIN);
                    if raw[i] < l || raw[i] < r {
                        now[i] = self.db_min - 1.0;
                    }
                }
            }
        }
        let fall = self.release_db_per_s * dt;
        for (lv, v) in rt.level.iter_mut().zip(&now) {
            *lv = v.max(*lv - fall).max(self.db_min - 1.0);
        }
        let range = (self.db_max - self.db_min).max(1.0);
        let t_of = |db: f32| ((db - self.db_min) / range).clamp(0.0, 1.0);

        // Layout: keyboard along the bottom, bars above.
        let kb_h = (rect.height() * 0.22).clamp(24.0, 90.0);
        let label_h = if self.show_labels { theme.style.font_size * 0.9 } else { 0.0 };
        let kb = Rect::from_min_max(pos2(rect.left(), rect.bottom() - kb_h - label_h), pos2(rect.right(), rect.bottom() - label_h));
        let bars_rect = Rect::from_min_max(rect.min, pos2(rect.right(), kb.top() - 3.0));
        let (keys, whites) = key_layout(low, high);
        let unit = kb.width() / whites;

        if self.show_bars && bars_rect.height() > 8.0 {
            let size = size_px(bars_rect, ppp);
            let bars = keys
                .iter()
                .enumerate()
                .map(|(i, &(m, x0, x1))| {
                    let t = t_of(rt.level[i]);
                    let cx_ = (x0 + x1) * 0.5 / whites;
                    let w = 0.6 / whites;
                    let mut c = theme.notes[m.rem_euclid(12) as usize].f32();
                    c[3] *= 0.35 + 0.65 * t;
                    let y1 = -1.0 + 2.0 * t;
                    Bar { rect: [-1.0 + 2.0 * (cx_ - w * 0.5), -1.0, -1.0 + 2.0 * (cx_ + w * 0.5), y1], color: c }
                })
                .collect();
            let layers = vec![Layer::Bars(BarBatch { bars, gradient: theme.spectrum.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 })];
            let fx = self.fx.params(ui, theme, theme.piano.glow);
            ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(bars_rect, SceneCallback { id, size, fx, layers }));
        }

        // Keyboard: white keys first, black keys on top.
        let painter = ui.painter_at(rect);
        let outline = Stroke::new(1.0, theme.colors.grid.c32());
        let lit = |base: Color32, m: i32, t: f32| -> Color32 {
            let note = theme.notes[m.rem_euclid(12) as usize].c32();
            base.lerp_to_gamma(note, t.powf(1.6))
        };
        for black in [false, true] {
            for (i, &(m, x0, x1)) in keys.iter().enumerate() {
                if is_black_key(m) != black {
                    continue;
                }
                let r = if black {
                    Rect::from_min_max(pos2(kb.left() + x0 * unit, kb.top()), pos2(kb.left() + x1 * unit, kb.top() + kb.height() * 0.62))
                } else {
                    Rect::from_min_max(pos2(kb.left() + x0 * unit + 0.5, kb.top()), pos2(kb.left() + x1 * unit - 0.5, kb.bottom()))
                };
                let base = if black { theme.piano.black.c32() } else { theme.piano.white.c32() };
                let radius = (unit * 0.15).min(3.0);
                painter.rect(r, radius, lit(base, m, t_of(rt.level[i])), outline, egui::StrokeKind::Inside);
                if self.show_labels && m.rem_euclid(12) == 0 {
                    painter.text(
                        pos2(r.center().x, rect.bottom()),
                        egui::Align2::CENTER_BOTTOM,
                        note_name(m),
                        egui::FontId::proportional(theme.style.font_size * 0.7),
                        theme.colors.text_dim.c32(),
                    );
                }
            }
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Piano");
        slider(ui, "Lowest key", &mut self.low_key, 21.0..=84.0, "", 1.0).on_hover_text(note_name(self.low_key.round() as i32));
        slider(ui, "Highest key", &mut self.high_key, 48.0..=108.0, "", 1.0).on_hover_text(note_name(self.high_key.round() as i32));
        ui.checkbox(&mut self.peaks_only, "Strongest notes only")
            .on_hover_text("Light a key only when it's louder than both neighbors.");
        ui.checkbox(&mut self.show_bars, "Bars above keys");
        ui.checkbox(&mut self.show_labels, "C labels");
        ui.checkbox(&mut self.auto_gain, "Auto gain").on_hover_text("Follow the song's loudness (Settings in the top bar).");
        slider(ui, "Floor", &mut self.db_min, -120.0..=-30.0, " dB", 3.0);
        slider(ui, "Ceiling", &mut self.db_max, -40.0..=10.0, " dB", 3.0);
        slider(ui, "Release", &mut self.release_db_per_s, 5.0..=200.0, " dB/s", 5.0);
        let mut log2 = self.fft_log2 as f32;
        slider(ui, "FFT size (2^n)", &mut log2, 12.0..=fft::MAX_LOG2 as f32, "", 1.0)
            .on_hover_text("Bass notes need large FFTs to tell apart; 14 = 16384 samples.");
        self.fft_log2 = log2.round() as u32;
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Piano::default();
        }
    }
}
