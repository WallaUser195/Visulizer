//! Frequency spectrum: line, filled area, or fractional-octave bars, with smoothing and peak hold.

use egui::{Response, Sense, Ui};
use serde::{Deserialize, Serialize};

use super::fft::{self, Analyzer};
use super::{Channel, FreqAxis, FxSettings, ViewCtx, freq_grid, pitch_class, slider};
use crate::gpu::bars::{Bar, BarBatch};
use crate::gpu::lines::LineBatch;
use crate::gpu::{Layer, SceneCallback, size_px};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Style {
    Line,
    Fill,
    LineFill,
    /// Fractional-octave bands.
    Bars,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorBy {
    /// Theme gradient, bottom → top.
    Height,
    /// Each frequency colored by its musical note (theme note colors).
    Note,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Spectrum {
    /// FFT size as a power of two.
    pub fft_log2: u32,
    pub channel: Channel,
    pub style: Style,
    pub color_by: ColorBy,
    pub axis: FreqAxis,
    pub min_hz: f32,
    pub max_hz: f32,
    pub db_min: f32,
    pub db_max: f32,
    /// Tilt in dB per octave around 1 kHz. ~3–4.5 makes typical music look flat.
    pub slope_db_oct: f32,
    /// Rise smoothing (0 = instant).
    pub attack_ms: f32,
    /// Fall speed.
    pub release_db_per_s: f32,
    pub bands_per_octave: f32,
    pub bar_gap_px: f32,
    pub peak_hold: bool,
    pub peak_hold_secs: f32,
    pub peak_release_db_per_s: f32,
    pub show_grid: bool,
    pub fx: FxSettings,
    #[serde(skip)]
    rt: Runtime,
}

impl Default for Spectrum {
    fn default() -> Self {
        Spectrum {
            fft_log2: 13,
            channel: Channel::Mid,
            style: Style::LineFill,
            color_by: ColorBy::Height,
            axis: FreqAxis::Log,
            min_hz: 20.0,
            max_hz: 20_000.0,
            db_min: -90.0,
            db_max: 0.0,
            slope_db_oct: 3.0,
            attack_ms: 0.0,
            release_db_per_s: 60.0,
            bands_per_octave: 6.0,
            bar_gap_px: 2.0,
            peak_hold: true,
            peak_hold_secs: 1.0,
            peak_release_db_per_s: 20.0,
            show_grid: true,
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
    /// Smoothed display values (dB) per point, per channel.
    display: [Vec<f32>; 2],
    peaks: [Vec<f32>; 2],
    peak_age: [Vec<f32>; 2],
    /// Point layout the smoothing buffers belong to.
    layout_key: (usize, u32, u32, u32, u32),
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Runtime::default()
    }
}

/// Points to evaluate: (frequency span, x position 0..1 or bar extent) for the current style.
fn points(s: &Spectrum, width_px: f32) -> Vec<(f32, f32, f32, f32)> {
    let (lo, hi) = (s.min_hz.max(1.0), s.max_hz.max(s.min_hz + 1.0));
    if s.style == Style::Bars {
        // Bands at fractional-octave spacing, starting at the low edge.
        let n_oct = (hi / lo).log2();
        let n = ((n_oct * s.bands_per_octave.max(1.0)).round() as usize).max(1);
        (0..n)
            .map(|i| {
                let f0 = lo * 2f32.powf(i as f32 / s.bands_per_octave);
                let f1 = lo * 2f32.powf((i + 1) as f32 / s.bands_per_octave);
                (f0, f1, s.axis.to_t(f0, lo, hi), s.axis.to_t(f1, lo, hi))
            })
            .collect()
    } else {
        let n = (width_px as usize / 2).clamp(16, 2048);
        (0..n)
            .map(|i| {
                let t0 = i as f32 / n as f32;
                let t1 = (i + 1) as f32 / n as f32;
                (s.axis.to_freq(t0, lo, hi), s.axis.to_freq(t1, lo, hi), t0, t1)
            })
            .collect()
    }
}

impl Spectrum {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        if rect.width() < 4.0 || rect.height() < 4.0 {
            return resp;
        }
        let theme = cx.theme;
        let ppp = ui.ctx().pixels_per_point();
        let size = size_px(rect, ppp);
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        let n_fft = 1usize << self.fft_log2.clamp(fft::MIN_LOG2, fft::MAX_LOG2);

        let rt = &mut self.rt;
        if rt.analyzer.as_ref().is_none_or(|a| a.size != n_fft) {
            rt.analyzer = Some(Analyzer::new(n_fft));
        }
        rt.frames.clear();
        let rate = {
            let a = cx.analysis.lock();
            a.copy_latest(n_fft, &mut rt.frames);
            a.rate
        };
        let pts = points(self, size[0] as f32);
        let key = (pts.len(), self.style as u32, self.min_hz.to_bits(), self.max_hz.to_bits(), self.axis as u32);
        let floor = self.db_min - 1.0;
        let rt = &mut self.rt;
        if rt.layout_key != key {
            rt.layout_key = key;
            for c in 0..2 {
                rt.display[c] = vec![floor; pts.len()];
                rt.peaks[c] = vec![floor; pts.len()];
                rt.peak_age[c] = vec![0.0; pts.len()];
            }
        }

        let channels = self.channel.count();
        let mut values: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        if rate > 0 && !rt.frames.is_empty() {
            let bin_hz = rate as f32 / n_fft as f32;
            let analyzer = rt.analyzer.as_mut().expect("created above");
            for c in 0..channels {
                // Zero-pad at the front if history is shorter than the FFT.
                let pad = n_fft.saturating_sub(rt.frames.len());
                let input = std::iter::repeat_n(0.0, pad).chain(rt.frames.iter().map(|f| self.channel.sample(*f, c)));
                analyzer.magnitudes_db(input, &mut rt.mags);
                values[c] = pts
                    .iter()
                    .map(|&(f0, f1, _, _)| {
                        let fc = (f0 * f1).sqrt();
                        fft::span_db(&rt.mags, bin_hz, f0, f1) + self.slope_db_oct * (fc / 1000.0).log2()
                    })
                    .collect();
            }
        }

        // Ballistics: optional attack smoothing, linear-in-dB release, peak hold.
        let attack_k = if self.attack_ms > 0.0 { 1.0 - (-dt * 1000.0 / self.attack_ms).exp() } else { 1.0 };
        let fall = self.release_db_per_s * dt;
        let peak_fall = self.peak_release_db_per_s * dt;
        for c in 0..channels {
            for i in 0..pts.len() {
                let v = values[c].get(i).copied().unwrap_or(floor).max(floor);
                let d = &mut rt.display[c][i];
                *d = if v > *d { *d + (v - *d) * attack_k } else { v.max(*d - fall) };
                let (p, age) = (&mut rt.peaks[c][i], &mut rt.peak_age[c][i]);
                if *d >= *p {
                    *p = *d;
                    *age = 0.0;
                } else {
                    *age += dt;
                    if *age > self.peak_hold_secs {
                        *p = (*p - peak_fall).max(*d);
                    }
                }
            }
        }

        // ---- Draw ----
        if self.show_grid {
            let painter = ui.painter_at(rect);
            freq_grid(&painter, rect, self.axis, self.min_hz, self.max_hz, true, theme, true);
            let stroke = egui::Stroke::new(theme.style.line_width, theme.colors.grid.c32());
            let mut d = (self.db_max / 12.0).floor() * 12.0;
            while d > self.db_min {
                let y = rect.bottom() - (d - self.db_min) / (self.db_max - self.db_min) * rect.height();
                painter.hline(rect.x_range(), y, stroke);
                d -= 12.0;
            }
        }

        let range = (self.db_max - self.db_min).max(1.0);
        let y_of = |db: f32| -1.0 + 2.0 * ((db - self.db_min) / range).clamp(0.0, 1.0);
        let x_of = |t: f32| -1.0 + 2.0 * t;
        let st = &theme.spectrum;
        let mut layers = Vec::new();
        let note_color = |f0: f32, f1: f32| -> [f32; 4] { theme.notes[pitch_class((f0 * f1).sqrt())].f32() };

        for c in 0..channels {
            let disp = &rt.display[c];
            let line_color = if channels == 2 {
                if c == 0 { theme.colors.left.f32() } else { theme.colors.right.f32() }
            } else {
                st.line.f32()
            };
            match self.style {
                Style::Bars => {
                    let gap = 2.0 * self.bar_gap_px / size[0] as f32;
                    let bars = pts
                        .iter()
                        .zip(disp)
                        .map(|(&(f0, f1, t0, t1), &d)| {
                            let (x0, x1) = (x_of(t0), (x_of(t1) - gap).max(x_of(t0) + 2.0 / size[0] as f32));
                            let color = match (self.color_by, channels) {
                                (ColorBy::Note, _) => note_color(f0, f1),
                                (_, 2) => line_color,
                                _ => [0.0; 4],
                            };
                            Bar { rect: [x0, -1.0, x1, y_of(d)], color }
                        })
                        .collect();
                    layers.push(Layer::Bars(BarBatch { bars, gradient: st.gradient.clone(), y_range: [-1.0, 1.0], opacity: 1.0 }));
                }
                Style::Fill | Style::LineFill => {
                    let bars = pts
                        .iter()
                        .zip(disp)
                        .map(|(&(f0, f1, t0, t1), &d)| {
                            let color = if self.color_by == ColorBy::Note { note_color(f0, f1) } else { [0.0; 4] };
                            Bar { rect: [x_of(t0), -1.0, x_of(t1), y_of(d)], color }
                        })
                        .collect();
                    let opacity = if channels == 2 { st.fill_alpha * 0.6 } else { st.fill_alpha };
                    layers.push(Layer::Bars(BarBatch { bars, gradient: st.gradient.clone(), y_range: [-1.0, 1.0], opacity }));
                }
                Style::Line => {}
            }
            if matches!(self.style, Style::Line | Style::LineFill) {
                let mut line = LineBatch::new(line_color, st.line_width * ppp, false);
                for (&(_, _, t0, t1), &d) in pts.iter().zip(disp) {
                    line.push(x_of(0.5 * (t0 + t1)), y_of(d), 1.0);
                }
                layers.push(Layer::Lines(line));
            }
            if self.peak_hold {
                let mut line = LineBatch::new(st.peak.f32(), ppp, false);
                for (&(_, _, t0, t1), &p) in pts.iter().zip(&rt.peaks[c]) {
                    if self.style == Style::Bars {
                        line.push(x_of(t0), y_of(p), 1.0);
                        line.push(x_of(t1), y_of(p), 1.0);
                    } else {
                        line.push(x_of(0.5 * (t0 + t1)), y_of(p), 1.0);
                    }
                }
                layers.push(Layer::Lines(line));
            }
        }

        let fx = self.fx.params(ui, theme);
        ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(rect, SceneCallback { id, size, fx, layers }));
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Spectrum");
        egui::ComboBox::from_id_salt("style").selected_text(format!("Style: {:?}", self.style)).show_ui(ui, |ui| {
            ui.selectable_value(&mut self.style, Style::LineFill, "Line + fill");
            ui.selectable_value(&mut self.style, Style::Line, "Line");
            ui.selectable_value(&mut self.style, Style::Fill, "Fill");
            ui.selectable_value(&mut self.style, Style::Bars, "Octave bars");
        });
        egui::ComboBox::from_id_salt("color_by")
            .selected_text(match self.color_by {
                ColorBy::Height => "Color: gradient",
                ColorBy::Note => "Color: note colors",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.color_by, ColorBy::Height, "Gradient (by height)");
                ui.selectable_value(&mut self.color_by, ColorBy::Note, "Note colors (by pitch)");
            });
        self.channel.combo(ui, true);
        self.axis.combo(ui);
        if self.style == Style::Bars {
            slider(ui, "Bands per octave", &mut self.bands_per_octave, 1.0..=24.0, "", 1.0);
            slider(ui, "Bar gap", &mut self.bar_gap_px, 0.0..=8.0, " px", 1.0);
        }
        ui.separator();
        let mut log2 = self.fft_log2 as f32;
        slider(ui, "FFT size (2^n)", &mut log2, fft::MIN_LOG2 as f32..=fft::MAX_LOG2 as f32, "", 1.0)
            .on_hover_text("Larger = finer frequency detail, slower response. 13 = 8192 samples.");
        self.fft_log2 = log2.round() as u32;
        slider(ui, "Low freq", &mut self.min_hz, 10.0..=1000.0, " Hz", 10.0);
        slider(ui, "High freq", &mut self.max_hz, 1000.0..=24000.0, " Hz", 500.0);
        slider(ui, "Floor", &mut self.db_min, -140.0..=-30.0, " dB", 6.0);
        slider(ui, "Ceiling", &mut self.db_max, -40.0..=20.0, " dB", 3.0);
        slider(ui, "Slope", &mut self.slope_db_oct, 0.0..=6.0, " dB/oct", 0.5);
        ui.separator();
        slider(ui, "Attack", &mut self.attack_ms, 0.0..=500.0, " ms", 10.0);
        slider(ui, "Release", &mut self.release_db_per_s, 5.0..=300.0, " dB/s", 5.0);
        ui.checkbox(&mut self.peak_hold, "Peak hold");
        ui.add_enabled_ui(self.peak_hold, |ui| {
            slider(ui, "  Hold", &mut self.peak_hold_secs, 0.0..=5.0, " s", 0.25);
            slider(ui, "  Fall", &mut self.peak_release_db_per_s, 2.0..=120.0, " dB/s", 2.0);
        });
        ui.checkbox(&mut self.show_grid, "Grid");
        ui.separator();
        self.fx.ui(ui);
        if ui.button("Reset to defaults").clicked() {
            *self = Spectrum::default();
        }
    }
}
