//! Views: the visualizations that live inside modules. Each view owns serializable settings plus
//! `#[serde(skip)]` runtime state.
//!
//! Rules for views (see CLAUDE.md):
//! - Colors and visual styling come from the theme, never literals.
//! - Every behavioral number is a setting, shown in the view's settings menu.

pub mod beat;
pub mod chart;
pub mod chroma;
pub mod drums;
pub mod fft;
pub mod loudness;
pub mod meter;
pub mod piano;
pub mod pitch;
pub mod scope;
pub mod spectrogram;
pub mod spectrum;
pub mod stems;
pub mod vectorscope;
pub mod vu;
pub mod waveform;

use egui::{Event, MouseWheelUnit, Response, Ui};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::analysis::AnalysisShared;
use crate::gpu::FxParams;
use crate::theme::Theme;

#[derive(Clone, Serialize, Deserialize)]
pub enum View {
    Waveform(waveform::Waveform),
    Meter(meter::Meter),
    Spectrum(spectrum::Spectrum),
    Spectrogram(spectrogram::Spectrogram),
    Scope(scope::Scope),
    Vectorscope(vectorscope::Vectorscope),
    Vu(vu::Vu),
    Loudness(loudness::LoudnessView),
    Piano(piano::Piano),
    Chroma(chroma::Chroma),
    Pitch(pitch::PitchView),
    Beat(beat::Beat),
    Drums(drums::Drums),
    Stems(stems::Stems),
    Chart(chart::Chart),
}

/// Space at the top of a module kept clear of important content, so the module's grip
/// (top-left corner) doesn't cover it.
pub const GRIP_CLEARANCE: f32 = 18.0;

/// Everything views may read while drawing.
pub struct ViewCtx<'a> {
    pub theme: &'a Theme,
    pub analysis: &'a Mutex<AnalysisShared>,
    /// Global loudness-based gain (dB) for views with auto gain on: brings loud and quiet
    /// songs to a similar visual size. See `analysis::AutoGain`.
    pub auto_gain_db: f32,
}

/// A labelled choice shown as a submenu that opens to the side (works inside other menus,
/// unlike a combo box).
pub fn choice<T: PartialEq + Copy>(ui: &mut Ui, label: &str, value: &mut T, options: &[(T, &str)]) {
    let current = options.iter().find(|o| o.0 == *value).map_or("?", |o| o.1);
    ui.menu_button(format!("{label}: {current}"), |ui| {
        for (v, name) in options {
            if ui.selectable_label(*value == *v, *name).clicked() {
                *value = *v;
            }
        }
    });
}

pub const KINDS: &[(&str, fn() -> View)] = &[
    ("Waveform", || View::Waveform(Default::default())),
    ("Spectrum", || View::Spectrum(Default::default())),
    ("Spectrogram", || View::Spectrogram(Default::default())),
    ("Oscilloscope", || View::Scope(Default::default())),
    ("Vectorscope", || View::Vectorscope(Default::default())),
    ("Peak meter", || View::Meter(Default::default())),
    ("VU meter", || View::Vu(Default::default())),
    ("Loudness", || View::Loudness(Default::default())),
    ("Piano", || View::Piano(Default::default())),
    ("Chroma & key", || View::Chroma(Default::default())),
    ("Pitch", || View::Pitch(Default::default())),
    ("Beat & tempo", || View::Beat(Default::default())),
    ("Drums", || View::Drums(Default::default())),
    ("Stems (Deep)", || View::Stems(Default::default())),
    ("Chord chart (File / Study)", || View::Chart(Default::default())),
];

impl View {
    pub fn title(&self) -> &'static str {
        match self {
            View::Waveform(_) => "Waveform",
            View::Meter(_) => "Peak meter",
            View::Spectrum(_) => "Spectrum",
            View::Spectrogram(_) => "Spectrogram",
            View::Scope(_) => "Oscilloscope",
            View::Vectorscope(_) => "Vectorscope",
            View::Vu(_) => "VU meter",
            View::Loudness(_) => "Loudness",
            View::Piano(_) => "Piano",
            View::Chroma(_) => "Chroma & key",
            View::Pitch(_) => "Pitch",
            View::Beat(_) => "Beat & tempo",
            View::Drums(_) => "Drums",
            View::Stems(_) => "Stems",
            View::Chart(_) => "Chord chart",
        }
    }

    /// What this view shows needs Deep mode (stems and trained models), or None. The live
    /// guesses without it weren't reliable enough, so these views wait for Deep mode.
    pub fn needs_deep(&self) -> Option<&'static str> {
        match self {
            View::Pitch(_) => Some("Pitch tracking"),
            View::Stems(_) => Some("Stems"),
            View::Drums(_) => Some("Drum tracking"),
            View::Piano(p) if p.mode == piano::Mode::Notes => Some("Notes and the piano roll"),
            _ => None,
        }
    }

    /// Draw the view filling `ui`. Right-click opens its settings.
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) {
        if let Some(what) = self.needs_deep()
            && !deep_on(ui.ctx())
        {
            let resp = deep_placeholder(ui, cx, what, matches!(self, View::Piano(_)));
            egui::Popup::context_menu(&resp)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| self.settings_ui(ui));
            return;
        }
        let resp = match self {
            View::Waveform(v) => v.ui(ui, cx, id),
            View::Meter(v) => v.ui(ui, cx),
            View::Spectrum(v) => v.ui(ui, cx, id),
            View::Spectrogram(v) => v.ui(ui, cx, id),
            View::Scope(v) => v.ui(ui, cx, id),
            View::Vectorscope(v) => v.ui(ui, cx, id),
            View::Vu(v) => v.ui(ui, cx),
            View::Loudness(v) => v.ui(ui, cx),
            View::Piano(v) => v.ui(ui, cx, id),
            View::Chroma(v) => v.ui(ui, cx, id),
            View::Pitch(v) => v.ui(ui, cx, id),
            View::Beat(v) => v.ui(ui, cx),
            View::Drums(v) => v.ui(ui, cx, id),
            View::Stems(v) => v.ui(ui, cx, id),
            View::Chart(v) => v.ui(ui, cx),
        };
        // Stays open while adjusting; closes on a click outside the menu.
        egui::Popup::context_menu(&resp)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| self.settings_ui(ui));
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.set_min_width(240.0);
        match self {
            View::Waveform(v) => v.settings_ui(ui),
            View::Meter(v) => v.settings_ui(ui),
            View::Spectrum(v) => v.settings_ui(ui),
            View::Spectrogram(v) => v.settings_ui(ui),
            View::Scope(v) => v.settings_ui(ui),
            View::Vectorscope(v) => v.settings_ui(ui),
            View::Vu(v) => v.settings_ui(ui),
            View::Loudness(v) => v.settings_ui(ui),
            View::Piano(v) => v.settings_ui(ui),
            View::Chroma(v) => v.settings_ui(ui),
            View::Pitch(v) => v.settings_ui(ui),
            View::Beat(v) => v.settings_ui(ui),
            View::Drums(v) => v.settings_ui(ui),
            View::Stems(v) => v.settings_ui(ui),
            View::Chart(v) => v.settings_ui(ui),
        }
    }
}

/// Shown instead of a view that needs Deep mode while it's off.
fn deep_placeholder(ui: &mut Ui, cx: &ViewCtx, what: &str, piano: bool) -> Response {
    let (rect, resp) = ui.allocate_exact_size(ui.available_size(), egui::Sense::click());
    let theme = cx.theme;
    let painter = ui.painter_at(rect);
    let size = theme.style.font_size;
    painter.text(
        rect.center() - egui::vec2(0.0, size * 0.7),
        egui::Align2::CENTER_CENTER,
        format!("{what} — Deep mode only"),
        egui::FontId::proportional(size),
        theme.colors.text_dim.c32(),
    );
    let hint = if piano {
        "Turn on Deep in the top bar, or right-click and pick Show: Spectrum on keys"
    } else {
        "Turn on Deep in the top bar (app source, e.g. Spotify)"
    };
    painter.text(
        rect.center() + egui::vec2(0.0, size * 0.7),
        egui::Align2::CENTER_CENTER,
        hint,
        egui::FontId::proportional(size * 0.75),
        theme.colors.text_dim.c32().gamma_multiply(0.7),
    );
    resp
}

/// Whether Deep mode is on (set by the app each frame), for views and their settings menus.
pub fn deep_on(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp(egui::Id::NULL.with("deep_on"))).unwrap_or(false)
}

pub fn set_deep_on(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::NULL.with("deep_on"), on));
}

/// Whether a file is playing (File / Study mode; set by the app each frame).
pub fn file_on(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp(egui::Id::NULL.with("file_on"))).unwrap_or(false)
}

pub fn set_file_on(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::NULL.with("file_on"), on));
}

/// Mouse-wheel notches over `resp` this frame (fractional trackpad scrolling is accumulated).
/// Returns (whole steps, shift held). Consumes the scroll so containers don't also scroll.
pub fn wheel_steps(ui: &Ui, resp: &Response) -> (f32, bool) {
    if !resp.hovered() {
        return (0.0, false);
    }
    let mut raw = 0.0;
    let mut shift = false;
    ui.input(|i| {
        for e in &i.events {
            if let Event::MouseWheel { unit, delta, modifiers, .. } = e {
                // Shift+wheel often arrives as horizontal scroll, so count both axes.
                let d = delta.y + delta.x;
                raw += match unit {
                    MouseWheelUnit::Point => d / 50.0,
                    _ => d,
                };
                shift |= modifiers.shift;
            }
        }
    });
    if raw == 0.0 {
        return (0.0, false);
    }
    let id = resp.id.with("wheel_acc");
    let whole = ui.data_mut(|d| {
        let acc = d.get_temp_mut_or_default::<f32>(id);
        *acc += raw;
        let w = acc.trunc();
        *acc -= w;
        w
    });
    ui.ctx().input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
    (whole, shift)
}

/// A labelled slider row for settings menus. Scrolling over the slider moves it by `step`
/// (Shift: step / 10).
pub fn slider(
    ui: &mut Ui,
    label: &str,
    v: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
    step: f32,
) -> Response {
    let decimals = if step >= 1.0 { 0 } else { (-step.log10()).ceil() as usize + 1 };
    ui.horizontal(|ui| {
        ui.label(label);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let mut r = ui.add(egui::Slider::new(v, range.clone()).suffix(suffix).max_decimals(decimals));
            let (steps, fine) = wheel_steps(ui, &r);
            if steps != 0.0 {
                let s = if fine { step / 10.0 } else { step };
                *v = (((*v + steps * s) / s).round() * s).clamp(*range.start(), *range.end());
                r.mark_changed();
            }
            r
        })
        .inner
    })
    .inner
}

/// Per-view effect settings. The look (glow strength, radius) comes from the theme; the view
/// decides whether to use glow and how long its trails last.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FxSettings {
    pub glow: bool,
    /// Multiplies the theme's glow for this module.
    pub glow_amount: f32,
    /// Phosphor persistence in seconds (scaled by the theme's trail_scale). 0 = no trails.
    pub trails_secs: f32,
}

impl Default for FxSettings {
    fn default() -> Self {
        FxSettings { glow: true, glow_amount: 1.0, trails_secs: 0.0 }
    }
}

impl FxSettings {
    pub fn with_trails(trails_secs: f32) -> Self {
        FxSettings { trails_secs, ..Default::default() }
    }

    /// `theme_glow`: the theme's per-view-kind glow multiplier (e.g. `theme.scope.glow`).
    pub fn params(&self, ui: &Ui, theme: &Theme, theme_glow: f32) -> FxParams {
        FxParams {
            trails_secs: self.trails_secs * theme.fx.trail_scale,
            dt: ui.input(|i| i.stable_dt).clamp(0.0, 0.1),
            glow: if self.glow { theme.fx.glow * theme_glow * self.glow_amount } else { 0.0 },
            glow_radius_px: theme.fx.glow_radius * ui.ctx().pixels_per_point(),
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        ui.checkbox(&mut self.glow, "Glow");
        ui.add_enabled_ui(self.glow, |ui| {
            slider(ui, "  Glow amount", &mut self.glow_amount, 0.0..=3.0, "×", 0.1)
                .on_hover_text("Multiplies the theme's glow for this module.");
        });
        slider(ui, "Trails", &mut self.trails_secs, 0.0..=2.0, " s", 0.05);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FreqAxis {
    /// Equal width per octave (like a piano keyboard).
    Log,
    Linear,
    /// Perceptual pitch scale: roughly linear below 1 kHz, logarithmic above.
    Mel,
}

fn mel(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_inv(m: f32) -> f32 {
    700.0 * (10f32.powf(m / 2595.0) - 1.0)
}

impl FreqAxis {
    /// Position (0..1) of frequency `f` on an axis spanning `lo..hi`.
    pub fn to_t(self, f: f32, lo: f32, hi: f32) -> f32 {
        match self {
            FreqAxis::Log => (f.max(1.0) / lo).ln() / (hi / lo).ln(),
            FreqAxis::Linear => (f - lo) / (hi - lo),
            FreqAxis::Mel => (mel(f) - mel(lo)) / (mel(hi) - mel(lo)),
        }
    }

    pub fn to_freq(self, t: f32, lo: f32, hi: f32) -> f32 {
        match self {
            FreqAxis::Log => lo * (hi / lo).powf(t),
            FreqAxis::Linear => lo + (hi - lo) * t,
            FreqAxis::Mel => mel_inv(mel(lo) + (mel(hi) - mel(lo)) * t),
        }
    }

    pub fn choice(&mut self, ui: &mut Ui) {
        choice(ui, "Axis", self, &[(FreqAxis::Mel, "Mel"), (FreqAxis::Log, "Log (octaves)"), (FreqAxis::Linear, "Linear")]);
    }
}

/// Grid frequencies with labels.
pub const FREQ_GRID: &[(f32, &str)] = &[
    (20.0, "20"),
    (50.0, "50"),
    (100.0, "100"),
    (200.0, "200"),
    (500.0, "500"),
    (1000.0, "1k"),
    (2000.0, "2k"),
    (5000.0, "5k"),
    (10000.0, "10k"),
    (20000.0, "20k"),
];

/// Pitch class (0 = C) of a frequency, A4 = 440 Hz.
pub fn pitch_class(f: f32) -> usize {
    let midi = 69.0 + 12.0 * (f.max(1.0) / 440.0).log2();
    (midi.round() as i64).rem_euclid(12) as usize
}

/// What audio a view looks at: the whole mix, or (in Deep mode) one separated stem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioSource {
    #[default]
    Mix,
    Vocals,
    Drums,
    Bass,
    Other,
    Guitar,
    Piano,
}

impl AudioSource {
    /// Stem index for `AnalysisShared::copy_*_from` (None = the mix).
    pub fn stem(self) -> Option<usize> {
        use crate::ml::{STEM_BASS, STEM_DRUMS, STEM_GUITAR, STEM_OTHER, STEM_PIANO, STEM_VOCALS};
        match self {
            AudioSource::Mix => None,
            AudioSource::Vocals => Some(STEM_VOCALS),
            AudioSource::Drums => Some(STEM_DRUMS),
            AudioSource::Bass => Some(STEM_BASS),
            AudioSource::Other => Some(STEM_OTHER),
            AudioSource::Guitar => Some(STEM_GUITAR),
            AudioSource::Piano => Some(STEM_PIANO),
        }
    }

    /// Stems are only offered while Deep mode is on (without it the view uses the whole mix).
    pub fn choice(&mut self, ui: &mut Ui) {
        let deep = deep_on(ui.ctx());
        let options = [
            (AudioSource::Mix, "Whole mix"),
            (AudioSource::Vocals, "Vocals"),
            (AudioSource::Drums, "Drums"),
            (AudioSource::Bass, "Bass"),
            (AudioSource::Other, "Other instruments"),
            (AudioSource::Guitar, "Guitar (6 stems)"),
            (AudioSource::Piano, "Piano (6 stems)"),
        ];
        let current = options.iter().find(|o| o.0 == *self).map_or("?", |o| o.1);
        let shown = if deep || *self == AudioSource::Mix { current.to_string() } else { format!("{current} (Deep off: whole mix)") };
        ui.menu_button(format!("Listen to: {shown}"), |ui| {
            for (v, name) in options {
                let enabled = deep || v == AudioSource::Mix;
                let r = ui.add_enabled(enabled, egui::Button::selectable(*self == v, name));
                if r.clicked() {
                    *self = v;
                }
                if v == AudioSource::Mix && !deep {
                    ui.label(egui::RichText::new("Stems need Deep mode").small().weak());
                }
            }
        });
    }
}

/// Which channel(s) a view analyzes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Channel {
    Mid,
    Side,
    Left,
    Right,
    /// Left and right drawn separately.
    Stereo,
}

impl Channel {
    pub fn sample(self, f: [f32; 2], which: usize) -> f32 {
        match self {
            Channel::Mid => 0.5 * (f[0] + f[1]),
            Channel::Side => 0.5 * (f[0] - f[1]),
            Channel::Left => f[0],
            Channel::Right => f[1],
            Channel::Stereo => f[which.min(1)],
        }
    }

    /// Number of separate signals this produces.
    pub fn count(self) -> usize {
        if self == Channel::Stereo { 2 } else { 1 }
    }

    pub fn choice(&mut self, ui: &mut Ui, allow_stereo: bool) {
        let mut opts = vec![
            (Channel::Mid, "Mid (L+R)"),
            (Channel::Side, "Side (L−R)"),
            (Channel::Left, "Left"),
            (Channel::Right, "Right"),
        ];
        if allow_stereo {
            opts.push((Channel::Stereo, "Left + Right"));
        }
        choice(ui, "Channel", self, &opts);
    }
}

/// Draw frequency grid lines and labels. `along_x`: frequency runs horizontally.
pub fn freq_grid(
    painter: &egui::Painter,
    rect: egui::Rect,
    axis: FreqAxis,
    lo: f32,
    hi: f32,
    along_x: bool,
    theme: &Theme,
    labels: bool,
) {
    let stroke = egui::Stroke::new(theme.style.line_width, theme.colors.grid.c32());
    let font = egui::FontId::proportional(theme.style.font_size * 0.7);
    // Labels need about 3 characters of room; skip ones that would overlap the previous.
    let min_gap = font.size * 2.6;
    let mut last_label = f32::MIN;
    for &(f, label) in FREQ_GRID {
        if f < lo || f > hi {
            continue;
        }
        let t = axis.to_t(f, lo, hi);
        if along_x {
            let x = rect.left() + t * rect.width();
            painter.vline(x, rect.y_range(), stroke);
            if labels && x - last_label >= min_gap {
                last_label = x;
                painter.text(
                    egui::pos2(x + 3.0, rect.bottom() - 2.0),
                    egui::Align2::LEFT_BOTTOM,
                    label,
                    font.clone(),
                    theme.colors.text_dim.c32(),
                );
            }
        } else {
            let y = rect.bottom() - t * rect.height();
            painter.hline(rect.x_range(), y, stroke);
            let pos = rect.bottom() - y;
            if labels && pos - last_label >= font.size * 1.2 {
                last_label = pos;
                painter.text(
                    egui::pos2(rect.left() + 3.0, y - 1.0),
                    egui::Align2::LEFT_BOTTOM,
                    label,
                    font.clone(),
                    theme.colors.text_dim.c32(),
                );
            }
        }
    }
}

// ---- Music helpers -----------------------------------------------------------------------

pub fn midi_to_hz(m: f32) -> f32 {
    440.0 * 2f32.powf((m - 69.0) / 12.0)
}

pub fn hz_to_midi(f: f32) -> f32 {
    69.0 + 12.0 * (f.max(1.0) / 440.0).log2()
}

/// "A4", "C#3", …
pub fn note_name(midi: i32) -> String {
    format!("{}{}", crate::music::PITCH_CLASSES[midi.rem_euclid(12) as usize], midi.div_euclid(12) - 1)
}

pub fn is_black_key(midi: i32) -> bool {
    matches!(midi.rem_euclid(12), 1 | 3 | 6 | 8 | 10)
}
