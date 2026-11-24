//! Views: the visualizations that live inside modules. Each view owns serializable settings plus
//! `#[serde(skip)]` runtime state.
//!
//! Rules for views (see CLAUDE.md):
//! - Colors and visual styling come from the theme, never literals.
//! - Every behavioral number is a setting, shown in the view's settings menu.

pub mod meter;
pub mod waveform;

use egui::{Event, MouseWheelUnit, Response, Ui};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::analysis::AnalysisShared;
use crate::theme::Theme;

#[derive(Clone, Serialize, Deserialize)]
pub enum View {
    Waveform(waveform::Waveform),
    Meter(meter::Meter),
}

/// Space at the top of a module kept clear of important content, so the module's grip
/// (top-left corner) doesn't cover it.
pub const GRIP_CLEARANCE: f32 = 18.0;

/// Everything views may read while drawing.
pub struct ViewCtx<'a> {
    pub theme: &'a Theme,
    pub analysis: &'a Mutex<AnalysisShared>,
}

pub const KINDS: &[(&str, fn() -> View)] = &[
    ("Waveform", || View::Waveform(Default::default())),
    ("Peak meter", || View::Meter(Default::default())),
];

impl View {
    pub fn title(&self) -> &'static str {
        match self {
            View::Waveform(_) => "Waveform",
            View::Meter(_) => "Peak meter",
        }
    }

    /// Draw the view filling `ui`. Right-click opens its settings.
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx, id: u64) {
        let resp = match self {
            View::Waveform(v) => v.ui(ui, cx, id),
            View::Meter(v) => v.ui(ui, cx),
        };
        resp.context_menu(|ui| self.settings_ui(ui));
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.set_min_width(240.0);
        match self {
            View::Waveform(v) => v.settings_ui(ui),
            View::Meter(v) => v.settings_ui(ui),
        }
    }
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
