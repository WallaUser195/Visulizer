//! The start screen (pick a mode) and file mode's screens: analysis progress and the transport
//! bar (play/pause, position, whole-song overview to seek in).

use std::path::PathBuf;

use egui::{Align2, FontId, Rect, RichText, Sense, Stroke, Ui, pos2, vec2};

use crate::filemode::{FileTrack, clock};
use crate::theme::Theme;

/// Which screen the app shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Launcher,
    /// Live capture (Deep mode is a toggle within it).
    Live,
    File,
    /// File playback with the guided checks (Study mode).
    Study,
}

impl Screen {
    /// Playing a file (File or Study).
    pub fn is_file(self) -> bool {
        matches!(self, Screen::File | Screen::Study)
    }
}

pub enum LaunchAction {
    Live,
    Deep,
    /// Open a file (None = ask with the file dialog).
    File(Option<PathBuf>),
    /// Open a file to study.
    Study(Option<PathBuf>),
}

/// The start screen: one card per mode, plus recent files.
pub fn launcher(ui: &mut Ui, theme: &Theme, recent: &[PathBuf]) -> Option<LaunchAction> {
    let c = &theme.colors;
    let fs = theme.style.font_size;
    let mut action = None;
    let cards: [(&str, &str, LaunchAction); 4] = [
        ("Live", "Visualize whatever is playing right now: any app or device. Starts instantly.", LaunchAction::Live),
        (
            "Deep",
            "Spotify, delayed a few seconds so trained models can look ahead: stems, notes, pitch, chords, beats.",
            LaunchAction::Deep,
        ),
        (
            "File",
            "Open an audio file. Everything is analyzed first at the highest quality, then it plays here.",
            LaunchAction::File(None),
        ),
        (
            "Study",
            "Open a song and check its tempo, bars, key and sections with guidance, for chord charts and simple sheet music.",
            LaunchAction::Study(None),
        ),
    ];
    let n_cards = cards.len() as f32;
    let card_w = 240.0f32.min((ui.available_width() - 64.0) / n_cards).max(140.0);
    let card_h = 150.0;
    let total_w = card_w * n_cards + (n_cards - 1.0) * 16.0;
    let top = ui.max_rect().top() + (ui.available_height() * 0.22).max(24.0);
    let left = ui.max_rect().center().x - total_w / 2.0;
    let painter = ui.painter().clone();
    painter.text(pos2(ui.max_rect().center().x, top - fs * 3.2), Align2::CENTER_CENTER, "Visualizer", FontId::proportional(fs * 2.2), c.text.c32());
    painter.text(
        pos2(ui.max_rect().center().x, top - fs * 1.3),
        Align2::CENTER_CENTER,
        "Choose a mode (the Modes button in the top bar comes back here)",
        FontId::proportional(fs * 0.85),
        c.text_dim.c32(),
    );
    for (i, (title, text, act)) in cards.into_iter().enumerate() {
        let rect = Rect::from_min_size(pos2(left + i as f32 * (card_w + 16.0), top), vec2(card_w, card_h));
        let resp = ui.interact(rect, ui.scope_id().with(("mode", i)), Sense::click());
        let hovered = resp.hovered();
        painter.rect(
            rect,
            theme.style.corner_radius,
            if hovered { c.panel_alt.c32().gamma_multiply(1.2) } else { c.panel_alt.c32() },
            Stroke::new(if hovered { 1.5 } else { 1.0 }, if hovered { c.accent.c32() } else { c.grid.c32() }),
            egui::StrokeKind::Inside,
        );
        painter.text(rect.left_top() + vec2(16.0, 14.0), Align2::LEFT_TOP, title, FontId::proportional(fs * 1.5), c.text.c32());
        let galley = painter.layout(text.to_string(), FontId::proportional(fs * 0.85), c.text_dim.c32(), card_w - 32.0);
        painter.galley(rect.left_top() + vec2(16.0, 18.0 + fs * 1.8), galley, c.text_dim.c32());
        if resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
            action = Some(act);
        }
    }
    // Recent files under the cards.
    let list_top = top + card_h + 28.0;
    if !recent.is_empty() {
        let area = Rect::from_min_size(pos2(left, list_top), vec2(total_w, ui.max_rect().bottom() - list_top - 8.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(area));
        child.label(RichText::new("Recent files").color(c.text_dim.c32()).small());
        for p in recent.iter().take(8) {
            let name = p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into_owned());
            let exists = p.exists();
            child.horizontal(|ui| {
                if ui.add_enabled(exists, egui::Button::new("Study").small()).on_hover_text("Open in Study mode").clicked() {
                    action = Some(LaunchAction::Study(Some(p.clone())));
                }
                let r = ui.add_enabled(exists, egui::Button::new(name).frame(false)).on_hover_text(p.display().to_string());
                if r.clicked() {
                    action = Some(LaunchAction::File(Some(p.clone())));
                }
            });
        }
    }
    painter.text(
        pos2(ui.max_rect().center().x, ui.max_rect().bottom() - fs),
        Align2::CENTER_CENTER,
        "Tip: drop an audio file on the window to open it",
        FontId::proportional(fs * 0.75),
        c.text_dim.c32().gamma_multiply(0.7),
    );
    action
}

pub enum ProgressAction {
    Cancel,
    OpenOther,
    Back,
}

/// While a file is being analyzed (or failed to).
pub fn progress(ui: &mut Ui, theme: &Theme, name: &str, text: &str, fraction: f32, error: Option<&str>) -> Option<ProgressAction> {
    let c = &theme.colors;
    let fs = theme.style.font_size;
    let mut action = None;
    let w = 420.0f32.min(ui.available_width() - 40.0);
    let rect = Rect::from_center_size(ui.max_rect().center(), vec2(w, 150.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    child.vertical_centered(|ui| {
        ui.label(RichText::new(name).size(fs * 1.2).color(c.text.c32()));
        ui.add_space(10.0);
        match error {
            Some(e) => {
                ui.label(RichText::new(e).color(c.clip.c32()));
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Open another file…").clicked() {
                        action = Some(ProgressAction::OpenOther);
                    }
                    if ui.button("Back").clicked() {
                        action = Some(ProgressAction::Back);
                    }
                });
            }
            None => {
                ui.add(egui::ProgressBar::new(fraction).desired_width(w).text(format!("{text}  {:.0}%", fraction * 100.0)));
                ui.add_space(6.0);
                ui.label(
                    RichText::new("Analyzing the whole song at the highest quality. Results are kept, so it opens instantly next time.")
                        .small()
                        .color(c.text_dim.c32()),
                );
                ui.add_space(8.0);
                if ui.button("Cancel").clicked() {
                    action = Some(ProgressAction::Cancel);
                }
            }
        }
    });
    action
}

pub enum TransportAction {
    Toggle,
    Seek(u64),
    Speed(f32),
}

/// Playback speeds offered on the transport bar.
const SPEEDS: [f32; 7] = [0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25];

/// Play/pause, position, and the whole-song overview (click or drag to seek).
pub fn transport(
    ui: &mut Ui,
    theme: &Theme,
    track: &FileTrack,
    pos: u64,
    playing: bool,
    speed: f32,
    grid: Option<&crate::study::Grid>,
) -> Option<TransportAction> {
    let c = &theme.colors;
    let fs = theme.style.font_size;
    let mut action = None;
    let rate = crate::filemode::RATE as f64;
    ui.horizontal(|ui| {
        // Play / pause, drawn (the bundled font has no media glyphs).
        let (r, resp) = ui.allocate_exact_size(vec2(28.0, 28.0), Sense::click());
        let col = if resp.hovered() { c.accent.c32() } else { c.text.c32() };
        let ctr = r.center();
        if playing {
            for dx in [-4.5, 4.5] {
                ui.painter().rect_filled(Rect::from_center_size(ctr + vec2(dx, 0.0), vec2(4.0, 14.0)), 1.0, col);
            }
        } else {
            ui.painter().add(egui::Shape::convex_polygon(
                vec![ctr + vec2(-5.0, -8.0), ctr + vec2(8.0, 0.0), ctr + vec2(-5.0, 8.0)],
                col,
                Stroke::NONE,
            ));
        }
        if resp.on_hover_text(if playing { "Pause (Space)" } else { "Play (Space)" }).clicked() {
            action = Some(TransportAction::Toggle);
        }
        ui.label(RichText::new(clock(pos as f64 / rate)).monospace().color(c.text.c32()));

        // Speed (pitch stays the same).
        let label = if (speed - 1.0).abs() < 1e-3 { "Speed 1×".to_string() } else { format!("Speed {speed:.2}×") };
        ui.menu_button(label, |ui| {
            for s in SPEEDS {
                if ui.selectable_label((s - speed).abs() < 1e-3, format!("{s}×")).clicked() {
                    action = Some(TransportAction::Speed(s));
                }
            }
        })
        .response
        .on_hover_text("Play slower or faster without changing pitch");

        // Overview: peak per slice; the played part in the accent color.
        let end_w = fs * 3.2;
        let w = (ui.available_width() - end_w - 8.0).max(40.0);
        let (bar, resp) = ui.allocate_exact_size(vec2(w, 28.0), Sense::click_and_drag());
        let painter = ui.painter_at(bar);
        painter.rect_filled(bar, theme.style.corner_radius * 0.5, theme.meter.track.c32());
        let len = track.len().max(1) as f32;
        // Study mode: sections as alternating bands with their names.
        if let Some(g) = grid {
            for (i, s) in g.sections.iter().enumerate() {
                let end = g.sections.get(i + 1).map_or(track.len(), |n| n.start);
                let x0 = bar.left() + bar.width() * s.start as f32 / len;
                let x1 = bar.left() + bar.width() * end as f32 / len;
                if i % 2 == 1 {
                    painter.rect_filled(Rect::from_x_y_ranges(x0..=x1, bar.y_range()), 0.0, c.grid.c32().gamma_multiply(0.5));
                }
                painter.vline(x0, bar.y_range(), Stroke::new(1.0, c.grid.c32()));
                painter.text(pos2(x0 + 3.0, bar.top() + 1.0), Align2::LEFT_TOP, &s.name, FontId::proportional(fs * 0.65), c.text_dim.c32());
            }
        }
        let played_x = bar.left() + bar.width() * pos as f32 / len;
        let n = track.overview.len().max(1);
        let peak = track.overview.iter().copied().fold(1e-3, f32::max);
        let step = (n as f32 / bar.width()).max(1.0);
        let mut x = bar.left();
        while x < bar.right() {
            let i0 = ((x - bar.left()) / bar.width() * n as f32) as usize;
            let i1 = (i0 + step as usize).min(n);
            let v = track.overview[i0.min(n - 1)..i1.max(i0 + 1).min(n)].iter().copied().fold(0.0, f32::max) / peak;
            let h = (v * bar.height() * 0.45).max(0.5);
            let col = if x <= played_x { c.accent.c32() } else { c.text_dim.c32().gamma_multiply(0.6) };
            painter.vline(x, (bar.center().y - h)..=(bar.center().y + h), Stroke::new(1.0, col));
            x += 2.0;
        }
        // Drag: show where it will go; seek on release (or on a plain click).
        let to_frame = |px: f32| (((px - bar.left()) / bar.width()).clamp(0.0, 1.0) * len) as u64;
        let mut head = played_x;
        if let Some(p) = resp.interact_pointer_pos() {
            head = p.x.clamp(bar.left(), bar.right());
            painter.text(
                pos2(head + 4.0, bar.top() + 2.0),
                Align2::LEFT_TOP,
                clock(to_frame(head) as f64 / rate),
                FontId::monospace(fs * 0.7),
                c.text.c32(),
            );
        }
        painter.vline(head, bar.y_range(), Stroke::new(2.0, c.text.c32()));
        if (resp.drag_stopped() || resp.clicked())
            && let Some(p) = resp.interact_pointer_pos()
        {
            action = Some(TransportAction::Seek(to_frame(p.x)));
        }
        ui.label(RichText::new(clock(track.secs())).monospace().color(c.text_dim.c32()));
    });
    action
}
