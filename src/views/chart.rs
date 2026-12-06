//! Chord chart (File / Study): the song as rows of bars with the chord names where they change,
//! a new row at each section (named on the left), the current bar highlighted and kept in view.
//! Click a bar to play from there.

use egui::{Align2, FontId, Rect, Response, Sense, Stroke, Ui, pos2, vec2};
use serde::{Deserialize, Serialize};

use super::{GRIP_CLEARANCE, ViewCtx, slider};

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Chart {
    pub bars_per_row: f32,
    /// Text size (times the theme's font size).
    pub text_scale: f32,
    /// Chord names in the theme's note color of their root.
    pub color_chords: bool,
    pub bar_numbers: bool,
    /// Scroll to keep the current bar in view (a manual scroll pauses it briefly).
    pub follow: bool,
    #[serde(skip)]
    rt: Runtime,
}

#[derive(Clone, Default)]
struct Runtime {
    scroll: f32,
    /// Time (egui seconds) until which following is paused after a manual scroll.
    manual_until: f64,
}

impl Default for Chart {
    fn default() -> Self {
        Chart { bars_per_row: 4.0, text_scale: 1.0, color_chords: true, bar_numbers: true, follow: true, rt: Runtime::default() }
    }
}

/// Seconds for the view to catch up with the current row (smooth scrolling).
const FOLLOW_SECS: f32 = 0.25;
/// Where the current row sits in the view (fraction from the top).
const FOLLOW_AT: f32 = 0.3;
/// Pause following this long after a manual scroll (seconds).
const MANUAL_PAUSE: f64 = 4.0;
/// Smallest chord name size when shrinking to fit (times the text size).
const MIN_TEXT: f32 = 0.55;
/// Current-bar highlight strength (times the accent color).
const CURRENT_ALPHA: f32 = 0.22;

struct Cell {
    bar: i64,
    start: u64,
    end: u64,
    /// Index of the bar's first beat in the grid.
    beat0: usize,
    row: usize,
    col: usize,
}

impl Chart {
    pub fn ui(&mut self, ui: &mut Ui, cx: &ViewCtx) -> Response {
        let (rect, resp) = ui.allocate_exact_size(ui.available_size(), Sense::click());
        let theme = cx.theme;
        let c = &theme.colors;
        let fs = theme.style.font_size * self.text_scale;
        let painter = ui.painter_at(rect);
        let (grid, now) = {
            let a = cx.analysis.lock();
            (a.deep.grid.clone(), a.now_frame())
        };
        let Some(grid) = grid else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "The chord chart needs a pre-processed song (start screen → Pre-process)",
                FontId::proportional(theme.style.font_size),
                c.text_dim.c32(),
            );
            return resp;
        };
        let area = Rect::from_min_max(pos2(rect.left() + 6.0, rect.top() + GRIP_CLEARANCE), pos2(rect.right() - 6.0, rect.bottom() - 4.0));
        let bpb = grid.beats_per_bar.max(1) as usize;
        let per_row = self.bars_per_row.round().max(1.0) as usize;

        // Lay out bars in rows; each section starts a new row.
        let bars: Vec<(i64, u64)> = grid.bars().collect();
        let first_beat = grid.first_downbeat % bpb;
        let mut cells = Vec::with_capacity(bars.len());
        let mut row_labels: Vec<Option<String>> = Vec::new();
        let (mut row, mut col) = (0usize, 0usize);
        for (k, &(bar, start)) in bars.iter().enumerate() {
            let end = bars.get(k + 1).map_or(start + (grid.beats.last().copied().unwrap_or(start) - start).max(1), |b| b.1);
            let section = grid.sections.iter().find(|s| s.start == start);
            if k == 0 {
                row_labels.push(section.map(|s| s.name.clone()));
            } else if col >= per_row || section.is_some() {
                row += 1;
                col = 0;
                row_labels.push(section.map(|s| s.name.clone()));
            }
            cells.push(Cell { bar, start, end, beat0: first_beat + k * bpb, row, col });
            col += 1;
        }
        let label_w = fs * 6.0;
        let cell_w = (area.width() - label_w) / per_row as f32;
        let row_h = fs * 2.8;
        let total_h = (row + 1) as f32 * row_h;

        // Scrolling: follow the current row smoothly; the wheel scrolls by hand for a while.
        let time = ui.input(|i| i.time);
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        if resp.hovered() {
            let wheel = ui.input(|i| i.smooth_scroll_delta.y);
            if wheel != 0.0 {
                self.rt.scroll -= wheel;
                self.rt.manual_until = time + MANUAL_PAUSE;
                ui.ctx().input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
            }
        }
        let current = cells.iter().find(|k| now >= k.start && now < k.end);
        if self.follow
            && time > self.rt.manual_until
            && let Some(cur) = current
        {
            let target = cur.row as f32 * row_h - area.height() * FOLLOW_AT;
            self.rt.scroll += (target - self.rt.scroll) * (1.0 - (-dt / FOLLOW_SECS).exp());
        }
        self.rt.scroll = self.rt.scroll.clamp(0.0, (total_h - area.height()).max(0.0));

        let cell_rect = |k: &Cell| {
            Rect::from_min_size(pos2(area.left() + label_w + k.col as f32 * cell_w, area.top() + k.row as f32 * row_h - self.rt.scroll), vec2(cell_w, row_h))
                .shrink2(vec2(0.0, 3.0))
        };
        let clip = painter.with_clip_rect(area);
        for (r, label) in row_labels.iter().enumerate() {
            if let Some(name) = label {
                let y = area.top() + r as f32 * row_h - self.rt.scroll + row_h * 0.5;
                clip.text(pos2(area.left(), y), Align2::LEFT_CENTER, name, FontId::proportional(fs * 0.9), c.accent.c32());
            }
        }
        let mut clicked_bar = None;
        for k in &cells {
            let r = cell_rect(k);
            if r.bottom() < area.top() || r.top() > area.bottom() {
                continue;
            }
            let is_current = current.is_some_and(|cur| cur.start == k.start);
            if is_current {
                clip.rect_filled(r, theme.style.corner_radius * 0.5, c.accent.c32().gamma_multiply(CURRENT_ALPHA));
                // Current beat: a mark along the bottom of the bar.
                let beat = grid.beats.partition_point(|&b| b <= now).saturating_sub(1).saturating_sub(k.beat0);
                let bw = r.width() / bpb as f32;
                let x = r.left() + bw * beat.min(bpb - 1) as f32;
                clip.rect_filled(Rect::from_min_size(pos2(x + 2.0, r.bottom() - 4.0), vec2(bw - 4.0, 3.0)), 1.0, c.accent.c32());
            }
            // Bar line on the left of each bar.
            clip.vline(r.left(), r.y_range(), Stroke::new(1.0, c.grid.c32()));
            if self.bar_numbers {
                clip.text(r.left_top() + vec2(3.0, 0.0), Align2::LEFT_TOP, format!("{}", k.bar), FontId::proportional(fs * 0.55), c.text_dim.c32());
            }
            // Chord names where they change (always at beat 1), shrunk to fit before the next.
            let chord_at = |b: usize| grid.chords.get(k.beat0 + b).copied().flatten();
            let changes: Vec<usize> = (0..bpb).filter(|&b| b == 0 || chord_at(b) != chord_at(b - 1)).collect();
            let beat_w = r.width() / bpb as f32;
            for (j, &b) in changes.iter().enumerate() {
                let chord = chord_at(b);
                let (text, col) = match chord {
                    Some(ch) => (ch.name(), if self.color_chords { theme.notes[ch.root].c32() } else { c.text.c32() }),
                    None if b == 0 => ("–".to_string(), c.text_dim.c32()),
                    None => continue,
                };
                let x = r.left() + 6.0 + beat_w * b as f32;
                let room = beat_w * (changes.get(j + 1).copied().unwrap_or(bpb) - b) as f32 - 8.0;
                let size = fs * if b == 0 { 1.15 } else { 1.0 };
                let width = clip.layout_no_wrap(text.clone(), FontId::proportional(size), col).size().x;
                let size = if width > room { (size * room / width).max(fs * MIN_TEXT) } else { size };
                clip.text(pos2(x, r.center().y + fs * 0.1), Align2::LEFT_CENTER, text, FontId::proportional(size), col);
            }
            if resp.clicked()
                && let Some(p) = resp.interact_pointer_pos()
                && r.contains(p)
            {
                clicked_bar = Some(k.start);
            }
        }
        // Closing bar line at the end of each row.
        if let Some(last) = cells.last() {
            let r = cell_rect(last);
            clip.vline(r.right(), r.y_range(), Stroke::new(1.0, c.grid.c32()));
        }
        if let Some(f) = clicked_bar {
            cx.analysis.lock().seek_request = Some(f);
        }
        resp
    }

    pub fn settings_ui(&mut self, ui: &mut Ui) {
        ui.strong("Chord chart");
        slider(ui, "Bars per row", &mut self.bars_per_row, 1.0..=8.0, "", 1.0);
        slider(ui, "Text size", &mut self.text_scale, 0.6..=2.5, "×", 0.1);
        ui.checkbox(&mut self.color_chords, "Chords in note colors").on_hover_text("Color each chord by its root note (theme note colors).");
        ui.checkbox(&mut self.bar_numbers, "Bar numbers");
        ui.checkbox(&mut self.follow, "Follow the song").on_hover_text("Keep the current bar in view. Scrolling by hand pauses it for a few seconds.");
        if ui.button("Reset to defaults").clicked() {
            *self = Chart::default();
        }
    }
}
