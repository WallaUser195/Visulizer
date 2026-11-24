//! Module layout: a binary split tree of modules, plus modules popped out into their own windows.
//!
//! Interaction:
//! - Each module has a grip (⠿) in its top-left corner. Drag it to move the module: drop on a
//!   module's edge to split beside it, on its center to swap, on a window edge to span that side,
//!   or on the "Pop out" target. Click the grip for the module menu.
//! - Drag the gaps between modules to resize; double-click a gap to reset it to 50/50.
//! - "Add view" enters placing mode: the same drop targets, click to place, Esc to cancel.

use egui::{Align2, Color32, CursorIcon, FontId, Id, LayerId, Order, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, UiBuilder, pos2, vec2};
use serde::{Deserialize, Serialize};

use crate::views::{View, ViewCtx};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    /// `a` left, `b` right.
    Row,
    /// `a` top, `b` bottom.
    Column,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Module {
    pub id: u64,
    pub view: View,
}

#[derive(Clone, Serialize, Deserialize)]
pub enum Node {
    Leaf(Module),
    Split { axis: Axis, frac: f32, a: Box<Node>, b: Box<Node> },
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Floating {
    pub module: Module,
    pub size: [f32; 2],
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Layout {
    pub root: Option<Node>,
    #[serde(default)]
    pub floating: Vec<Floating>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
    Top,
    Bottom,
}

impl Side {
    fn axis(self) -> Axis {
        match self {
            Side::Left | Side::Right => Axis::Row,
            Side::Top | Side::Bottom => Axis::Column,
        }
    }
    fn new_goes_first(self) -> bool {
        matches!(self, Side::Left | Side::Top)
    }
    /// The part of `r` a new module on this side would take.
    fn portion(self, r: Rect, frac: f32) -> Rect {
        match self {
            Side::Left => Rect::from_min_size(r.min, vec2(r.width() * frac, r.height())),
            Side::Right => Rect::from_min_max(pos2(r.right() - r.width() * frac, r.top()), r.max),
            Side::Top => Rect::from_min_size(r.min, vec2(r.width(), r.height() * frac)),
            Side::Bottom => Rect::from_min_max(pos2(r.left(), r.bottom() - r.height() * frac), r.max),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Beside(u64, Side),
    Edge(Side),
    Swap(u64),
    PopOut,
    /// Layout is empty: become the root.
    Root,
}

/// Share of the window a module dropped on a window edge gets.
const EDGE_SHARE: f32 = 0.3;

fn split_with(existing: Node, new: Module, side: Side, new_share: f32) -> Node {
    let new = Box::new(Node::Leaf(new));
    let old = Box::new(existing);
    if side.new_goes_first() {
        Node::Split { axis: side.axis(), frac: new_share, a: new, b: old }
    } else {
        Node::Split { axis: side.axis(), frac: 1.0 - new_share, a: old, b: new }
    }
}

fn remove(node: Node, id: u64) -> (Option<Node>, Option<Module>) {
    match node {
        Node::Leaf(m) if m.id == id => (None, Some(m)),
        Node::Leaf(m) => (Some(Node::Leaf(m)), None),
        Node::Split { axis, frac, a, b } => {
            let (na, found) = remove(*a, id);
            if found.is_some() {
                let rest = match na {
                    Some(na) => Node::Split { axis, frac, a: Box::new(na), b },
                    None => *b,
                };
                return (Some(rest), found);
            }
            let na = na.expect("subtree survives when nothing was removed");
            let (nb, found) = remove(*b, id);
            let rest = match nb {
                Some(nb) => Node::Split { axis, frac, a: Box::new(na), b: Box::new(nb) },
                None => na,
            };
            (Some(rest), found)
        }
    }
}

/// Insert `m` beside the leaf `target`. Gives `m` back if the target wasn't found.
fn insert_beside(node: Node, target: u64, side: Side, m: Module) -> (Node, Option<Module>) {
    match node {
        Node::Leaf(t) if t.id == target => (split_with(Node::Leaf(t), m, side, 0.5), None),
        leaf @ Node::Leaf(_) => (leaf, Some(m)),
        Node::Split { axis, frac, a, b } => {
            let (na, rest) = insert_beside(*a, target, side, m);
            match rest {
                None => (Node::Split { axis, frac, a: Box::new(na), b }, None),
                Some(m) => {
                    let (nb, rest) = insert_beside(*b, target, side, m);
                    (Node::Split { axis, frac, a: Box::new(na), b: Box::new(nb) }, rest)
                }
            }
        }
    }
}

fn leaves_mut<'a>(node: &'a mut Node, out: &mut Vec<&'a mut Module>) {
    match node {
        Node::Leaf(m) => out.push(m),
        Node::Split { a, b, .. } => {
            leaves_mut(a, out);
            leaves_mut(b, out);
        }
    }
}

fn leaves<'a>(node: &'a Node, out: &mut Vec<&'a Module>) {
    match node {
        Node::Leaf(m) => out.push(m),
        Node::Split { a, b, .. } => {
            leaves(a, out);
            leaves(b, out);
        }
    }
}

impl Layout {
    pub fn single(view: View) -> Self {
        Layout { root: Some(Node::Leaf(Module { id: 1, view })), floating: vec![] }
    }

    pub fn modules(&self) -> Vec<&Module> {
        let mut v = Vec::new();
        if let Some(r) = &self.root {
            leaves(r, &mut v);
        }
        v.extend(self.floating.iter().map(|f| &f.module));
        v
    }

    pub fn next_id(&self) -> u64 {
        self.modules().iter().map(|m| m.id).max().unwrap_or(0) + 1
    }

    pub fn take(&mut self, id: u64) -> Option<Module> {
        if let Some(i) = self.floating.iter().position(|f| f.module.id == id) {
            return Some(self.floating.remove(i).module);
        }
        let (rest, found) = remove(self.root.take()?, id);
        self.root = rest;
        found
    }

    pub fn place(&mut self, m: Module, target: Target) {
        match target {
            Target::PopOut => self.floating.push(Floating { module: m, size: [520.0, 320.0] }),
            Target::Root | Target::Swap(_) => self.place(m, Target::Edge(Side::Right)),
            Target::Edge(side) => {
                self.root = Some(match self.root.take() {
                    None => Node::Leaf(m),
                    Some(r) => split_with(r, m, side, EDGE_SHARE),
                });
            }
            Target::Beside(t, side) => match self.root.take() {
                None => self.root = Some(Node::Leaf(m)),
                Some(r) => {
                    let (r, rest) = insert_beside(r, t, side, m);
                    self.root = Some(r);
                    if let Some(m) = rest {
                        self.place(m, Target::Edge(Side::Right));
                    }
                }
            },
        }
    }

    pub fn swap(&mut self, a: u64, b: u64) {
        let Some(root) = &mut self.root else { return };
        let mut v = Vec::new();
        leaves_mut(root, &mut v);
        let (Some(i), Some(j)) = (v.iter().position(|m| m.id == a), v.iter().position(|m| m.id == b)) else {
            return;
        };
        if i == j {
            return;
        }
        let (lo, hi) = (i.min(j), i.max(j));
        let (x, y) = v.split_at_mut(hi);
        std::mem::swap(&mut *x[lo], &mut *y[0]);
    }
}

// ---------------------------------------------------------------------------------------------
// UI
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub enum Interaction {
    #[default]
    None,
    Dragging(u64),
    /// Choosing where to put a module. `restore`: it came from somewhere (a popped-out
    /// window), so cancelling docks it at the right edge instead of discarding it.
    Placing { view: View, restore: bool },
}

enum Action {
    StartDrag(u64),
    Remove(u64),
    Duplicate(u64),
    PopOut(u64),
    DockBack(u64),
    /// Dock a popped-out module back, letting the user pick where.
    DockBackPlace(u64),
}

#[derive(Default)]
pub struct LayoutUi {
    pub interaction: Interaction,
    /// Module just popped out: ask the window manager to focus its new window.
    focus_popped: Option<u64>,
}

impl LayoutUi {
    pub fn is_busy(&self) -> bool {
        !matches!(self.interaction, Interaction::None)
    }

    pub fn show(&mut self, layout: &mut Layout, ui: &mut Ui, cx: &ViewCtx) {
        let area = ui.available_rect_before_wrap();
        ui.allocate_rect(area, Sense::hover());
        let gap = cx.theme.style.gap.max(0.0);
        let mut rects: Vec<(u64, Rect)> = Vec::new();
        let mut actions: Vec<Action> = Vec::new();

        match &mut layout.root {
            Some(node) => draw_node(node, area.shrink(gap), Id::NULL.with("layout-root"), ui, cx, &mut rects, &mut actions),
            None => {
                ui.painter().text(
                    area.center(),
                    Align2::CENTER_CENTER,
                    "Empty layout. Use \"Add view\" to place a module.",
                    FontId::proportional(cx.theme.style.font_size),
                    cx.theme.colors.text_dim.c32(),
                );
            }
        }

        // Popped-out modules, each in its own OS window.
        for f in &mut layout.floating {
            let id = f.module.id;
            let builder = egui::ViewportBuilder::default()
                .with_title(format!("{} — Visualizer", f.module.view.title()))
                .with_app_id("visualizer")
                .with_inner_size(f.size);
            let mut close = false;
            let vid = egui::ViewportId::from_hash_of(("float", id));
            if self.focus_popped == Some(id) {
                self.focus_popped = None;
                ui.ctx().send_viewport_cmd_to(vid, egui::ViewportCommand::Focus);
            }
            ui.ctx().show_viewport_immediate(vid, builder, |ui, _| {
                let fill = cx.theme.colors.panel.c32();
                egui::CentralPanel::default().frame(egui::Frame::NONE.fill(fill)).show(ui, |ui| {
                    let r = ui.available_rect_before_wrap();
                    ui.allocate_rect(r, Sense::hover());
                    draw_module(&mut f.module, r.shrink(gap * 0.5), ui, cx, &mut actions, true);
                });
                if let Some(inner) = ui.input(|i| i.viewport().inner_rect) {
                    f.size = [inner.width(), inner.height()];
                }
                if ui.input(|i| i.viewport().close_requested()) {
                    close = true;
                }
            });
            if close {
                actions.push(Action::DockBack(id));
            }
        }

        for a in actions {
            match a {
                Action::StartDrag(id) => self.interaction = Interaction::Dragging(id),
                Action::Remove(id) => {
                    layout.take(id);
                }
                Action::Duplicate(id) => {
                    if let Some(m) = layout.modules().into_iter().find(|m| m.id == id) {
                        let copy = Module { id: layout.next_id(), view: m.view.clone() };
                        layout.place(copy, Target::Beside(id, Side::Right));
                    }
                }
                Action::PopOut(id) => {
                    if let Some(m) = layout.take(id) {
                        layout.place(m, Target::PopOut);
                        self.focus_popped = Some(id);
                    }
                }
                Action::DockBack(id) => {
                    if let Some(m) = layout.take(id) {
                        layout.place(m, Target::Edge(Side::Right));
                    }
                }
                Action::DockBackPlace(id) => {
                    if let Some(m) = layout.take(id) {
                        self.interaction = Interaction::Placing { view: m.view, restore: true };
                        ui.ctx().send_viewport_cmd_to(egui::ViewportId::ROOT, egui::ViewportCommand::Focus);
                    }
                }
            }
        }

        self.overlay(layout, ui, cx, area, &rects);
    }

    /// Drop-target overlay for dragging and placing.
    fn overlay(&mut self, layout: &mut Layout, ui: &mut Ui, cx: &ViewCtx, area: Rect, rects: &[(u64, Rect)]) {
        let (dragged, title) = match &self.interaction {
            Interaction::None => return,
            Interaction::Dragging(id) => {
                let title = layout.modules().iter().find(|m| m.id == *id).map_or("Module", |m| m.view.title());
                (Some(*id), title)
            }
            Interaction::Placing { view, .. } => (None, view.title()),
        };
        let (cancel, done) = ui.input(|i| {
            let cancel = i.key_pressed(egui::Key::Escape) || i.pointer.secondary_clicked();
            let done = if dragged.is_some() { i.pointer.primary_released() } else { i.pointer.primary_clicked() };
            (cancel, done)
        });
        if cancel {
            if let Interaction::Placing { view, restore: true } = std::mem::take(&mut self.interaction) {
                let id = layout.next_id();
                layout.place(Module { id, view }, Target::Edge(Side::Right));
            }
            self.interaction = Interaction::None;
            return;
        }

        let theme = cx.theme;
        let c = &theme.colors;
        let font = FontId::proportional(theme.style.font_size);
        let painter = ui.ctx().layer_painter(LayerId::new(Order::Foreground, Id::NULL.with("layout-overlay")));
        let pointer = ui.ctx().pointer_latest_pos();

        let pop_rect = Rect::from_center_size(pos2(area.center().x, area.top() + 26.0), vec2(150.0, 32.0));
        let edge_band = 28.0;
        let target = pointer.and_then(|p| {
            if pop_rect.contains(p) {
                return Some(Target::PopOut);
            }
            if layout.root.is_none() {
                return area.contains(p).then_some(Target::Root);
            }
            if area.contains(p) {
                let d = [
                    (p.x - area.left(), Side::Left),
                    (area.right() - p.x, Side::Right),
                    (p.y - area.top(), Side::Top),
                    (area.bottom() - p.y, Side::Bottom),
                ];
                if let Some((dist, side)) = d.into_iter().min_by(|a, b| a.0.total_cmp(&b.0))
                    && dist < edge_band
                {
                    return Some(Target::Edge(side));
                }
            }
            let (id, r) = rects.iter().find(|(id, r)| r.contains(p) && Some(*id) != dragged)?;
            let fx = (p.x - r.left()) / r.width();
            let fy = (p.y - r.top()) / r.height();
            let (dist, side) = [(fx, Side::Left), (1.0 - fx, Side::Right), (fy, Side::Top), (1.0 - fy, Side::Bottom)]
                .into_iter()
                .min_by(|a, b| a.0.total_cmp(&b.0))?;
            if dragged.is_some() && dist > 0.28 { Some(Target::Swap(*id)) } else { Some(Target::Beside(*id, side)) }
        });

        // Preview of where the module will land.
        let preview = target.and_then(|t| match t {
            Target::Beside(id, side) => rects.iter().find(|(i, _)| *i == id).map(|(_, r)| side.portion(*r, 0.5)),
            Target::Edge(side) => Some(side.portion(area.shrink(theme.style.gap), EDGE_SHARE)),
            Target::Swap(id) => rects.iter().find(|(i, _)| *i == id).map(|(_, r)| *r),
            Target::Root => Some(area.shrink(theme.style.gap)),
            Target::PopOut => None,
        });
        let radius = theme.style.corner_radius;
        if let Some(r) = preview {
            painter.rect(r, radius, c.accent.with_alpha_mul(0.18), Stroke::new(2.0, c.accent.c32()), StrokeKind::Inside);
        }

        let pop_hot = target == Some(Target::PopOut);
        painter.rect(
            pop_rect,
            pop_rect.height() * 0.5,
            if pop_hot { c.accent.with_alpha_mul(0.5) } else { c.panel_alt.c32() },
            Stroke::new(1.0, c.accent.c32()),
            StrokeKind::Inside,
        );
        painter.text(pop_rect.center(), Align2::CENTER_CENTER, "Pop out", font.clone(), c.text.c32());

        if let Some(p) = pointer {
            let hint = if dragged.is_some() {
                title.to_string()
            } else {
                format!("Place {title} · click to drop · Esc to cancel")
            };
            let galley = painter.layout_no_wrap(hint, font, c.text.c32());
            let r = Rect::from_min_size(p + vec2(14.0, 14.0), galley.size()).expand(5.0);
            painter.rect_filled(r, radius, c.panel_alt.c32());
            painter.galley(r.min + vec2(5.0, 5.0), galley, c.text.c32());
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        }

        if done {
            if target.is_none() && matches!(self.interaction, Interaction::Placing { restore: true, .. }) {
                return; // clicked outside any target: keep waiting for a real spot
            }
            let interaction = std::mem::take(&mut self.interaction);
            let Some(t) = target else { return };
            match interaction {
                Interaction::Dragging(id) => {
                    if let Target::Swap(other) = t {
                        layout.swap(id, other);
                    } else if let Some(m) = layout.take(id) {
                        layout.place(m, t);
                        if t == Target::PopOut {
                            self.focus_popped = Some(id);
                        }
                    }
                }
                Interaction::Placing { view, .. } => {
                    let id = layout.next_id();
                    layout.place(Module { id, view }, t);
                }
                Interaction::None => {}
            }
        }
    }
}

fn draw_node(
    node: &mut Node,
    rect: Rect,
    id: Id,
    ui: &mut Ui,
    cx: &ViewCtx,
    rects: &mut Vec<(u64, Rect)>,
    actions: &mut Vec<Action>,
) {
    match node {
        Node::Leaf(m) => {
            rects.push((m.id, rect));
            draw_module(m, rect, ui, cx, actions, false);
        }
        Node::Split { axis, frac, a, b } => {
            let gap = cx.theme.style.gap.max(0.0);
            let along = match axis {
                Axis::Row => rect.width(),
                Axis::Column => rect.height(),
            };
            let avail = (along - gap).max(0.0);
            let size_a = avail * *frac;
            let (ra, strip, rb) = match axis {
                Axis::Row => (
                    Rect::from_min_size(rect.min, vec2(size_a, rect.height())),
                    Rect::from_min_size(pos2(rect.left() + size_a, rect.top()), vec2(gap, rect.height())),
                    Rect::from_min_max(pos2(rect.left() + size_a + gap, rect.top()), rect.max),
                ),
                Axis::Column => (
                    Rect::from_min_size(rect.min, vec2(rect.width(), size_a)),
                    Rect::from_min_size(pos2(rect.left(), rect.top() + size_a), vec2(rect.width(), gap)),
                    Rect::from_min_max(pos2(rect.left(), rect.top() + size_a + gap), rect.max),
                ),
            };
            draw_node(a, ra, id.with(0), ui, cx, rects, actions);
            draw_node(b, rb, id.with(1), ui, cx, rects, actions);

            // Splitter: a grab area at least 8 pt wide, centered on the gap.
            let grab = match axis {
                Axis::Row => Rect::from_center_size(strip.center(), vec2(strip.width().max(8.0), strip.height())),
                Axis::Column => Rect::from_center_size(strip.center(), vec2(strip.width(), strip.height().max(8.0))),
            };
            let resp = ui.interact(grab, id.with("splitter"), Sense::click_and_drag());
            if resp.hovered() || resp.dragged() {
                ui.ctx().set_cursor_icon(match axis {
                    Axis::Row => CursorIcon::ResizeHorizontal,
                    Axis::Column => CursorIcon::ResizeVertical,
                });
                let c = cx.theme.colors.accent.with_alpha_mul(if resp.dragged() { 0.9 } else { 0.5 });
                let s = Stroke::new(2.0, c);
                match axis {
                    Axis::Row => {
                        ui.painter().vline(strip.center().x, strip.y_range(), s);
                    }
                    Axis::Column => {
                        ui.painter().hline(strip.x_range(), strip.center().y, s);
                    }
                }
            }
            if resp.dragged() && avail > 0.0 {
                let d = resp.drag_delta();
                *frac = (*frac + match axis { Axis::Row => d.x, Axis::Column => d.y } / avail).clamp(0.05, 0.95);
            }
            if resp.double_clicked() {
                *frac = 0.5;
            }
        }
    }
}

fn draw_module(m: &mut Module, rect: Rect, ui: &mut Ui, cx: &ViewCtx, actions: &mut Vec<Action>, floating: bool) {
    let theme = cx.theme;
    let c = &theme.colors;
    let radius = theme.style.corner_radius;
    ui.painter()
        .rect(rect, radius, c.background.c32(), Stroke::new(1.0, c.grid.c32()), StrokeKind::Inside);

    let inner = rect.shrink(theme.style.padding.max(0.0));
    let mut child = ui.new_child(UiBuilder::new().max_rect(inner).id_salt(("module", m.id)));
    child.set_clip_rect(inner.intersect(ui.clip_rect()));
    m.view.ui(&mut child, cx, m.id);

    // Grip: drag to move, click for the module menu. Faint until the module is hovered.
    let grip = Rect::from_min_size(rect.min + vec2(4.0, 4.0), vec2(18.0, 18.0));
    let resp = ui.interact(grip, Id::NULL.with(("grip", m.id)), Sense::click_and_drag());
    let module_hovered = ui.rect_contains_pointer(rect);
    let dot_col: Color32 = if resp.hovered() || resp.dragged() {
        c.accent.c32()
    } else if module_hovered {
        c.text.with_alpha_mul(0.7)
    } else {
        c.text_dim.with_alpha_mul(0.35)
    };
    if resp.hovered() || module_hovered {
        ui.painter().rect_filled(grip, radius.min(4.0), c.panel_alt.with_alpha_mul(0.8));
    }
    for row in 0..3 {
        for col in 0..2 {
            let p: Pos2 = grip.min + vec2(6.0 + col as f32 * 6.0, 4.0 + row as f32 * 5.0);
            ui.painter().circle_filled(p, 1.3, dot_col);
        }
    }
    if module_hovered {
        ui.painter().text(
            grip.right_center() + vec2(6.0, 0.0),
            Align2::LEFT_CENTER,
            m.view.title(),
            FontId::proportional(theme.style.font_size * 0.8),
            c.text_dim.c32(),
        );
    }
    if resp.drag_started() {
        // From a popped-out window the drag can't cross into the main window (Wayland keeps
        // the pointer in the source window), so it switches the main window to placing mode.
        actions.push(if floating { Action::DockBackPlace(m.id) } else { Action::StartDrag(m.id) });
    }
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(160.0);
        ui.menu_button("Settings", |ui| m.view.settings_ui(ui));
        if ui.button("Duplicate").clicked() {
            actions.push(Action::Duplicate(m.id));
            ui.close();
        }
        if floating {
            if ui.button("Dock back…").on_hover_text("Then click where it should go in the main window").clicked() {
                actions.push(Action::DockBackPlace(m.id));
                ui.close();
            }
        } else if ui.button("Pop out").clicked() {
            actions.push(Action::PopOut(m.id));
            ui.close();
        }
        ui.separator();
        if ui.button("Remove").clicked() {
            actions.push(Action::Remove(m.id));
            ui.close();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::views::KINDS;

    fn ids(l: &Layout) -> Vec<u64> {
        l.modules().iter().map(|m| m.id).collect()
    }

    #[test]
    fn place_take_swap() {
        let mut l = Layout::single((KINDS[0].1)());
        l.place(Module { id: 2, view: (KINDS[1].1)() }, Target::Beside(1, Side::Right));
        l.place(Module { id: 3, view: (KINDS[1].1)() }, Target::Edge(Side::Top));
        assert_eq!(ids(&l), vec![3, 1, 2]);
        l.swap(1, 2);
        assert_eq!(ids(&l), vec![3, 2, 1]);
        let m = l.take(2).unwrap();
        assert_eq!(ids(&l), vec![3, 1]);
        l.place(m, Target::PopOut);
        assert_eq!(ids(&l), vec![3, 1, 2]);
        assert_eq!(l.floating.len(), 1);
        l.take(3);
        l.take(1);
        assert!(l.root.is_none());
        assert_eq!(l.next_id(), 3);
    }
}
