//! Study mode: the user checks and corrects a song's analysis (tempo, bars, key, sections,
//! parts), step by step while listening. Corrections are kept per song in
//! ~/.local/share/visualizer/projects/ and turned into a beat grid that the views and the click
//! track follow.

use std::path::PathBuf;
use std::sync::Arc;

use egui::{RichText, Ui};
use serde::{Deserialize, Serialize};

use crate::filemode::{FileTrack, RATE, clock};
use crate::music::PITCH_CLASSES;
use crate::theme::Theme;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TempoFix {
    #[default]
    AsDetected,
    /// Twice as many beats (a beat between each detected pair).
    Double,
    /// Every other detected beat.
    Half,
}

/// A section boundary: starts at `start` (file frame; shown at the nearest bar start).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Section {
    pub start: u64,
    pub name: String,
}

/// Which parts to write out as notes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Parts {
    pub vocals: bool,
    pub piano: bool,
    pub guitar: bool,
    pub bass: bool,
    pub other: bool,
}

impl Default for Parts {
    fn default() -> Self {
        Parts { vocals: true, piano: true, guitar: true, bass: true, other: false }
    }
}

/// Steps the user has confirmed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Checked {
    pub tempo: bool,
    pub bars: bool,
    pub key: bool,
    pub sections: bool,
    pub parts: bool,
}

/// The user's corrections for one song. Everything left at its default follows the analysis.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub tempo: TempoFix,
    /// Beats per bar (None = as detected).
    pub beats_per_bar: Option<u32>,
    /// Move bar 1 by this many beats.
    pub bar_shift: i32,
    /// (tonic pitch class, minor); None = as detected.
    pub key: Option<(usize, bool)>,
    /// None = as detected.
    pub sections: Option<Vec<Section>>,
    pub parts: Parts,
    pub checked: Checked,
}

/// Beats and bars after the user's corrections.
pub struct Grid {
    /// Beat times (file frames).
    pub beats: Vec<u64>,
    pub beats_per_bar: u32,
    /// Index of a beat that starts a bar (bar 1); earlier beats form a pickup.
    pub first_downbeat: usize,
    /// Detected beats per bar (before the user's setting).
    pub detected_bpb: u32,
    /// Sections, each starting on a bar.
    pub sections: Vec<Section>,
    /// (tonic, minor): the user's key or the detected one.
    pub key: Option<(usize, bool)>,
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    Some(v[v.len() / 2])
}

impl Grid {
    pub fn build(track: &FileTrack, p: &Project) -> Grid {
        // Tempo fix, keeping detected downbeats on beats where possible.
        let src = &track.beats;
        let mut beats: Vec<(u64, bool)> = match p.tempo {
            TempoFix::AsDetected => src.clone(),
            TempoFix::Double => {
                let mut out = Vec::with_capacity(src.len() * 2);
                for w in src.windows(2) {
                    out.push(w[0]);
                    out.push(((w[0].0 + w[1].0) / 2, false));
                }
                out.extend(src.last().copied());
                out
            }
            TempoFix::Half => {
                let phase = src.iter().position(|b| b.1).unwrap_or(0) % 2;
                src.iter().skip(phase).step_by(2).copied().collect()
            }
        };
        beats.dedup_by_key(|b| b.0);
        let downs: Vec<usize> = beats.iter().enumerate().filter(|b| b.1.1).map(|b| b.0).collect();
        let detected_bpb = median(downs.windows(2).map(|w| (w[1] - w[0]) as f64).collect()).map_or(4, |m| (m.round() as u32).clamp(2, 12));
        let bpb = p.beats_per_bar.unwrap_or(detected_bpb).max(1);
        let first = downs.first().copied().unwrap_or(0) as i64 + p.bar_shift as i64;
        let first_downbeat = first.rem_euclid(bpb as i64) as usize;
        let frames: Vec<u64> = beats.iter().map(|b| b.0).collect();
        let mut grid = Grid {
            beats: frames,
            beats_per_bar: bpb,
            first_downbeat,
            detected_bpb,
            sections: Vec::new(),
            key: p.key.or(track.seed.key_tonic.map(|t| (t, track.seed.key_minor))),
        };
        let raw = p.sections.clone().unwrap_or_else(|| track.sections.iter().map(|(s, n)| Section { start: *s, name: n.clone() }).collect());
        let mut sections: Vec<Section> = raw.into_iter().map(|s| Section { start: grid.snap_to_bar(s.start), name: s.name }).collect();
        sections.sort_by_key(|s| s.start);
        sections.dedup_by_key(|s| s.start);
        if let Some(first) = sections.first_mut() {
            first.start = 0;
        }
        grid.sections = sections;
        grid
    }

    pub fn bpm(&self) -> f32 {
        median(self.beats.windows(2).map(|w| (w[1] - w[0]) as f64).collect()).map_or(0.0, |ibi| (60.0 * RATE as f64 / ibi) as f32)
    }

    pub fn is_downbeat(&self, i: usize) -> bool {
        (i as i64 - self.first_downbeat as i64).rem_euclid(self.beats_per_bar as i64) == 0
    }

    /// Bar starts (file frames) with their bar numbers (bar 1 = first full bar).
    pub fn bars(&self) -> impl Iterator<Item = (i64, u64)> + '_ {
        let bpb = self.beats_per_bar as usize;
        (self.first_downbeat % bpb..self.beats.len()).step_by(bpb).map(move |i| (self.bar_number(i), self.beats[i]))
    }

    fn bar_number(&self, beat: usize) -> i64 {
        (beat as i64 - self.first_downbeat as i64).div_euclid(self.beats_per_bar as i64) + 1
    }

    /// (bar number, beat in bar from 1) at file frame `f`; None before the first beat.
    pub fn position(&self, f: u64) -> Option<(i64, u32)> {
        let i = self.beats.partition_point(|&b| b <= f).checked_sub(1)?;
        let beat = (i as i64 - self.first_downbeat as i64).rem_euclid(self.beats_per_bar as i64) as u32 + 1;
        Some((self.bar_number(i), beat))
    }

    /// The bar start nearest to `f`.
    pub fn snap_to_bar(&self, f: u64) -> u64 {
        self.bars().map(|(_, s)| s).min_by_key(|s| s.abs_diff(f)).unwrap_or(f)
    }

    /// Start of the bar containing `f`.
    pub fn bar_start(&self, f: u64) -> u64 {
        self.bars().map(|(_, s)| s).take_while(|&s| s <= f).last().unwrap_or(0)
    }

    pub fn section_at(&self, f: u64) -> Option<&Section> {
        self.sections.iter().take_while(|s| s.start <= f).last()
    }
}

pub fn key_name(k: (usize, bool)) -> String {
    format!("{} {}", PITCH_CLASSES[k.0 % 12], if k.1 { "minor" } else { "major" })
}

/// Projects are user data (corrections), kept apart from the cache.
fn project_file(track: &FileTrack) -> PathBuf {
    let size = std::fs::metadata(&track.path).map_or(0, |m| m.len());
    let id = format!("{}|{}", track.path.display(), size);
    let h = id.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    crate::ml::data_dir().join("projects").join(format!("{h:016x}.json"))
}

pub fn has_project(track: &FileTrack) -> bool {
    project_file(track).exists()
}

/// A song being studied: its corrections and the grid built from them.
pub struct StudyState {
    pub track: Arc<FileTrack>,
    pub project: Project,
    pub grid: Arc<Grid>,
    saved: Project,
    /// Click on the beats while checking.
    pub click: bool,
    pub click_gain: f32,
}

impl StudyState {
    pub fn open(track: Arc<FileTrack>) -> StudyState {
        let project: Project = std::fs::read(project_file(&track)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let grid = Arc::new(Grid::build(&track, &project));
        StudyState { track, saved: project.clone(), project, grid, click: true, click_gain: 0.5 }
    }

    /// Rebuild the grid and save after a change. Returns true if the grid changed.
    fn commit(&mut self) -> bool {
        if self.project == self.saved {
            return false;
        }
        self.grid = Arc::new(Grid::build(&self.track, &self.project));
        let file = project_file(&self.track);
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(json) = serde_json::to_vec_pretty(&self.project) {
            let _ = std::fs::write(&file, json);
        }
        self.saved = self.project.clone();
        true
    }
}

pub enum PanelAction {
    Seek(u64),
}

/// "Done" toggle for a step.
fn check(ui: &mut Ui, theme: &Theme, done: &mut bool) {
    let c = &theme.colors;
    let text = if *done { RichText::new("Looks right").color(c.accent.c32()).strong() } else { RichText::new("Looks right?") };
    if ui.add(egui::Button::selectable(*done, text)).on_hover_text("Mark this step as checked").clicked() {
        *done = !*done;
    }
}

fn step_header(ui: &mut Ui, theme: &Theme, n: u32, title: &str, done: bool) {
    let c = &theme.colors;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        let col = if done { c.accent.c32() } else { c.text_dim.c32() };
        ui.label(RichText::new(format!("{n}")).strong().color(col));
        ui.label(RichText::new(title).strong().color(c.text.c32()));
    });
}

/// The guided checks, shown beside the views in Study mode.
pub fn panel(ui: &mut Ui, theme: &Theme, st: &mut StudyState, now: u64) -> Option<PanelAction> {
    let c = theme.colors.clone();
    let fs = theme.style.font_size;
    let mut action = None;
    let grid = st.grid.clone();
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.label(RichText::new("Check the song").size(fs * 1.2).color(c.text.c32()));
        ui.label(
            RichText::new("Listen and fix anything that's off. Corrections are saved for this song.")
                .small()
                .color(c.text_dim.c32()),
        );
        // Where we are: bar and beat, with a dot per beat of the bar.
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let (bar, beat) = grid.position(now).unwrap_or((0, 0));
            let section = grid.section_at(now).map_or(String::new(), |s| format!("  ·  {}", s.name));
            ui.label(RichText::new(format!("Bar {bar}  beat {beat}{section}")).size(fs * 1.1).monospace().color(c.text.c32()));
        });
        ui.horizontal(|ui| {
            let beat = grid.position(now).map_or(0, |p| p.1);
            for b in 1..=grid.beats_per_bar {
                let (r, _) = ui.allocate_exact_size(egui::vec2(fs * 0.9, fs * 0.9), egui::Sense::hover());
                let col = match (b == beat, b == 1) {
                    (true, true) => c.accent.c32(),
                    (true, false) => c.text.c32(),
                    _ => c.grid.c32(),
                };
                ui.painter().circle_filled(r.center(), r.width() * 0.35, col);
            }
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut st.click, "Click on the beats");
            ui.add_enabled(st.click, egui::Slider::new(&mut st.click_gain, 0.0..=1.0).text("volume").show_value(false));
        });
        ui.separator();

        let p = &mut st.project;
        // 1. Tempo
        step_header(ui, theme, 1, &format!("Tempo: {:.0} BPM", grid.bpm()), p.checked.tempo);
        ui.label(RichText::new("Does the click follow the beat you'd tap your foot to?").small().color(c.text_dim.c32()));
        ui.horizontal(|ui| {
            ui.selectable_value(&mut p.tempo, TempoFix::AsDetected, "As detected");
            ui.selectable_value(&mut p.tempo, TempoFix::Double, "Double");
            ui.selectable_value(&mut p.tempo, TempoFix::Half, "Half");
        });
        check(ui, theme, &mut p.checked.tempo);

        // 2. Bars
        step_header(ui, theme, 2, &format!("Bars: {} beats per bar", grid.beats_per_bar), p.checked.bars);
        ui.label(RichText::new("The higher click marks beat 1. Does it land where bars start?").small().color(c.text_dim.c32()));
        ui.horizontal(|ui| {
            ui.label("Beats per bar");
            let mut bpb = p.beats_per_bar.unwrap_or(grid.detected_bpb);
            if ui.add(egui::DragValue::new(&mut bpb).range(1..=12)).changed() {
                p.beats_per_bar = Some(bpb);
            }
            if p.beats_per_bar.is_some() && ui.small_button(format!("detected ({})", grid.detected_bpb)).clicked() {
                p.beats_per_bar = None;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Beat 1");
            if ui.button("Earlier").clicked() {
                p.bar_shift -= 1;
            }
            if ui.button("Later").clicked() {
                p.bar_shift += 1;
            }
        });
        check(ui, theme, &mut p.checked.bars);

        // 3. Key
        let key_text = grid.key.map_or("unknown".to_string(), key_name);
        step_header(ui, theme, 3, &format!("Key: {key_text}"), p.checked.key);
        ui.horizontal(|ui| {
            ui.menu_button("Change", |ui| {
                if ui.selectable_label(p.key.is_none(), "As detected").clicked() {
                    p.key = None;
                }
                for minor in [false, true] {
                    ui.menu_button(if minor { "Minor" } else { "Major" }, |ui| {
                        for t in 0..12 {
                            if ui.selectable_label(p.key == Some((t, minor)), key_name((t, minor))).clicked() {
                                p.key = Some((t, minor));
                            }
                        }
                    });
                }
            });
            if let Some((t, minor)) = grid.key {
                // Relative major/minor: same notes, different home note.
                let rel = if minor { ((t + 3) % 12, false) } else { ((t + 9) % 12, true) };
                if ui.button(format!("Relative: {}", key_name(rel))).clicked() {
                    p.key = Some(rel);
                }
            }
        });
        check(ui, theme, &mut p.checked.key);

        // 4. Sections
        step_header(ui, theme, 4, &format!("Sections: {}", grid.sections.len()), p.checked.sections);
        ui.label(RichText::new("Repeated parts share a letter. Rename them (Verse, Chorus, …).").small().color(c.text_dim.c32()));
        let mut sections = p.sections.clone().unwrap_or_else(|| grid.sections.clone());
        let mut changed = false;
        let mut remove = None;
        let current = grid.section_at(now).map(|s| s.start);
        for (i, s) in sections.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                let here = current == Some(s.start);
                let t = RichText::new(clock(s.start as f64 / RATE as f64)).monospace();
                if ui.add(egui::Button::selectable(here, t)).on_hover_text("Go there").clicked() {
                    action = Some(PanelAction::Seek(s.start));
                }
                changed |= ui.add(egui::TextEdit::singleline(&mut s.name).desired_width(fs * 7.0)).changed();
                if i > 0 && ui.small_button("Join").on_hover_text("Join with the section before").clicked() {
                    remove = Some(i);
                }
            });
        }
        if let Some(i) = remove {
            sections.remove(i);
            changed = true;
        }
        if ui.button("Split here").on_hover_text("Start a new section at the current bar").clicked() {
            let start = grid.bar_start(now);
            if !sections.iter().any(|s| s.start == start) {
                sections.push(Section { start, name: "New".into() });
                sections.sort_by_key(|s| s.start);
                changed = true;
            }
        }
        if changed {
            p.sections = Some(sections);
        }
        check(ui, theme, &mut p.checked.sections);

        // 5. Parts
        step_header(ui, theme, 5, "Parts to write out", p.checked.parts);
        let have = |stem: usize| stem < st.track.stem_count;
        use crate::ml::{STEM_BASS, STEM_GUITAR, STEM_OTHER, STEM_PIANO, STEM_VOCALS};
        for (stem, name, on) in [
            (STEM_VOCALS, "Vocals", &mut p.parts.vocals),
            (STEM_PIANO, "Piano", &mut p.parts.piano),
            (STEM_GUITAR, "Guitar", &mut p.parts.guitar),
            (STEM_BASS, "Bass", &mut p.parts.bass),
            (STEM_OTHER, "Other instruments", &mut p.parts.other),
        ] {
            if have(stem) {
                ui.checkbox(on, name);
            }
        }
        check(ui, theme, &mut p.checked.parts);

        ui.separator();
        if ui.button("Reset to detected").on_hover_text("Forget this song's corrections").clicked() {
            *p = Project::default();
        }
    });
    st.commit();
    action
}

/// Click track for the player: beat frames and which are bar starts.
pub struct ClickGrid {
    pub beats: Vec<u64>,
    pub downbeat: Vec<bool>,
}

impl ClickGrid {
    pub fn from(grid: &Grid) -> ClickGrid {
        ClickGrid { beats: grid.beats.clone(), downbeat: (0..grid.beats.len()).map(|i| grid.is_downbeat(i)).collect() }
    }
}
