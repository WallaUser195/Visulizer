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
    /// Chord from each beat to the next (index as `beats`; the last beat has none), and how
    /// well it matched (0..~1.2).
    pub chords: Vec<Option<crate::chords::Chord>>,
    pub chord_scores: Vec<f32>,
    /// How well this song suits charts and notation.
    pub report: Report,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Good,
    Fair,
    Poor,
}

/// "Will it work": plain findings per aspect, and an overall verdict.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub verdict: String,
    pub level: Option<Level>,
    pub lines: Vec<(Level, String)>,
}

/// Thresholds for the report.
const STEADY_BEAT: f32 = 0.03;
const LOOSE_BEAT: f32 = 0.07;
const CHORDS_GOOD: f32 = 0.7;
const CHORDS_FAIR: f32 = 0.4;
/// A stem counts as playing above this amplitude (in a STEM_BLOCK).
const STEM_ACTIVE: f32 = 0.02;
/// Vocal pitch confidence for "sung".
const VOICED: f32 = 0.4;

fn build_report(track: &FileTrack, grid: &Grid) -> Report {
    let mut lines = Vec::new();
    // Beat steadiness: robust spread of beat-to-beat times.
    let ibis: Vec<f64> = grid.beats.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    if let Some(med) = median(ibis.clone()) {
        let mad = median(ibis.iter().map(|x| (x - med).abs()).collect()).unwrap_or(0.0);
        let spread = (1.4826 * mad / med) as f32;
        lines.push(if spread < STEADY_BEAT {
            (Level::Good, "Beat: steady, bars will line up".to_string())
        } else if spread < LOOSE_BEAT {
            (Level::Fair, "Beat: a little loose (live playing); bars mostly line up".to_string())
        } else {
            (Level::Poor, "Beat: free or drifting; bars may slip (chords and sections still work)".to_string())
        });
    } else {
        lines.push((Level::Poor, "Beat: none found".to_string()));
    }
    // Chords: share of beats with a clear chord.
    let n = grid.chords.len().saturating_sub(1).max(1);
    let clear = grid.chords.iter().zip(&grid.chord_scores).filter(|(c, s)| c.is_some() && **s >= CLEAR_CHORD).count() as f32 / n as f32;
    lines.push(if clear >= CHORDS_GOOD {
        (Level::Good, format!("Chords: clear on {:.0}% of beats", clear * 100.0))
    } else if clear >= CHORDS_FAIR {
        (Level::Fair, format!("Chords: clear on {:.0}% of beats; some gaps", clear * 100.0))
    } else {
        (Level::Poor, format!("Chords: only {:.0}% clear; the chart will be sparse", clear * 100.0))
    });
    // Parts: how much each plays, and for vocals whether it's sung (clear pitch) or spoken.
    use crate::ml::{STEM_BASS, STEM_GUITAR, STEM_OTHER, STEM_PIANO, STEM_VOCALS};
    let blocks = (track.len() / crate::ml::STEM_BLOCK) as usize;
    let active = |stem: usize| -> f32 {
        if stem >= track.stem_count || blocks == 0 {
            return 0.0;
        }
        (0..blocks).filter(|&b| {
            let [lo, hi] = track.stem_block(stem, b as u64);
            (hi - lo) * 0.5 > STEM_ACTIVE
        }).count() as f32
            / blocks as f32
    };
    let notes_of = |stem: usize| track.notes.iter().filter(|n| n.stem == stem).count();
    let vocal_active = active(STEM_VOCALS);
    if vocal_active < 0.05 {
        lines.push((Level::Fair, "Vocals: hardly any (instrumental)".to_string()));
    } else {
        let voiced = track.vocals.iter().filter(|v| v.2 >= VOICED && v.1 > 0.0).count() as f32 / track.vocals.len().max(1) as f32;
        let sung = voiced / vocal_active;
        lines.push(if sung > 0.5 {
            (Level::Good, format!("Vocal melody: clear pitch ({:.0}% of the song)", voiced * 100.0))
        } else if sung > 0.3 {
            (Level::Fair, "Vocal melody: partly clear (effects, harmonies or speech in places)".to_string())
        } else {
            (Level::Poor, "Vocals: mostly spoken or unclear pitch (rap?); melody notation won't work".to_string())
        });
    }
    for (stem, name) in [(STEM_PIANO, "Piano"), (STEM_GUITAR, "Guitar"), (STEM_BASS, "Bass"), (STEM_OTHER, "Other instruments")] {
        if stem >= track.stem_count {
            continue;
        }
        let a = active(stem);
        let notes = notes_of(stem);
        if a < 0.05 {
            continue;
        }
        lines.push(if a > 0.3 && notes > 100 {
            (Level::Good, format!("{name}: plays through most of it ({notes} notes)"))
        } else {
            (Level::Fair, format!("{name}: in parts ({notes} notes)"))
        });
    }
    let worst = lines.iter().map(|l| l.0).max();
    let verdict = match worst {
        Some(Level::Good) | None => "Good fit for chord charts and sheet music".to_string(),
        Some(Level::Fair) => "Should work; check the steps below".to_string(),
        Some(Level::Poor) => "Some things won't work well (see below)".to_string(),
    };
    Report { verdict, level: worst, lines }
}

/// Whole-song chord settings for Study (charts and the report).
const STUDY_CHORDS: crate::chords::Settings = crate::chords::Settings { rich: true, stickiness: 0.3 };
/// A beat's chord counts as clear at this match or better.
const CLEAR_CHORD: f32 = 0.75;

/// Chord per beat for the whole song from the instrument and bass notes (vocals carry the
/// melody, not the harmony).
fn song_chords(track: &FileTrack, beats: &[u64]) -> (Vec<Option<crate::chords::Chord>>, Vec<f32>) {
    use crate::ml::{STEM_BASS, STEM_VOCALS};
    let n = beats.len().saturating_sub(1);
    let mut frames = vec![crate::chords::ChromaFrame::default(); n];
    for note in track.notes.iter().filter(|x| x.stem != STEM_VOCALS) {
        let pc = note.midi.rem_euclid(12) as usize;
        let first = beats.partition_point(|&b| b <= note.start).saturating_sub(1);
        for k in first..n {
            if beats[k] >= note.end {
                break;
            }
            let overlap = note.end.min(beats[k + 1]).saturating_sub(note.start.max(beats[k])) as f32 / RATE as f32;
            if note.stem == STEM_BASS {
                frames[k].bass[pc] += overlap * note.amp;
            } else {
                frames[k].treble[pc] += overlap * note.amp;
            }
        }
    }
    let mut chords = crate::chords::detect(&frames, &STUDY_CHORDS);
    let scores: Vec<f32> = frames.iter().zip(&chords).map(|(f, c)| c.map_or(0.0, |c| crate::chords::score(f, &c))).collect();
    // Unclear beats show no chord rather than a guess.
    for (c, s) in chords.iter_mut().zip(&scores) {
        if *s < CLEAR_CHORD * 0.85 {
            *c = None;
        }
    }
    chords.push(None);
    (chords, scores)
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
        let (chords, chord_scores) = song_chords(track, &frames);
        let mut grid = Grid {
            chords,
            chord_scores,
            report: Report::default(),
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
        grid.report = build_report(track, &grid);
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

/// A song being studied: its corrections and the grid built from them.
pub struct StudyState {
    pub track: Arc<FileTrack>,
    pub project: Project,
    pub grid: Arc<Grid>,
    saved: Project,
    /// Click on the beats while checking.
    pub click: bool,
    pub click_gain: f32,
    /// The step shown in the panel (index into STEPS).
    pub step: usize,
}

impl StudyState {
    pub fn open(track: Arc<FileTrack>) -> StudyState {
        let project: Project = std::fs::read(project_file(&track)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let grid = Arc::new(Grid::build(&track, &project));
        StudyState { track, saved: project.clone(), project, grid, click: true, click_gain: 0.5, step: 0 }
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
    Hide,
}

const STEPS: [&str; 5] = ["Tempo", "Bars", "Key", "Sections", "Parts"];

impl Project {
    fn done(&self, step: usize) -> bool {
        let c = &self.checked;
        [c.tempo, c.bars, c.key, c.sections, c.parts][step]
    }

    fn done_mut(&mut self, step: usize) -> &mut bool {
        let c = &mut self.checked;
        match step {
            0 => &mut c.tempo,
            1 => &mut c.bars,
            2 => &mut c.key,
            3 => &mut c.sections,
            _ => &mut c.parts,
        }
    }
}

/// Equal-width buttons across the panel; the chosen one is filled.
fn segmented<T: PartialEq + Copy>(ui: &mut Ui, theme: &Theme, value: &mut T, options: &[(T, String)]) -> bool {
    let c = &theme.colors;
    let h = theme.style.font_size * 2.0;
    let gap = 4.0;
    let w = (ui.available_width() - gap * (options.len() as f32 - 1.0)) / options.len() as f32;
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (v, label) in options {
            let on = *value == *v;
            let text = if on { RichText::new(label).strong().color(c.background.c32()) } else { RichText::new(label).color(c.text.c32()) };
            let b = egui::Button::new(text).fill(if on { c.accent.c32() } else { c.panel.c32() }).min_size(egui::vec2(w, h));
            if ui.add(b).clicked() && !on {
                *value = *v;
                changed = true;
            }
        }
    });
    changed
}

/// A prominent (filled) button.
fn primary(ui: &mut Ui, theme: &Theme, text: &str, width: f32) -> bool {
    let c = &theme.colors;
    let b = egui::Button::new(RichText::new(text).strong().color(c.background.c32()))
        .fill(c.accent.c32())
        .min_size(egui::vec2(width, theme.style.font_size * 2.0));
    ui.add(b).clicked()
}

fn check_mark(painter: &egui::Painter, center: egui::Pos2, r: f32, color: egui::Color32) {
    let pts = [center + egui::vec2(-0.45 * r, 0.0), center + egui::vec2(-0.1 * r, 0.35 * r), center + egui::vec2(0.5 * r, -0.35 * r)];
    painter.line_segment([pts[0], pts[1]], egui::Stroke::new(2.0, color));
    painter.line_segment([pts[1], pts[2]], egui::Stroke::new(2.0, color));
}

/// One-line summary of a step's current answer.
fn summary(st: &StudyState, grid: &Grid, step: usize) -> String {
    match step {
        0 => format!("{:.0} BPM", grid.bpm()),
        1 => format!("{} beats per bar", grid.beats_per_bar),
        2 => grid.key.map_or("unknown".into(), key_name),
        3 => format!("{} sections", grid.sections.len()),
        _ => {
            let p = &st.project.parts;
            let names: Vec<&str> = [(p.vocals, "Vocals"), (p.piano, "Piano"), (p.guitar, "Guitar"), (p.bass, "Bass"), (p.other, "Other")]
                .into_iter()
                .filter(|x| x.0)
                .map(|x| x.1)
                .collect();
            if names.is_empty() { "none".into() } else { names.join(", ") }
        }
    }
}

/// The guided checks, shown beside the views. One step at a time, with what's playing now
/// shown large at the top.
pub fn panel(ui: &mut Ui, theme: &Theme, st: &mut StudyState, now: u64) -> Option<PanelAction> {
    let c = theme.colors.clone();
    let fs = theme.style.font_size;
    let mut action = None;
    let grid = st.grid.clone();
    let card = |fill: egui::Color32, stroke: egui::Color32| {
        egui::Frame::new().fill(fill).stroke(egui::Stroke::new(1.0, stroke)).corner_radius(theme.style.corner_radius).inner_margin(egui::Margin::same(10))
    };
    egui::ScrollArea::vertical().show(ui, |ui| {
        // ---- Header ----
        ui.horizontal(|ui| {
            ui.label(RichText::new("Check the song").size(fs * 1.25).strong().color(c.text.c32()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Hide").on_hover_text("Hide this panel (the Check button in the top bar brings it back)").clicked() {
                    action = Some(PanelAction::Hide);
                }
            });
        });
        let n_done = (0..STEPS.len()).filter(|&i| st.project.done(i)).count();
        ui.label(RichText::new(format!("{n_done} of {} checked · saved for this song", STEPS.len())).color(c.text_dim.c32()));
        ui.add_space(6.0);

        // ---- Will it work ----
        let r = &grid.report;
        let level_col = |l: Level| match l {
            Level::Good => c.accent.c32(),
            Level::Fair => c.warn.c32(),
            Level::Poor => c.clip.c32(),
        };
        egui::CollapsingHeader::new(RichText::new(format!("Will it work? {}", r.verdict)).color(r.level.map_or(c.text.c32(), level_col)))
            .id_salt("report")
            .default_open(true)
            .show(ui, |ui| {
                for (l, text) in &r.lines {
                    ui.horizontal(|ui| {
                        let (dot, _) = ui.allocate_exact_size(egui::vec2(fs * 0.8, fs), egui::Sense::hover());
                        ui.painter().circle_filled(dot.center(), fs * 0.25, level_col(*l));
                        ui.label(RichText::new(text).color(c.text.c32()));
                    });
                }
            });
        ui.add_space(6.0);

        // ---- Now: bar, beat, section ----
        card(c.panel.c32(), c.grid.c32()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            let (bar, beat) = grid.position(now).unwrap_or((0, 0));
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("Bar {bar}")).size(fs * 2.0).strong().color(c.text.c32()));
                ui.label(RichText::new(format!("beat {beat} of {}", grid.beats_per_bar)).size(fs * 1.1).color(c.text_dim.c32()));
            });
            // Beat dots: beat 1 larger, the current beat lit.
            ui.horizontal(|ui| {
                for b in 1..=grid.beats_per_bar {
                    let size = fs * if b == 1 { 1.5 } else { 1.1 };
                    let (r, _) = ui.allocate_exact_size(egui::vec2(fs * 1.6, fs * 1.6), egui::Sense::hover());
                    let col = match (b == beat, b == 1) {
                        (true, true) => c.accent.c32(),
                        (true, false) => c.text.c32(),
                        _ => c.grid.c32(),
                    };
                    ui.painter().circle_filled(r.center(), size * 0.45, col);
                }
            });
            if let Some(s) = grid.section_at(now) {
                ui.label(RichText::new(format!("Section: {}", s.name)).size(fs * 1.05).color(c.text.c32()));
            }
            ui.horizontal(|ui| {
                let label = if st.click { "Click: on" } else { "Click: off" };
                if ui.add(egui::Button::selectable(st.click, label)).on_hover_text("A click on every beat; higher on beat 1").clicked() {
                    st.click = !st.click;
                }
                ui.add_enabled(st.click, egui::Slider::new(&mut st.click_gain, 0.0..=1.0).text("volume").show_value(false));
            });
        });
        ui.add_space(8.0);

        // ---- Stepper ----
        let step = st.step.min(STEPS.len() - 1);
        let (row, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), fs * 3.2), egui::Sense::hover());
        let r = fs * 0.75;
        let xs: Vec<f32> = (0..STEPS.len()).map(|i| row.left() + r + (row.width() - 2.0 * r) * i as f32 / (STEPS.len() - 1) as f32).collect();
        let cy = row.top() + r + 2.0;
        let painter = ui.painter();
        painter.line_segment([egui::pos2(xs[0], cy), egui::pos2(xs[STEPS.len() - 1], cy)], egui::Stroke::new(2.0, c.grid.c32()));
        for (i, &x) in xs.iter().enumerate() {
            let center = egui::pos2(x, cy);
            let done = st.project.done(i);
            let resp = ui.interact(egui::Rect::from_center_size(center + egui::vec2(0.0, fs * 0.5), egui::vec2(r * 3.0, fs * 3.0)), ui.scope_id().with(("step", i)), egui::Sense::click());
            let fill = if done { c.accent.c32() } else { c.panel.c32() };
            let ring = if i == step { c.text.c32() } else if done { c.accent.c32() } else { c.grid.c32() };
            painter.circle(center, r, fill, egui::Stroke::new(if i == step { 2.5 } else { 1.5 }, ring));
            if done {
                check_mark(painter, center, r, c.background.c32());
            } else {
                painter.text(center, egui::Align2::CENTER_CENTER, format!("{}", i + 1), egui::FontId::proportional(fs * 0.9), c.text.c32());
            }
            let label_col = if i == step { c.text.c32() } else { c.text_dim.c32() };
            painter.text(egui::pos2(x, cy + r + 3.0), egui::Align2::CENTER_TOP, STEPS[i], egui::FontId::proportional(fs * 0.75), label_col);
            if resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                st.step = i;
            }
        }

        // ---- The current step ----
        let value = summary(st, &grid, step);
        let p = &mut st.project;
        card(c.panel.c32(), c.accent.c32()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(format!("Step {} · {}", step + 1, STEPS[step])).color(c.text_dim.c32()));
            ui.label(RichText::new(&value).size(fs * 1.6).strong().color(c.text.c32()));
            ui.add_space(4.0);
            let question = [
                "Does the click land on the beat you'd tap your foot to?",
                "The higher click is beat 1. Does it land where each bar starts?",
                "Does this sound like the song's home key?",
                "Repeated parts share a name. Rename them (Verse, Chorus, …), join or split.",
                "Which parts should be written out as notes?",
            ][step];
            ui.label(RichText::new(question).size(fs * 1.0).color(c.text.c32()));
            ui.add_space(6.0);
            match step {
                0 => {
                    let bpm = grid.bpm();
                    let base = match p.tempo {
                        TempoFix::AsDetected => bpm,
                        TempoFix::Double => bpm / 2.0,
                        TempoFix::Half => bpm * 2.0,
                    };
                    segmented(ui, theme, &mut p.tempo, &[
                        (TempoFix::Half, format!("Half ({:.0})", base / 2.0)),
                        (TempoFix::AsDetected, format!("As found ({base:.0})")),
                        (TempoFix::Double, format!("Double ({:.0})", base * 2.0)),
                    ]);
                }
                1 => {
                    ui.label(RichText::new("Beats per bar").color(c.text_dim.c32()));
                    let mut bpb = p.beats_per_bar.unwrap_or(grid.detected_bpb);
                    let opts: Vec<(u32, String)> = [2, 3, 4, 5, 6, 7].iter().map(|&b| (b, format!("{b}"))).collect();
                    if segmented(ui, theme, &mut bpb, &opts) {
                        p.beats_per_bar = Some(bpb);
                    }
                    ui.label(RichText::new(format!("Found: {}", grid.detected_bpb)).small().color(c.text_dim.c32()));
                    ui.add_space(4.0);
                    ui.label(RichText::new("Move beat 1").color(c.text_dim.c32()));
                    let mut shift = 0i32;
                    if segmented(ui, theme, &mut shift, &[(-1, "One beat earlier".to_string()), (0, "Here".to_string()), (1, "One beat later".to_string())]) {
                        p.bar_shift += shift;
                    }
                }
                2 => {
                    ui.horizontal(|ui| {
                        ui.menu_button(RichText::new("Choose key").size(fs * 1.0), |ui| {
                            if ui.selectable_label(p.key.is_none(), "As found").clicked() {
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
                            if ui.button(format!("Try {}", key_name(rel))).clicked() {
                                p.key = Some(rel);
                            }
                        }
                    });
                }
                3 => {
                    let mut sections = p.sections.clone().unwrap_or_else(|| grid.sections.clone());
                    let mut changed = false;
                    let mut remove = None;
                    let current = grid.section_at(now).map(|s| s.start);
                    for (i, s) in sections.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            let here = current == Some(s.start);
                            let t = RichText::new(clock(s.start as f64 / RATE as f64)).monospace();
                            if ui.add(egui::Button::selectable(here, t)).on_hover_text("Play from here").clicked() {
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
                    if ui.button("New section at this bar").clicked() {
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
                }
                _ => {
                    use crate::ml::{STEM_BASS, STEM_GUITAR, STEM_OTHER, STEM_PIANO, STEM_VOCALS};
                    let have = st.track.stem_count;
                    for (stem, name, on) in [
                        (STEM_VOCALS, "Vocals", &mut p.parts.vocals),
                        (STEM_PIANO, "Piano", &mut p.parts.piano),
                        (STEM_GUITAR, "Guitar", &mut p.parts.guitar),
                        (STEM_BASS, "Bass", &mut p.parts.bass),
                        (STEM_OTHER, "Other instruments", &mut p.parts.other),
                    ] {
                        if stem < have {
                            ui.checkbox(on, RichText::new(name).size(fs * 1.05));
                        }
                    }
                }
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if step > 0 && ui.add(egui::Button::new("Back").min_size(egui::vec2(fs * 4.0, fs * 2.0))).clicked() {
                    st.step = step - 1;
                }
                let w = ui.available_width();
                if p.done(step) {
                    ui.label(RichText::new("Checked").strong().color(c.accent.c32()));
                    if ui.small_button("Undo").clicked() {
                        *p.done_mut(step) = false;
                    }
                    if step + 1 < STEPS.len() && ui.button("Next").clicked() {
                        st.step = step + 1;
                    }
                } else if primary(ui, theme, if step + 1 < STEPS.len() { "Looks right, next" } else { "Looks right" }, w) {
                    *p.done_mut(step) = true;
                    if step + 1 < STEPS.len() {
                        st.step = step + 1;
                    }
                }
            });
        });
        ui.add_space(8.0);

        // ---- All steps at a glance ----
        for i in 0..STEPS.len() {
            let done = st.project.done(i);
            let text = format!("{}: {}{}", STEPS[i], summary(st, &grid, i), if done { "  (checked)" } else { "" });
            let col = if done { c.accent.c32() } else { c.text_dim.c32() };
            if ui.add(egui::Button::selectable(i == st.step, RichText::new(text).color(col)).frame(false)).clicked() {
                st.step = i;
            }
        }
        ui.add_space(6.0);
        if ui.small_button("Reset to what was found").on_hover_text("Forget this song's corrections").clicked() {
            st.project = Project::default();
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
