//! Theme loading, inheritance, hot reload, and application to egui.
//!
//! Every theme is deep-merged over the built-in "midnight" theme (and over its `inherits`
//! chain), so user themes only need to list what they change.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, unbounded};
use egui::{Color32, CornerRadius, Stroke};
use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub const ROOT_THEME: &str = "midnight";

/// FNV-1a hashes of theme files that older versions copied into the themes folder. Untouched
/// copies are removed at startup so they don't shadow the (newer) built-ins.
const LEGACY_SEEDS: &[u64] = &[0x248d9cec0ebfc5e2, 0x69cb3798cdc6b16c, 0x603598404895e9df, 0x8febe7ea35c3258f];

const THEMES_README: &str = "\
Visualizer themes
=================

Built-in themes live inside the app and update with it. Read-only copies are in reference/,
and reference/midnight.toml lists every available option with comments.

To make your own theme, create a .toml file in this folder (not in reference/). The file name
is the theme's name in the app. Start it with the theme you want to build on and list only
what you change:

    inherits = \"synthwave\"
    name = \"My Synthwave\"

    [waveform]
    gradient = [\"#00e5ff\", \"#ff4fd8\"]

Saving a file updates the app immediately. A file named after a built-in (e.g. synthwave.toml)
replaces it; inherits = \"synthwave\" inside that file still refers to the built-in.
";

fn fnv64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

const BUILTIN: &[(&str, &str)] = &[
    ("midnight", include_str!("../themes/midnight.toml")),
    ("synthwave", include_str!("../themes/synthwave.toml")),
    ("phosphor", include_str!("../themes/phosphor.toml")),
    ("paper", include_str!("../themes/paper.toml")),
];

// ---------------------------------------------------------------------------------------------
// Color & gradient value types
// ---------------------------------------------------------------------------------------------

/// An sRGB color with straight (unmultiplied) alpha, written as a hex string in theme files.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color(pub [u8; 4]);

impl Color {
    pub fn c32(self) -> Color32 {
        let [r, g, b, a] = self.0;
        Color32::from_rgba_unmultiplied(r, g, b, a)
    }
    /// Straight-alpha floats in 0..1 (sRGB-encoded), for shaders.
    pub fn f32(self) -> [f32; 4] {
        self.0.map(|v| v as f32 / 255.0)
    }
    pub fn with_alpha_mul(self, m: f32) -> Color32 {
        let [r, g, b, a] = self.0;
        Color32::from_rgba_unmultiplied(r, g, b, (a as f32 * m.clamp(0.0, 1.0)) as u8)
    }
}

fn parse_hex(s: &str) -> Result<[u8; 4], String> {
    let h = s.trim().strip_prefix('#').ok_or_else(|| format!("color {s:?} must start with '#'"))?;
    let nib = |c: u8| -> Result<u8, String> {
        (c as char).to_digit(16).map(|d| d as u8).ok_or_else(|| format!("bad hex digit in {s:?}"))
    };
    let b = h.as_bytes();
    let byte = |i: usize| -> Result<u8, String> { Ok(nib(b[i])? << 4 | nib(b[i + 1])?) };
    match b.len() {
        3 => Ok([nib(b[0])? * 17, nib(b[1])? * 17, nib(b[2])? * 17, 255]),
        6 => Ok([byte(0)?, byte(2)?, byte(4)?, 255]),
        8 => Ok([byte(0)?, byte(2)?, byte(4)?, byte(6)?]),
        _ => Err(format!("color {s:?} must be #rgb, #rrggbb or #rrggbbaa")),
    }
}

fn to_hex(c: [u8; 4]) -> String {
    if c[3] == 255 {
        format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
    } else {
        format!("#{:02x}{:02x}{:02x}{:02x}", c[0], c[1], c[2], c[3])
    }
}

impl Serialize for Color {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&to_hex(self.0))
    }
}

impl<'de> Deserialize<'de> for Color {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        parse_hex(&s).map(Color).map_err(serde::de::Error::custom)
    }
}

pub const MAX_GRADIENT_STOPS: usize = 8;

/// Color stops at positions 0..1. Written as `["#hex", "#hex@0.7", ...]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    pub stops: Vec<(f32, [u8; 4])>,
}

impl Gradient {
    pub fn sample(&self, t: f32) -> Color32 {
        let c = self.sample_raw(t);
        Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
    }

    fn sample_raw(&self, t: f32) -> [u8; 4] {
        let s = &self.stops;
        if t <= s[0].0 {
            return s[0].1;
        }
        for w in s.windows(2) {
            let ((p0, c0), (p1, c1)) = (w[0], w[1]);
            if t <= p1 {
                let f = if p1 > p0 { (t - p0) / (p1 - p0) } else { 1.0 };
                return std::array::from_fn(|i| (c0[i] as f32 + (c1[i] as f32 - c0[i] as f32) * f).round() as u8);
            }
        }
        s[s.len() - 1].1
    }

    /// Positions packed 4 per vec4, colors as straight-alpha floats; for shader uniforms.
    pub fn gpu(&self) -> ([[f32; 4]; MAX_GRADIENT_STOPS], [[f32; 4]; 2], u32) {
        let mut colors = [[0.0; 4]; MAX_GRADIENT_STOPS];
        let mut pos = [[0.0; 4]; 2];
        for (i, (p, c)) in self.stops.iter().take(MAX_GRADIENT_STOPS).enumerate() {
            colors[i] = c.map(|v| v as f32 / 255.0);
            pos[i / 4][i % 4] = *p;
        }
        (colors, pos, self.stops.len().min(MAX_GRADIENT_STOPS) as u32)
    }
}

impl Serialize for Gradient {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let v: Vec<String> = self.stops.iter().map(|(p, c)| format!("{}@{p}", to_hex(*c))).collect();
        v.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Gradient {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let items = Vec::<String>::deserialize(d)?;
        parse_gradient(&items).map_err(serde::de::Error::custom)
    }
}

fn parse_gradient(items: &[String]) -> Result<Gradient, String> {
    if items.is_empty() {
        return Err("gradient needs at least one color".into());
    }
    if items.len() > MAX_GRADIENT_STOPS {
        return Err(format!("gradient has {} stops; the maximum is {MAX_GRADIENT_STOPS}", items.len()));
    }
    let mut stops: Vec<(Option<f32>, [u8; 4])> = Vec::new();
    for it in items {
        let (col, pos) = match it.split_once('@') {
            Some((c, p)) => {
                let p: f32 = p.trim().parse().map_err(|_| format!("bad gradient position in {it:?}"))?;
                (c, Some(p.clamp(0.0, 1.0)))
            }
            None => (it.as_str(), None),
        };
        stops.push((pos, parse_hex(col)?));
    }
    // Unpinned ends default to 0 and 1; unpinned middles are spread evenly between pinned neighbours.
    let n = stops.len();
    if stops[0].0.is_none() {
        stops[0].0 = Some(0.0);
    }
    if n > 1 && stops[n - 1].0.is_none() {
        stops[n - 1].0 = Some(1.0);
    }
    let mut i = 0;
    while i < n {
        if stops[i].0.is_some() {
            i += 1;
            continue;
        }
        let a = i - 1;
        let mut b = i;
        while stops[b].0.is_none() {
            b += 1;
        }
        let (pa, pb) = (stops[a].0.unwrap(), stops[b].0.unwrap());
        for k in i..b {
            stops[k].0 = Some(pa + (pb - pa) * (k - a) as f32 / (b - a) as f32);
        }
        i = b;
    }
    let mut out: Vec<(f32, [u8; 4])> = stops.into_iter().map(|(p, c)| (p.unwrap(), c)).collect();
    // Keep positions monotonic so sampling is well defined.
    for k in 1..out.len() {
        if out[k].0 < out[k - 1].0 {
            out[k].0 = out[k - 1].0;
        }
    }
    Ok(Gradient { stops: out })
}

// ---------------------------------------------------------------------------------------------
// Theme schema
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Theme {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inherits: Option<String>,
    pub name: String,
    pub dark: bool,
    pub notes: [Color; 12],
    pub colors: Colors,
    pub style: StyleTokens,
    pub waveform: WaveformTheme,
    pub spectrum: SpectrumTheme,
    pub spectrogram: SpectrogramTheme,
    pub scope: ScopeTheme,
    pub vectorscope: VectorscopeTheme,
    pub meter: MeterTheme,
    pub vu: VuTheme,
    pub loudness: LoudnessTheme,
    pub piano: PianoTheme,
    pub pitch: PitchTheme,
    pub drums: DrumsTheme,
    pub stems: StemsTheme,
    pub fx: Fx,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Colors {
    pub background: Color,
    pub panel: Color,
    pub panel_alt: Color,
    pub text: Color,
    pub text_dim: Color,
    pub accent: Color,
    pub grid: Color,
    pub warn: Color,
    pub clip: Color,
    /// Channel colors, used by every view that shows left and right separately.
    pub left: Color,
    pub right: Color,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StyleTokens {
    pub font_size: f32,
    pub corner_radius: f32,
    pub line_width: f32,
    /// Space between modules, in points.
    pub gap: f32,
    /// Space between a module's border and its content, in points.
    pub padding: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WaveformTheme {
    pub gradient: Gradient,
    pub rms_color: Color,
    pub rms_mix: f32,
    pub center_line: Color,
    /// Multiplies [fx] glow for this kind of view.
    pub glow: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SpectrumTheme {
    /// Fill, bottom → top.
    pub gradient: Gradient,
    pub line: Color,
    pub line_width: f32,
    pub fill_alpha: f32,
    pub peak: Color,
    /// Multiplies [fx] glow for this kind of view.
    pub glow: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SpectrogramTheme {
    /// Quiet → loud. Transparent low end lets the module background show through.
    pub colormap: Gradient,
    /// Multiplies [fx] glow for this kind of view.
    pub glow: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ScopeTheme {
    /// Trace color for mono modes (L/R modes use colors.left / colors.right).
    pub color: Color,
    pub line_width: f32,
    /// Multiplies [fx] glow for this kind of view.
    pub glow: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VectorscopeTheme {
    pub color: Color,
    pub line_width: f32,
    /// Brightness of each trace segment; overlapping traces add up.
    pub intensity: f32,
    /// Multiplies [fx] glow for this kind of view.
    pub glow: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MeterTheme {
    pub gradient: Gradient,
    pub track: Color,
    pub peak_hold: Color,
    pub peak_alpha: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VuTheme {
    pub face: Color,
    pub ink: Color,
    pub red: Color,
    pub needle: Color,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LoudnessTheme {
    pub momentary: Color,
    pub short_term: Color,
    pub integrated: Color,
    pub target: Color,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PianoTheme {
    /// Unlit key colors; lit keys blend toward their note color.
    pub white: Color,
    pub black: Color,
    pub glow: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PitchTheme {
    pub line_width: f32,
    pub glow: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DrumsTheme {
    pub kick: Color,
    pub snare: Color,
    pub hat: Color,
    pub glow: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StemsTheme {
    pub vocals: Color,
    pub drums: Color,
    pub bass: Color,
    pub other: Color,
    pub guitar: Color,
    pub piano: Color,
    pub glow: f32,
}

impl StemsTheme {
    /// Color of a stem (crate::ml::STEM_*).
    pub fn color(&self, stem: usize) -> Color {
        use crate::ml::{STEM_BASS, STEM_DRUMS, STEM_GUITAR, STEM_PIANO, STEM_VOCALS};
        match stem {
            STEM_VOCALS => self.vocals,
            STEM_DRUMS => self.drums,
            STEM_BASS => self.bass,
            STEM_GUITAR => self.guitar,
            STEM_PIANO => self.piano,
            _ => self.other,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Fx {
    /// Glow intensity for views with glow enabled (0 = none).
    pub glow: f32,
    /// Glow blur radius in points.
    pub glow_radius: f32,
    /// Multiplies every view's trail (persistence) time. 0 disables trails.
    pub trail_scale: f32,
}

impl Theme {
    pub fn builtin_root() -> Theme {
        let v: toml::Value = toml::from_str(BUILTIN[0].1).expect("built-in root theme parses");
        v.try_into().expect("built-in root theme is complete")
    }

    /// Push the theme into egui's global style (all widgets, panels, text).
    pub fn apply_to_egui(&self, ctx: &egui::Context) {
        let c = &self.colors;
        let radius = CornerRadius::same(self.style.corner_radius.clamp(0.0, 255.0) as u8);
        let mut v = if self.dark { egui::Visuals::dark() } else { egui::Visuals::light() };
        v.panel_fill = c.panel.c32();
        v.window_fill = c.panel.c32();
        v.extreme_bg_color = c.background.c32();
        v.faint_bg_color = c.panel_alt.c32();
        v.code_bg_color = c.panel_alt.c32();
        v.override_text_color = Some(c.text.c32());
        v.hyperlink_color = c.accent.c32();
        v.warn_fg_color = c.warn.c32();
        v.error_fg_color = c.clip.c32();
        v.selection.bg_fill = c.accent.with_alpha_mul(0.35);
        v.selection.stroke = Stroke::new(1.0, c.accent.c32());
        v.window_stroke = Stroke::new(1.0, c.grid.c32());
        v.window_corner_radius = radius;
        v.menu_corner_radius = radius;

        let w = &mut v.widgets;
        w.noninteractive.bg_fill = c.panel.c32();
        w.noninteractive.weak_bg_fill = c.panel.c32();
        w.noninteractive.bg_stroke = Stroke::new(1.0, c.grid.c32());
        w.noninteractive.fg_stroke = Stroke::new(1.0, c.text_dim.c32());
        w.inactive.bg_fill = c.panel_alt.c32();
        w.inactive.weak_bg_fill = c.panel_alt.c32();
        w.inactive.fg_stroke = Stroke::new(1.0, c.text.c32());
        w.hovered.bg_fill = c.accent.with_alpha_mul(0.25);
        w.hovered.weak_bg_fill = c.accent.with_alpha_mul(0.25);
        w.hovered.bg_stroke = Stroke::new(1.0, c.accent.with_alpha_mul(0.6));
        w.hovered.fg_stroke = Stroke::new(1.5, c.text.c32());
        w.active.bg_fill = c.accent.with_alpha_mul(0.45);
        w.active.weak_bg_fill = c.accent.with_alpha_mul(0.45);
        w.active.bg_stroke = Stroke::new(1.0, c.accent.c32());
        w.active.fg_stroke = Stroke::new(2.0, c.text.c32());
        w.open.bg_fill = c.panel_alt.c32();
        w.open.weak_bg_fill = c.accent.with_alpha_mul(0.2);
        w.open.fg_stroke = Stroke::new(1.0, c.text.c32());
        for ws in [&mut w.noninteractive, &mut w.inactive, &mut w.hovered, &mut w.active, &mut w.open] {
            ws.corner_radius = radius;
        }

        let size = self.style.font_size.clamp(6.0, 48.0);
        ctx.set_theme(if self.dark { egui::Theme::Dark } else { egui::Theme::Light });
        ctx.all_styles_mut(|style| {
            style.visuals = v.clone();
            for (ts, font) in style.text_styles.iter_mut() {
                font.size = match ts {
                    egui::TextStyle::Small => size * 0.8,
                    egui::TextStyle::Heading => size * 1.4,
                    _ => size,
                };
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Loading with inheritance + hot reload
// ---------------------------------------------------------------------------------------------

fn merge(base: &mut toml::Value, over: toml::Value) {
    match (base, over) {
        (toml::Value::Table(b), toml::Value::Table(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(bv) => merge(bv, v),
                    None => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

fn builtin(name: &str) -> Option<&'static str> {
    BUILTIN.iter().find(|(n, _)| *n == name).map(|(_, t)| *t)
}

pub struct ThemeManager {
    dir: PathBuf,
    pub current: Theme,
    pub current_name: String,
    pub available: Vec<String>,
    /// Last load error, shown in the UI. The previous good theme stays active.
    pub error: Option<String>,
    /// Bumped on every successful (re)load so dependants can refresh.
    pub generation: u64,
    rx: Receiver<()>,
    pending_since: Option<Instant>,
    _watcher: Option<RecommendedWatcher>,
}

impl ThemeManager {
    pub fn new(dir: PathBuf, name: &str) -> Self {
        let refdir = dir.join("reference");
        if let Err(e) = std::fs::create_dir_all(&refdir) {
            log::warn!("cannot create theme dir {}: {e}", refdir.display());
        }
        for (n, text) in BUILTIN {
            let _ = std::fs::write(refdir.join(format!("{n}.toml")), text);
            // Remove untouched copies left by older versions (user edits are kept).
            let p = dir.join(format!("{n}.toml"));
            if let Ok(cur) = std::fs::read(&p)
                && (cur == text.as_bytes() || LEGACY_SEEDS.contains(&fnv64(&cur)))
            {
                let _ = std::fs::remove_file(&p);
            }
        }
        let _ = std::fs::write(dir.join("README.txt"), THEMES_README);
        let (tx, rx) = unbounded();
        let watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            if res.is_ok() {
                let _ = tx.send(());
            }
        })
        .and_then(|mut w| w.watch(&dir, RecursiveMode::NonRecursive).map(|_| w))
        .map_err(|e| log::warn!("theme hot reload unavailable: {e}"))
        .ok();

        let mut tm = ThemeManager {
            dir,
            current: Theme::builtin_root(),
            current_name: ROOT_THEME.into(),
            available: vec![],
            error: None,
            generation: 0,
            rx,
            pending_since: None,
            _watcher: watcher,
        };
        tm.refresh_list();
        if tm.set(name).is_err() && name != ROOT_THEME {
            let _ = tm.set(ROOT_THEME);
        }
        tm
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn refresh_list(&mut self) {
        let mut names: Vec<String> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                (p.extension()? == "toml").then(|| p.file_stem()?.to_str().map(String::from))?
            })
            .collect();
        for (n, _) in BUILTIN {
            if !names.iter().any(|x| x == n) {
                names.push((*n).into());
            }
        }
        names.sort();
        self.available = names;
    }

    /// Theme source text and whether it came from the user's folder.
    fn read_source(&self, name: &str, builtin_only: bool) -> Result<(String, bool)> {
        if !builtin_only && let Ok(s) = std::fs::read_to_string(self.dir.join(format!("{name}.toml"))) {
            return Ok((s, true));
        }
        builtin(name).map(|s| (s.to_string(), false)).with_context(|| format!("theme {name:?} not found"))
    }

    fn load(&self, name: &str) -> Result<Theme> {
        // Walk the inherits chain (child first), then merge root → … → child.
        let mut chain: Vec<toml::Value> = Vec::new();
        let mut cur = Some((name.to_string(), false));
        while let Some((n, builtin_only)) = cur {
            if chain.len() > 8 {
                bail!("theme inheritance is too deep (cycle?)");
            }
            let (text, from_user) = self.read_source(&n, builtin_only)?;
            let v: toml::Value = toml::from_str(&text).with_context(|| format!("{n}.toml"))?;
            // A user file that inherits its own name builds on the built-in of that name.
            cur = v.get("inherits").and_then(|i| i.as_str()).map(|i| (i.to_string(), from_user && i == n));
            chain.push(v);
        }
        let mut merged: toml::Value = toml::from_str(BUILTIN[0].1)?;
        for v in chain.into_iter().rev() {
            merge(&mut merged, v);
        }
        let theme: Theme = merged.try_into().with_context(|| format!("{name}.toml"))?;
        Ok(theme)
    }

    pub fn set(&mut self, name: &str) -> Result<()> {
        match self.load(name) {
            Ok(t) => {
                self.current = t;
                self.current_name = name.into();
                self.error = None;
                self.generation += 1;
                Ok(())
            }
            Err(e) => {
                let msg = format!("{e:#}");
                log::warn!("theme load failed: {msg}");
                self.error = Some(msg);
                Err(e)
            }
        }
    }

    /// Call once per frame. Returns true when the active theme changed.
    pub fn poll(&mut self) -> bool {
        while self.rx.try_recv().is_ok() {
            self.pending_since = Some(Instant::now());
        }
        // Debounce: editors often write a file in several steps.
        if let Some(t) = self.pending_since
            && t.elapsed() > Duration::from_millis(120)
        {
            self.pending_since = None;
            self.refresh_list();
            let before = self.generation;
            let name = self.current_name.clone();
            let _ = self.set(&name);
            return self.generation != before;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_parse_and_inherit() {
        let dir = std::env::temp_dir().join(format!("viz-theme-test-{}", std::process::id()));
        let tm = ThemeManager::new(dir.clone(), ROOT_THEME);
        for (n, _) in BUILTIN {
            tm.load(n).unwrap_or_else(|e| panic!("{n}: {e:#}"));
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn gradient_positions() {
        let g = parse_gradient(&["#000".into(), "#fff@0.8".into(), "#f00".into(), "#0f0".into()]).unwrap();
        let p: Vec<f32> = g.stops.iter().map(|s| s.0).collect();
        assert_eq!(p[0], 0.0);
        assert_eq!(p[1], 0.8);
        assert!((p[2] - 0.9).abs() < 1e-6);
        assert_eq!(p[3], 1.0);
    }

    #[test]
    fn hex_colors() {
        assert_eq!(parse_hex("#fff").unwrap(), [255, 255, 255, 255]);
        assert_eq!(parse_hex("#11223344").unwrap(), [0x11, 0x22, 0x33, 0x44]);
        assert!(parse_hex("123456").is_err());
    }
}
