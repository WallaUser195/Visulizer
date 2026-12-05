//! Persistent settings in ~/.config/visualizer/.
//!
//! `config.toml` holds human-editable app settings. `layout.json` holds the current module
//! layout, including every view's settings (machine-written).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::audio::SourceSel;
use crate::layout::Layout;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub theme: String,
    pub source: SourceSel,
    /// The preset the current layout came from, if any.
    pub preset: Option<String>,
    /// Global loudness-based auto gain used by views that enable it.
    pub auto_gain: crate::analysis::AutoGainConfig,
    /// Deep mode: how far the audio is delayed so the models can look ahead (seconds).
    pub deep_delay_secs: f32,
    /// Preset to switch to when Deep mode turns on ("" = keep the current layout).
    pub deep_preset: String,
    /// Deep mode's stem separation model (a Demucs name, see ml::MODELS).
    pub deep_model: String,
    /// File mode: recently opened files, newest first.
    pub recent_files: Vec<PathBuf>,
    /// File / Study mode: show the "Check the song" panel.
    pub check_panel: bool,
    /// File / Study mode: playback speed.
    pub play_speed: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            theme: crate::theme::ROOT_THEME.into(),
            source: SourceSel::default(),
            preset: None,
            auto_gain: Default::default(),
            deep_delay_secs: 6.0,
            deep_preset: "Deep".into(),
            deep_model: crate::ml::MODELS[0].0.into(),
            recent_files: Vec::new(),
            check_panel: true,
            play_speed: 1.0,
        }
    }
}

pub fn dir() -> PathBuf {
    dirs::config_dir().unwrap_or_else(|| PathBuf::from(".")).join("visualizer")
}

pub fn themes_dir() -> PathBuf {
    dir().join("themes")
}

pub fn presets_dir() -> PathBuf {
    dir().join("presets")
}

pub fn load_config() -> Config {
    let p = dir().join("config.toml");
    match std::fs::read_to_string(&p) {
        Ok(s) => toml::from_str(&s).unwrap_or_else(|e| {
            log::warn!("{}: {e}; using defaults", p.display());
            Config::default()
        }),
        Err(_) => Config::default(),
    }
}

pub fn load_layout() -> Option<Layout> {
    let p = dir().join("layout.json");
    let s = std::fs::read_to_string(&p).ok()?;
    serde_json::from_str(&s).map_err(|e| log::warn!("{}: {e}; using default layout", p.display())).ok()
}

pub fn layout_json(layout: &Layout) -> String {
    serde_json::to_string_pretty(layout).unwrap_or_default()
}

/// Serialized forms, used to detect changes cheaply before writing.
pub fn serialize(config: &Config, layout: &Layout) -> (String, String) {
    (toml::to_string_pretty(config).unwrap_or_default(), layout_json(layout))
}

pub fn write(serialized: &(String, String)) {
    let d = dir();
    if let Err(e) = std::fs::create_dir_all(&d) {
        log::warn!("cannot create {}: {e}", d.display());
        return;
    }
    for (name, text) in [("config.toml", &serialized.0), ("layout.json", &serialized.1)] {
        // Write-then-rename so a crash never leaves a half-written file.
        let tmp = d.join(format!(".{name}.tmp"));
        if let Err(e) = std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, d.join(name))) {
            log::warn!("saving {name}: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrips_through_toml() {
        let mut c = Config::default();
        c.preset = Some("Main".into());
        c.auto_gain.target_lufs = -10.0;
        let text = toml::to_string_pretty(&c).expect("serializes");
        let back: Config = toml::from_str(&text).expect("parses");
        assert_eq!(back, c, "{text}");
    }
}
