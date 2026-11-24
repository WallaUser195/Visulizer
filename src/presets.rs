//! Presets: named snapshots of the whole layout (modules + their settings), optionally with a
//! theme. Stored as JSON in ~/.config/visualizer/presets/. Number keys 1–9 switch between
//! them in alphabetical order.

use std::path::PathBuf;

use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};

use crate::layout::Layout;

#[derive(Clone, Serialize, Deserialize)]
pub struct Preset {
    pub layout: Layout,
    /// Theme to switch to with this preset; `None` leaves the theme alone.
    #[serde(default)]
    pub theme: Option<String>,
}

pub struct Presets {
    dir: PathBuf,
    pub names: Vec<String>,
}

pub fn valid_name(name: &str) -> bool {
    let n = name.trim();
    !n.is_empty() && n.len() <= 64 && !n.starts_with('.') && !n.contains(['/', '\\'])
}

impl Presets {
    /// Opens the preset folder. Each default preset is written once, the first time this
    /// version of the app knows about it; deleting it later sticks.
    pub fn new(dir: PathBuf, defaults: impl FnOnce() -> Vec<(&'static str, Preset)>) -> Self {
        let fresh = !dir.exists();
        if let Err(e) = std::fs::create_dir_all(&dir) {
            log::warn!("cannot create preset dir {}: {e}", dir.display());
        }
        let record = dir.join(".seeded");
        let mut seeded: Vec<String> = match std::fs::read_to_string(&record) {
            Ok(t) => t.lines().map(String::from).collect(),
            // Folders from before the record existed already got these.
            Err(_) if !fresh => ["Main", "Minimal", "Studio"].map(String::from).to_vec(),
            Err(_) => vec![],
        };
        let mut p = Presets { dir, names: vec![] };
        for (name, preset) in defaults() {
            if !seeded.iter().any(|n| n == name) {
                let _ = p.save(name, &preset);
                seeded.push(name.to_string());
            }
        }
        let _ = std::fs::write(&record, seeded.join("\n"));
        p.refresh();
        p
    }

    pub fn refresh(&mut self) {
        let mut names: Vec<String> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                (p.extension()? == "json").then(|| p.file_stem()?.to_str().map(String::from))?
            })
            .collect();
        names.sort_by_key(|n| n.to_lowercase());
        self.names = names;
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{}.json", name.trim()))
    }

    pub fn load(&self, name: &str) -> Result<Preset> {
        let p = self.path(name);
        let text = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", p.display()))
    }

    pub fn save(&mut self, name: &str, preset: &Preset) -> Result<()> {
        if !valid_name(name) {
            bail!("invalid preset name {name:?}");
        }
        std::fs::write(self.path(name), serde_json::to_string_pretty(preset)?)?;
        self.refresh();
        Ok(())
    }

    pub fn delete(&mut self, name: &str) {
        let _ = std::fs::remove_file(self.path(name));
        self.refresh();
    }
}
