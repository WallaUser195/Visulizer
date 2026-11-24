//! What we learned about each song (tempo, key, loudness), keyed by the player's track id, so
//! the next time it plays the analysis starts out right. Stored in
//! ~/.cache/visualizer/tracks.json.

use std::collections::HashMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackStats {
    pub title: String,
    pub artist: String,
    pub bpm: Option<f32>,
    pub tempo_confidence: f32,
    pub key_tonic: Option<usize>,
    pub key_minor: bool,
    pub key_confidence: f32,
    /// Integrated loudness of the whole song (LUFS).
    pub lufs: Option<f32>,
    /// How long it was listened to when these were recorded (seconds).
    pub listened_secs: f32,
}

pub struct TrackCache {
    path: PathBuf,
    map: HashMap<String, TrackStats>,
}

impl TrackCache {
    pub fn load() -> Self {
        let path = dirs::cache_dir().unwrap_or_else(|| PathBuf::from(".")).join("visualizer").join("tracks.json");
        let map = std::fs::read_to_string(&path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        TrackCache { path, map }
    }

    pub fn get(&self, id: &str) -> Option<&TrackStats> {
        self.map.get(id)
    }

    /// Merge new observations; a longer listen wins over a shorter one.
    pub fn record(&mut self, id: &str, new: TrackStats) {
        let e = self.map.entry(id.to_string()).or_default();
        let better = new.listened_secs >= e.listened_secs * 0.5;
        e.title = new.title;
        e.artist = new.artist;
        if new.bpm.is_some() && (better || e.bpm.is_none()) {
            e.bpm = new.bpm;
            e.tempo_confidence = new.tempo_confidence;
        }
        if new.key_tonic.is_some() && (better || e.key_tonic.is_none()) {
            e.key_tonic = new.key_tonic;
            e.key_minor = new.key_minor;
            e.key_confidence = new.key_confidence;
        }
        if new.lufs.is_some() && (better || e.lufs.is_none()) {
            e.lufs = new.lufs;
        }
        e.listened_secs = e.listened_secs.max(new.listened_secs);
    }

    pub fn save(&self) {
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(text) = serde_json::to_string_pretty(&self.map) {
            let tmp = self.path.with_extension("json.tmp");
            if std::fs::write(&tmp, text).and_then(|_| std::fs::rename(&tmp, &self.path)).is_err() {
                log::warn!("could not save {}", self.path.display());
            }
        }
    }
}
