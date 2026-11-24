//! Now playing: watches the selected app's MPRIS interface (Spotify:
//! `org.mpris.MediaPlayer2.spotify`) for track changes, so analysis can reset per song and
//! remember what it learned about each track.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::Mutex;
use zbus::zvariant::OwnedValue;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    /// Player's track id (Spotify: "/com/spotify/track/…"), or title+artist if missing.
    pub id: String,
    pub title: String,
    pub artist: String,
    pub length_secs: f32,
}

#[derive(Clone, Debug, Default)]
pub struct NowPlaying {
    /// MPRIS bus name in use, if a player was found.
    pub player: Option<String>,
    pub track: Option<Track>,
    pub playing: bool,
}

pub struct Watcher {
    pub shared: Arc<Mutex<NowPlaying>>,
    /// Which player to follow (matched against MPRIS names, e.g. "spotify").
    pub hint: Arc<Mutex<String>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Watcher {
    pub fn start(hint: String, on_change: impl Fn(&Track) + Send + 'static) -> Self {
        let shared = Arc::new(Mutex::new(NowPlaying::default()));
        let hint = Arc::new(Mutex::new(hint));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = {
            let (shared, hint, stop) = (shared.clone(), hint.clone(), stop.clone());
            std::thread::Builder::new()
                .name("nowplaying".into())
                .spawn(move || run(shared, hint, stop, on_change))
                .expect("spawn nowplaying")
        };
        Watcher { shared, hint, stop, thread: Some(thread) }
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn string(v: &OwnedValue) -> Option<String> {
    let v = v.try_clone().ok()?;
    if let Ok(s) = String::try_from(v.try_clone().ok()?) {
        return Some(s);
    }
    zbus::zvariant::OwnedObjectPath::try_from(v).ok().map(|p| p.to_string())
}

fn length_secs(v: &OwnedValue) -> f32 {
    let Ok(v2) = v.try_clone() else { return 0.0 };
    if let Ok(n) = u64::try_from(v2) {
        return n as f32 / 1e6;
    }
    v.try_clone().ok().and_then(|v| i64::try_from(v).ok()).map_or(0.0, |n| n as f32 / 1e6)
}

fn read_track(meta: &HashMap<String, OwnedValue>) -> Option<Track> {
    let title = meta.get("xesam:title").and_then(string).unwrap_or_default();
    let artist = meta
        .get("xesam:artist")
        .and_then(|v| v.try_clone().ok())
        .and_then(|v| Vec::<String>::try_from(v).ok())
        .map(|a| a.join(", "))
        .unwrap_or_default();
    if title.is_empty() && artist.is_empty() {
        return None;
    }
    let id = meta.get("mpris:trackid").and_then(string).unwrap_or_else(|| format!("{artist} — {title}"));
    let length_secs = meta.get("mpris:length").map_or(0.0, length_secs);
    Some(Track { id, title, artist, length_secs })
}

fn find_player(conn: &zbus::blocking::Connection, hint: &str) -> Option<String> {
    let dbus = zbus::blocking::fdo::DBusProxy::new(conn).ok()?;
    let names: Vec<String> = dbus
        .list_names()
        .ok()?
        .into_iter()
        .map(|n| n.to_string())
        .filter(|n| n.starts_with("org.mpris.MediaPlayer2."))
        .collect();
    let hint = hint.to_lowercase();
    names.iter().find(|n| !hint.is_empty() && n.to_lowercase().contains(&hint)).cloned()
}

fn run(shared: Arc<Mutex<NowPlaying>>, hint: Arc<Mutex<String>>, stop: Arc<AtomicBool>, on_change: impl Fn(&Track)) {
    let mut conn: Option<zbus::blocking::Connection> = None;
    let mut last_id: Option<String> = None;
    while !stop.load(Ordering::Relaxed) {
        if conn.is_none() {
            conn = zbus::blocking::Connection::session().map_err(|e| log::warn!("D-Bus session unavailable: {e}")).ok();
        }
        let mut state = NowPlaying::default();
        if let Some(c) = &conn {
            let h = hint.lock().clone();
            let found = find_player(c, &h);
            log::trace!("mpris player for {h:?}: {found:?}");
            if let Some(player) = found {
                if let Ok(proxy) = zbus::blocking::Proxy::new(c, player.as_str(), "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player") {
                    match proxy.get_property::<HashMap<String, OwnedValue>>("Metadata") {
                        Ok(meta) => {
                            state.track = read_track(&meta);
                            if state.track.is_none() {
                                log::debug!("metadata without title/artist: {:?}", meta.keys().collect::<Vec<_>>());
                            }
                        }
                        Err(e) => log::debug!("metadata: {e}"),
                    }
                    state.playing = proxy.get_property::<String>("PlaybackStatus").is_ok_and(|s| s == "Playing");
                }
                state.player = Some(player);
            }
        }
        if let Some(t) = &state.track
            && last_id.as_ref() != Some(&t.id)
        {
            last_id = Some(t.id.clone());
            log::info!("now playing: {} — {}", t.artist, t.title);
            on_change(t);
        }
        *shared.lock() = state;
        std::thread::sleep(Duration::from_millis(400));
    }
}
