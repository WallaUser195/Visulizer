//! Audio capture: source discovery and the PipeWire capture stream.
//!
//! PipeWire runs on its own thread (see [`pw`]). Captured samples go to the analysis thread
//! through a lock-free ring buffer. A new ring is created for each stream connection and its
//! consumer is handed over with [`crate::analysis::AnalysisMsg::NewStream`].

mod deep;
mod player;
mod pw;

pub use player::{FilePlay, PlayerCtl};

/// Sample rate of Deep mode's routing (and so of everything analyzed while it's on).
pub const DEEP_RATE: u32 = deep::RATE;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread::JoinHandle;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::analysis::AnalysisMsg;

/// What the user wants to listen to. Matching happens by name, so a selection survives the app
/// (or PipeWire) restarting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceSel {
    /// Monitor of the default output device. Follows default-device changes.
    DefaultOutput,
    /// An application's playback stream, matched by `application.name` or process binary.
    App { name: String },
    /// A specific output device (its monitor) or input device, matched by `node.name`.
    Device { name: String },
}

impl Default for SourceSel {
    fn default() -> Self {
        SourceSel::App { name: "spotify".into() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeClass {
    AppOutput,
    Sink,
    Source,
}

#[derive(Clone, Debug)]
pub struct NodeInfo {
    pub id: u32,
    pub serial: u64,
    pub class: NodeClass,
    pub node_name: String,
    pub app_name: Option<String>,
    pub binary: Option<String>,
    pub description: Option<String>,
}

impl NodeInfo {
    pub fn label(&self) -> String {
        match self.class {
            NodeClass::AppOutput => self
                .app_name
                .clone()
                .or_else(|| self.description.clone())
                .unwrap_or_else(|| self.node_name.clone()),
            _ => self.description.clone().unwrap_or_else(|| self.node_name.clone()),
        }
    }

    pub fn matches_app(&self, name: &str) -> bool {
        self.class == NodeClass::AppOutput
            && (self.app_name.as_deref().is_some_and(|a| a.eq_ignore_ascii_case(name))
                || self.binary.as_deref().is_some_and(|b| b.eq_ignore_ascii_case(name)))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum StreamStatus {
    #[default]
    Starting,
    /// Selected source isn't present yet (e.g. Spotify not running).
    Waiting(String),
    Connecting(String),
    Streaming(String),
    /// Linked, but the source isn't producing audio (e.g. playback paused).
    Paused(String),
    Error(String),
}

#[derive(Default)]
pub struct AudioShared {
    pub nodes: BTreeMap<u32, NodeInfo>,
    pub status: StreamStatus,
    pub rate: u32,
    pub channels: u32,
    /// Deep mode's delay when it's on.
    pub deep_delay: Option<f32>,
    /// Deep mode routing problem to show the user (e.g. EasyEffects took the app back).
    pub deep_conflict: Option<String>,
    /// How full the delay line is, per mille, until it starts playing (1000 = playing).
    pub deep_fill: Arc<std::sync::atomic::AtomicU32>,
}

pub enum Command {
    Select(SourceSel),
    /// Deep mode on (with this delay in seconds) or off.
    Deep(Option<f32>),
    /// Hear one stem instead of the mix (Deep or file mode), or the mix again.
    Monitor(Option<usize>),
    /// File mode: play this file instead of capturing (None = back to capturing).
    File(Option<FilePlay>),
    /// File mode: continue playback from this file frame.
    Seek(u64),
    Quit,
}

pub struct AudioHandle {
    tx: pipewire::channel::Sender<Command>,
    pub shared: Arc<Mutex<AudioShared>>,
    thread: Option<JoinHandle<()>>,
}

impl AudioHandle {
    pub fn start(
        initial: SourceSel,
        analysis_tx: crossbeam_channel::Sender<AnalysisMsg>,
        analysis: Arc<Mutex<crate::analysis::AnalysisShared>>,
        repaint: impl Fn() + Send + 'static,
    ) -> Self {
        let shared = Arc::new(Mutex::new(AudioShared::default()));
        let (tx, rx) = pipewire::channel::channel();
        let thread = {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("pipewire".into())
                .spawn(move || {
                    if let Err(e) = pw::run(rx, shared.clone(), analysis_tx, initial, Box::new(repaint), analysis) {
                        log::error!("pipewire thread failed: {e:#}");
                        shared.lock().status = StreamStatus::Error(format!("PipeWire: {e:#}"));
                    }
                })
                .expect("spawn pipewire thread")
        };
        AudioHandle { tx, shared, thread: Some(thread) }
    }

    pub fn select(&self, sel: SourceSel) {
        let _ = self.tx.send(Command::Select(sel));
    }

    pub fn set_deep(&self, delay_secs: Option<f32>) {
        let _ = self.tx.send(Command::Deep(delay_secs));
    }

    pub fn set_monitor(&self, stem: Option<usize>) {
        let _ = self.tx.send(Command::Monitor(stem));
    }

    pub fn set_file(&self, play: Option<FilePlay>) {
        let _ = self.tx.send(Command::File(play));
    }

    pub fn seek(&self, frame: u64) {
        let _ = self.tx.send(Command::Seek(frame));
    }
}

impl Drop for AudioHandle {
    fn drop(&mut self) {
        let _ = self.tx.send(Command::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
