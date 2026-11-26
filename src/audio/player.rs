//! File mode playback: plays an analyzed file to the normal output and hands exactly what it
//! plays to the analysis, labelled with file positions (analysis frames = file frames).
//!
//! A seek starts a new stream at the new position; the analysis then rebuilds its history from
//! the file just before that point, so views are full straight away.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use anyhow::{Context as _, Result};
use pipewire as pw;
use pw::spa::pod::Pod;

use crate::analysis::{AnalysisMsg, FileStart};
use crate::filemode::FileTrack;

pub const NODE_NAME: &str = "visualizer_file";
const RING_SAMPLES: usize = 1 << 17;

/// Shared between the UI and the playback callback (atomics only: the callback never locks).
pub struct PlayerCtl {
    pub playing: AtomicBool,
    /// File frame of the next frame to play.
    pub pos: AtomicU64,
    /// Stem to hear instead of the mix (`usize::MAX` = the mix).
    pub monitor: AtomicUsize,
}

impl Default for PlayerCtl {
    fn default() -> Self {
        PlayerCtl { playing: AtomicBool::new(false), pos: AtomicU64::new(0), monitor: AtomicUsize::new(usize::MAX) }
    }
}

/// What to play.
#[derive(Clone)]
pub struct FilePlay {
    pub track: Arc<FileTrack>,
    pub ctl: Arc<PlayerCtl>,
}

struct Data {
    play: FilePlay,
    producer: rtrb::Producer<f32>,
}

pub struct Player {
    // Listener before stream: it must be dropped first.
    _listener: pw::stream::StreamListener<Data>,
    stream: pw::stream::StreamRc,
}

impl Player {
    pub fn stop(&self) {
        let _ = self.stream.disconnect();
    }
}

pub fn start(core: &pw::core::CoreRc, play: FilePlay, analysis_tx: &crossbeam_channel::Sender<AnalysisMsg>) -> Result<Player> {
    let start = play.ctl.pos.load(Ordering::Acquire).min(play.track.len());
    let (producer, consumer) = rtrb::RingBuffer::<f32>::new(RING_SAMPLES);
    let _ = analysis_tx.send(AnalysisMsg::NewStream {
        consumer,
        rate: Arc::new(AtomicU32::new(super::deep::RATE)),
        base: Default::default(),
        file: Some(FileStart { track: play.track.clone(), start }),
    });
    let mut props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Playback",
        *pw::keys::MEDIA_ROLE => "Music",
        *pw::keys::NODE_NAME => NODE_NAME,
        *pw::keys::NODE_DESCRIPTION => "Visualizer (file)",
        *pw::keys::APP_NAME => "Visualizer",
        *pw::keys::NODE_LATENCY => "512/48000",
    };
    // Testing: VISUALIZER_DEEP_TARGET also redirects file playback (e.g. to a null sink).
    if let Ok(t) = std::env::var("VISUALIZER_DEEP_TARGET") {
        props.insert(*pw::keys::TARGET_OBJECT, t);
    }
    let stream = pw::stream::StreamRc::new(core.clone(), NODE_NAME, props)?;
    let listener = stream
        .add_local_listener_with_user_data(Data { play, producer })
        .process(|stream, d| {
            // Audio path: no allocation, no locking.
            let Some(mut buffer) = stream.dequeue_buffer() else { return };
            let requested = buffer.requested() as usize;
            let datas = buffer.datas_mut();
            let Some(data) = datas.first_mut() else { return };
            let n = if let Some(slice) = data.data() {
                let max = slice.len() / 8;
                let n = if requested > 0 { requested.min(max) } else { max };
                let ctl = &d.play.ctl;
                let track = &d.play.track;
                let mut write = |i: usize, f: [f32; 2]| {
                    slice[8 * i..8 * i + 4].copy_from_slice(&f[0].to_le_bytes());
                    slice[8 * i + 4..8 * i + 8].copy_from_slice(&f[1].to_le_bytes());
                };
                if ctl.playing.load(Ordering::Acquire) {
                    let pos = ctl.pos.load(Ordering::Acquire);
                    let len = track.len();
                    let have = (len.saturating_sub(pos) as usize).min(n);
                    let monitor = ctl.monitor.load(Ordering::Relaxed);
                    for i in 0..n {
                        let f = pos + i as u64;
                        let out = if i >= have {
                            [0.0; 2]
                        } else if monitor != usize::MAX {
                            let v = track.stem(monitor, f);
                            [v, v]
                        } else {
                            track.audio[f as usize]
                        };
                        write(i, out);
                    }
                    // The analysis gets the mix (also while hearing a stem), like Deep mode.
                    let k = have.min(d.producer.slots() / 2);
                    if k > 0
                        && let Ok(chunk) = d.producer.write_chunk_uninit(k * 2)
                    {
                        let audio = &track.audio[pos as usize..pos as usize + k];
                        chunk.fill_from_iter(audio.iter().flat_map(|f| [f[0], f[1]]));
                    }
                    ctl.pos.store(pos + have as u64, Ordering::Release);
                    if pos + have as u64 >= len {
                        ctl.playing.store(false, Ordering::Release);
                    }
                } else {
                    for i in 0..n {
                        write(i, [0.0; 2]);
                    }
                }
                n
            } else {
                0
            };
            let chunk = data.chunk_mut();
            *chunk.offset_mut() = 0;
            *chunk.stride_mut() = 8;
            *chunk.size_mut() = (n * 8) as _;
        })
        .register()?;
    let pod = super::deep::format_pod()?;
    let mut params = [Pod::from_bytes(&pod).context("format pod")?];
    stream.connect(
        pw::spa::utils::Direction::Output,
        None,
        pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
        &mut params,
    )?;
    log::info!("file playback from {:.1} s", start as f64 / super::deep::RATE as f64);
    Ok(Player { _listener: listener, stream })
}
