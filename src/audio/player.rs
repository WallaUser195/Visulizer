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
/// Click track: length (frames), decay time constant (s), pitch of beat 1 and other beats (Hz).
const CLICK_LEN: u64 = 1440;
const CLICK_DECAY: f32 = 0.008;
const CLICK_HZ: [f32; 2] = [1000.0, 1600.0];

/// Shared between the UI and the playback callback (atomics only: the callback never locks).
pub struct PlayerCtl {
    pub playing: AtomicBool,
    /// File frame of the next frame to play.
    pub pos: AtomicU64,
    /// Stem to hear instead of the mix (`usize::MAX` = the mix).
    pub monitor: AtomicUsize,
    /// Study mode: click on these beats (None = no click). Swapped without locking.
    pub click: arc_swap::ArcSwapOption<crate::study::ClickGrid>,
    /// Click volume (f32 bits).
    pub click_gain: AtomicU32,
}

impl Default for PlayerCtl {
    fn default() -> Self {
        PlayerCtl {
            playing: AtomicBool::new(false),
            pos: AtomicU64::new(0),
            monitor: AtomicUsize::new(usize::MAX),
            click: Default::default(),
            click_gain: AtomicU32::new(0),
        }
    }
}

/// The click track's sample at frame `f` (sum of clicks that started within CLICK_LEN).
#[inline]
fn click_at(g: &crate::study::ClickGrid, first: usize, f: u64) -> f32 {
    let mut v = 0.0;
    for i in first..g.beats.len() {
        let b = g.beats[i];
        if b > f {
            break;
        }
        let d = f - b;
        if d < CLICK_LEN {
            let t = d as f32 / super::deep::RATE as f32;
            let hz = CLICK_HZ[g.downbeat[i] as usize];
            v += (std::f32::consts::TAU * hz * t).sin() * (-t / CLICK_DECAY).exp();
        }
    }
    v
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
                    let click = ctl.click.load();
                    let gain = f32::from_bits(ctl.click_gain.load(Ordering::Relaxed));
                    let first = click.as_ref().map_or(0, |g| g.beats.partition_point(|&b| b + CLICK_LEN <= pos));
                    for i in 0..n {
                        let f = pos + i as u64;
                        let mut out = if i >= have {
                            [0.0; 2]
                        } else if monitor != usize::MAX {
                            let v = track.stem(monitor, f);
                            [v, v]
                        } else {
                            track.audio[f as usize]
                        };
                        if let Some(g) = click.as_ref()
                            && gain > 0.0
                        {
                            let c = gain * click_at(g, first, f);
                            out = [out[0] + c, out[1] + c];
                        }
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
