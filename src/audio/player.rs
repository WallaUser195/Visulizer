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
    /// Playback speed (f32 bits; 1 = normal). Pitch stays the same.
    pub speed: AtomicU32,
}

impl Default for PlayerCtl {
    fn default() -> Self {
        PlayerCtl {
            playing: AtomicBool::new(false),
            pos: AtomicU64::new(0),
            monitor: AtomicUsize::new(usize::MAX),
            click: Default::default(),
            click_gain: AtomicU32::new(0),
            speed: AtomicU32::new(1.0f32.to_bits()),
        }
    }
}

/// The click track's sample at file position `f` (sum of clicks that started within CLICK_LEN
/// output frames). Clicks keep their length and pitch at any playback speed.
#[inline]
fn click_at(g: &crate::study::ClickGrid, first: usize, f: f64, speed: f64) -> f32 {
    let mut v = 0.0;
    for i in first..g.beats.len() {
        let b = g.beats[i] as f64;
        if b > f {
            break;
        }
        let d = (f - b) / speed;
        if d < CLICK_LEN as f64 {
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

/// Slowest / fastest playback speed.
pub const SPEED_RANGE: (f32, f32) = (0.25, 2.0);
/// Time stretch (WSOLA): grain length, step between output grains, how far to search for the
/// best-matching grain (frames), and the decimation used while searching.
const WS_LEN: usize = 2048;
const WS_HOP: usize = WS_LEN / 2;
const WS_SEEK: i64 = 512;
const WS_DECIM: usize = 4;
/// Output frames the stretcher can hold (more than any graph cycle asks for).
const WS_READY: usize = 1 << 15;

/// Pitch-preserving time stretch: overlapping windowed grains taken from the source at the
/// slowed (or sped-up) rate, each nudged to where it lines up best with the previous one.
/// All buffers are allocated up front (it runs in the audio callback).
struct Stretch {
    window: Vec<f32>,
    acc: Vec<[f32; 2]>,
    ready: Vec<[f32; 2]>,
    ready_len: usize,
    /// Source frame the next grain should come from.
    nominal: f64,
    /// Start of the previous grain.
    prev: i64,
    started: bool,
}

impl Stretch {
    fn new() -> Stretch {
        let window = (0..WS_LEN).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / WS_LEN as f32).cos()).collect();
        Stretch { window, acc: vec![[0.0; 2]; WS_LEN], ready: vec![[0.0; 2]; WS_READY], ready_len: 0, nominal: 0.0, prev: 0, started: false }
    }

    fn reset(&mut self) {
        self.started = false;
        self.ready_len = 0;
        self.acc.iter_mut().for_each(|a| *a = [0.0; 2]);
    }

    /// Make at least `n` output frames ready, reading the source from `pos` on.
    fn fill(&mut self, n: usize, speed: f64, pos: f64, src: &impl Fn(i64) -> [f32; 2]) {
        if !self.started {
            self.nominal = pos;
        }
        let mono = |f: i64| {
            let s = src(f);
            s[0] + s[1]
        };
        while self.ready_len < n.min(WS_READY - WS_HOP) {
            let target = self.nominal as i64;
            let a = if self.started {
                // Best match for the natural continuation of the previous grain.
                let nat = self.prev + WS_HOP as i64;
                let mut best = (f32::MIN, target);
                let mut c = target - WS_SEEK;
                while c <= target + WS_SEEK {
                    let mut sum = 0.0;
                    let mut k = 0;
                    while k < WS_HOP {
                        sum += mono(nat + k as i64) * mono(c + k as i64);
                        k += WS_DECIM * 2;
                    }
                    if sum > best.0 {
                        best = (sum, c);
                    }
                    c += WS_DECIM as i64;
                }
                best.1
            } else {
                target
            };
            for i in 0..WS_LEN {
                let s = src(a + i as i64);
                let w = self.window[i];
                self.acc[i][0] += s[0] * w;
                self.acc[i][1] += s[1] * w;
            }
            self.ready[self.ready_len..self.ready_len + WS_HOP].copy_from_slice(&self.acc[..WS_HOP]);
            self.ready_len += WS_HOP;
            self.acc.copy_within(WS_HOP.., 0);
            self.acc[WS_LEN - WS_HOP..].iter_mut().for_each(|a| *a = [0.0; 2]);
            self.prev = a;
            self.nominal += speed * WS_HOP as f64;
            self.started = true;
        }
    }

    fn consume(&mut self, n: usize) {
        let n = n.min(self.ready_len);
        self.ready.copy_within(n..self.ready_len, 0);
        self.ready_len -= n;
    }
}

struct Data {
    play: FilePlay,
    producer: rtrb::Producer<f32>,
    /// Playback position (file frames, fractional at other speeds).
    pos: f64,
    stretch: Stretch,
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
        .add_local_listener_with_user_data(Data { play, producer, pos: start as f64, stretch: Stretch::new() })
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
                    let speed = f32::from_bits(ctl.speed.load(Ordering::Relaxed)).clamp(SPEED_RANGE.0, SPEED_RANGE.1) as f64;
                    let normal = (speed - 1.0).abs() < 1e-3;
                    let p0 = d.pos;
                    let len = track.len();
                    let monitor = ctl.monitor.load(Ordering::Relaxed);
                    let src = |f: i64| -> [f32; 2] {
                        if f < 0 || f as u64 >= len {
                            [0.0; 2]
                        } else if monitor != usize::MAX {
                            let v = track.stem(monitor, f as u64);
                            [v, v]
                        } else {
                            track.audio[f as usize]
                        }
                    };
                    if normal {
                        d.stretch.reset();
                    } else {
                        d.stretch.fill(n, speed, p0, &src);
                    }
                    let click = ctl.click.load();
                    let gain = f32::from_bits(ctl.click_gain.load(Ordering::Relaxed));
                    let first = click.as_ref().map_or(0, |g| g.beats.partition_point(|&b| b as f64 + CLICK_LEN as f64 * speed <= p0));
                    for i in 0..n {
                        let f = p0 + speed * i as f64;
                        let mut out = if f >= len as f64 {
                            [0.0; 2]
                        } else if normal {
                            src(f as i64)
                        } else {
                            d.stretch.ready.get(i).copied().unwrap_or_default()
                        };
                        if let Some(g) = click.as_ref()
                            && gain > 0.0
                        {
                            let c = gain * click_at(g, first, f, speed);
                            out = [out[0] + c, out[1] + c];
                        }
                        write(i, out);
                    }
                    if !normal {
                        d.stretch.consume(n);
                    }
                    let p1 = (p0 + speed * n as f64).min(len as f64);
                    // The analysis gets the mix of the stretch of song just played (also while
                    // hearing a stem), labelled by file position, like Deep mode.
                    let (a, b) = (p0 as usize, (p1 as usize).min(track.audio.len()));
                    let k = b.saturating_sub(a).min(d.producer.slots() / 2);
                    if k > 0
                        && let Ok(chunk) = d.producer.write_chunk_uninit(k * 2)
                    {
                        chunk.fill_from_iter(track.audio[a..a + k].iter().flat_map(|f| [f[0], f[1]]));
                    }
                    let p1 = if k < b.saturating_sub(a) { (a + k) as f64 } else { p1 };
                    d.pos = p1;
                    ctl.pos.store(p1 as u64, Ordering::Release);
                    if p1 >= len as f64 {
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
