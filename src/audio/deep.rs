//! Deep mode routing. The app becomes a virtual sink ("Visualizer (Deep mode)"); Spotify is
//! moved onto it. Audio entering the sink goes to analysis immediately, and to the speakers
//! through a fixed delay, so heavy analysis (stem separation, models) can look a few seconds
//! "ahead" of what you hear and still be on time.
//!
//! The same routing also runs with no delay while Deep mode is off, when the app is excluded
//! in Easy Effects: Easy Effects then can't take it, so the visualizer passes it on to Easy
//! Effects itself (Spotify → visualizer → Easy Effects → output).
//!
//! The delay line only plays when it holds a full delay's worth of audio. When the source
//! pauses, playback pauses with it and the held audio continues on resume, so the delay never
//! drifts.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::analysis::AnalysisShared;

use anyhow::{Context as _, Result};
use pipewire as pw;
use pw::spa;
use pw::spa::pod::Pod;

use crate::analysis::AnalysisMsg;

pub const SINK_NAME: &str = "visualizer_deep";
pub const OUT_NAME: &str = "visualizer_deep_out";
/// Fixed graph format for Deep mode, so the delay is exact.
pub const RATE: u32 = 48_000;
const RING_SAMPLES: usize = 1 << 17;
/// Smallest delay (frames): one generous graph cycle, so pass-through never starves.
const MIN_DELAY: usize = 1024;

struct DelayLine {
    /// (frame, its sequence number since the stream started)
    buf: VecDeque<([f32; 2], u64)>,
    delay: usize,
    next_seq: u64,
}

impl DelayLine {
    fn push(&mut self, f: [f32; 2]) {
        // If playback stalls entirely, don't grow without bound.
        if self.buf.len() > self.delay + RATE as usize * 10 {
            self.buf.pop_front();
        }
        self.buf.push_back((f, self.next_seq));
        self.next_seq += 1;
    }

    /// Fill `n` frames of output. Plays only while a full delay is buffered (otherwise
    /// silence, without consuming), which keeps the delay constant across pauses.
    /// Returns the sequence number of the first frame played, if any were.
    fn pull(&mut self, n: usize, mut write: impl FnMut(usize, [f32; 2])) -> Option<u64> {
        if self.buf.len() >= self.delay + n {
            let first = self.buf.front().map(|f| f.1);
            for i in 0..n {
                write(i, self.buf.pop_front().map_or([0.0; 2], |f| f.0));
            }
            first
        } else {
            for i in 0..n {
                write(i, [0.0; 2]);
            }
            None
        }
    }
}

struct SinkData {
    line: Rc<RefCell<DelayLine>>,
    producer: rtrb::Producer<f32>,
}

struct OutData {
    line: Rc<RefCell<DelayLine>>,
    /// Play this stem instead of the mix (debug listening), if set.
    monitor: Rc<Cell<Option<usize>>>,
    /// Analysis frame index of sequence number 0.
    base: Arc<AtomicU64>,
    analysis: Arc<Mutex<AnalysisShared>>,
    scratch: Vec<[f32; 2]>,
    /// Fill level for the UI's loading bar, per mille (1000 = playing).
    fill: Arc<AtomicU32>,
}

pub struct Deep {
    line: Rc<RefCell<DelayLine>>,
    monitor: Rc<Cell<Option<usize>>>,
    // Listeners before streams: they must be dropped first.
    _sink_listener: pw::stream::StreamListener<SinkData>,
    sink: pw::stream::StreamRc,
    _out_listener: pw::stream::StreamListener<OutData>,
    out: pw::stream::StreamRc,
    /// Our sink's `object.serial`, once it shows up in the registry.
    pub sink_serial: Option<u64>,
    /// Stream nodes we redirected onto the sink (to restore later).
    pub moved: Vec<u32>,
    /// Streams we pointed back at our sink once after something else moved them (WirePlumber
    /// restoring a stream's old target can race our first move). A second move is a conflict.
    pub reasserted: Vec<u32>,
    /// Set when another program moved a stream back off our sink.
    pub conflict: Option<String>,
    pub delay_secs: f32,
}

impl Deep {
    /// Change the delay. Shortening it drops the backlog (jumps toward live); lengthening it
    /// pauses output until enough audio has built up.
    pub fn set_delay(&mut self, secs: f32) {
        let frames = ((secs * RATE as f32) as usize).max(MIN_DELAY);
        let mut line = self.line.borrow_mut();
        line.delay = frames;
        let excess = line.buf.len().saturating_sub(frames);
        line.buf.drain(..excess);
        self.delay_secs = secs;
    }

    /// Hear one separated stem instead of the mix (`None` = the mix).
    pub fn set_monitor(&mut self, stem: Option<usize>) {
        self.monitor.set(stem);
    }

    pub fn stop(&mut self) {
        let _ = self.out.disconnect();
        let _ = self.sink.disconnect();
    }
}

pub(super) fn format_pod() -> Result<Vec<u8>> {
    let mut info = spa::param::audio::AudioInfoRaw::new();
    info.set_format(spa::param::audio::AudioFormat::F32LE);
    info.set_rate(RATE);
    info.set_channels(2);
    let mut pos = [0u32; spa::sys::SPA_AUDIO_MAX_CHANNELS as usize];
    pos[0] = spa::sys::SPA_AUDIO_CHANNEL_FL;
    pos[1] = spa::sys::SPA_AUDIO_CHANNEL_FR;
    info.set_position(pos);
    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: spa::param::ParamType::EnumFormat.as_raw(),
        properties: info.into(),
    };
    Ok(spa::pod::serialize::PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
        .map_err(|e| anyhow::anyhow!("serialize format pod: {e:?}"))?
        .0
        .into_inner())
}

/// `out_target`: where the delayed audio goes (e.g. EasyEffects' sink, so effects still apply);
/// `None` = the default output.
pub fn start(
    core: &pw::core::CoreRc,
    delay_secs: f32,
    analysis_tx: &crossbeam_channel::Sender<AnalysisMsg>,
    out_target: Option<String>,
    analysis: Arc<Mutex<AnalysisShared>>,
    fill: Arc<AtomicU32>,
) -> Result<Deep> {
    fill.store(0, Ordering::Relaxed);
    let line = Rc::new(RefCell::new(DelayLine { buf: VecDeque::new(), delay: ((delay_secs * RATE as f32) as usize).max(MIN_DELAY), next_seq: 0 }));
    let monitor = Rc::new(Cell::new(None));
    let base = Arc::new(AtomicU64::new(u64::MAX));
    let group = "visualizer-deep";

    // ---- Virtual sink: apps play into this ----
    let sink_props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CLASS => "Audio/Sink",
        *pw::keys::NODE_NAME => SINK_NAME,
        *pw::keys::NODE_DESCRIPTION => "Visualizer",
        *pw::keys::NODE_GROUP => group,
        *pw::keys::AUDIO_CHANNELS => "2",
        "audio.position" => "FL,FR",
    };
    let sink = pw::stream::StreamRc::new(core.clone(), SINK_NAME, sink_props)?;
    let (producer, consumer) = rtrb::RingBuffer::<f32>::new(RING_SAMPLES);
    let _ = analysis_tx.send(AnalysisMsg::NewStream { consumer, rate: Arc::new(AtomicU32::new(RATE)), base: base.clone(), file: None });
    let sink_listener = sink
        .add_local_listener_with_user_data(SinkData { line: line.clone(), producer })
        .process(|stream, d| {
            let Some(mut buffer) = stream.dequeue_buffer() else { return };
            let datas = buffer.datas_mut();
            let Some(data) = datas.first_mut() else { return };
            let (offset, size) = {
                let c = data.chunk();
                (c.offset() as usize, c.size() as usize)
            };
            let Some(bytes) = data.data() else { return };
            let end = (offset + size).min(bytes.len());
            let bytes = &bytes[offset.min(end)..end];
            let s = |i: usize| f32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]);
            let frames = bytes.len() / 8;
            let mut line = d.line.borrow_mut();
            for f in 0..frames {
                line.push([s(2 * f), s(2 * f + 1)]);
            }
            let n = frames.min(d.producer.slots() / 2);
            if n > 0
                && let Ok(chunk) = d.producer.write_chunk_uninit(n * 2)
            {
                chunk.fill_from_iter((0..n).flat_map(|f| [s(2 * f), s(2 * f + 1)]));
            }
        })
        .register()?;

    // ---- Delayed playback to the normal output ----
    let out_props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Playback",
        *pw::keys::MEDIA_ROLE => "Music",
        *pw::keys::NODE_NAME => OUT_NAME,
        *pw::keys::NODE_DESCRIPTION => "Visualizer (output)",
        *pw::keys::APP_NAME => "Visualizer",
        *pw::keys::NODE_GROUP => group,
    };
    let mut out_props = out_props;
    // VISUALIZER_DEEP_TARGET (testing) overrides where the delayed audio goes.
    if let Some(t) = std::env::var("VISUALIZER_DEEP_TARGET").ok().or(out_target) {
        out_props.insert(*pw::keys::TARGET_OBJECT, t);
    }
    let out = pw::stream::StreamRc::new(core.clone(), OUT_NAME, out_props)?;
    let out_listener = out
        .add_local_listener_with_user_data(OutData { line: line.clone(), monitor: monitor.clone(), base, analysis, scratch: Vec::new(), fill })
        .process(|stream, d| {
            let Some(mut buffer) = stream.dequeue_buffer() else { return };
            let requested = buffer.requested() as usize;
            let datas = buffer.datas_mut();
            let Some(data) = datas.first_mut() else { return };
            let n = if let Some(slice) = data.data() {
                let max = slice.len() / 8;
                let n = if requested > 0 { requested.min(max) } else { max };
                let first = d.line.borrow_mut().pull(n, |i, f| {
                    slice[8 * i..8 * i + 4].copy_from_slice(&f[0].to_le_bytes());
                    slice[8 * i + 4..8 * i + 8].copy_from_slice(&f[1].to_le_bytes());
                });
                let fill = if first.is_some() {
                    1000
                } else {
                    let line = d.line.borrow();
                    (line.buf.len() as f32 / (line.delay + n) as f32 * 999.0) as u32
                };
                d.fill.store(fill, Ordering::Relaxed);
                // Debug listening: replace the mix with one stem, sample-aligned via the
                // analysis frame index. Falls back to the mix where the stem isn't ready.
                let base = d.base.load(Ordering::Acquire);
                if let (Some(stem), Some(seq)) = (d.monitor.get(), first)
                    && base != u64::MAX
                {
                    let from = base + seq;
                    let a = d.analysis.lock();
                    if a.deep.covers(from) && a.deep.covers(from + n as u64 - 1) {
                        d.scratch.clear();
                        a.deep.copy_stem(stem, from, from + n as u64, &mut d.scratch);
                        drop(a);
                        for (i, f) in d.scratch.iter().enumerate() {
                            slice[8 * i..8 * i + 4].copy_from_slice(&f[0].to_le_bytes());
                            slice[8 * i + 4..8 * i + 8].copy_from_slice(&f[1].to_le_bytes());
                        }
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

    let pod = format_pod()?;
    let mut params = [Pod::from_bytes(&pod).context("format pod")?];
    sink.connect(spa::utils::Direction::Input, None, pw::stream::StreamFlags::MAP_BUFFERS, &mut params)?;
    let mut params = [Pod::from_bytes(&pod).context("format pod")?];
    out.connect(
        spa::utils::Direction::Output,
        None,
        pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
        &mut params,
    )?;
    log::info!("routing through the visualizer: {delay_secs} s delay");
    Ok(Deep { line, monitor, _sink_listener: sink_listener, sink, _out_listener: out_listener, out, sink_serial: None, moved: Vec::new(), reasserted: Vec::new(), conflict: None, delay_secs })
}
