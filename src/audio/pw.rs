//! The PipeWire thread: registry watching, target selection, and the capture stream.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context as _, Result};
use parking_lot::Mutex;
use pipewire as pw;
use pw::spa;
use pw::spa::param::format::{MediaSubtype, MediaType};
use pw::spa::param::format_utils;
use pw::spa::pod::Pod;
use pw::types::ObjectType;

use super::deep::{self, Deep};
use super::{AudioShared, Command, NodeClass, NodeInfo, SourceSel, StreamStatus};
use crate::analysis::AnalysisMsg;

/// Our own capture node's name, so we can hide it from the source list.
const OUR_NODE_NAME: &str = "visualizer-capture";
/// Ring capacity in f32 samples (interleaved stereo). About 1.3 s at 48 kHz.
const RING_SAMPLES: usize = 1 << 17;

#[derive(Clone, Debug, PartialEq)]
struct Target {
    /// `object.serial` to link to; `None` follows the default output.
    serial: Option<u64>,
    capture_sink: bool,
    label: String,
}

struct Active {
    target: Target,
    // Field order matters: the listener must be dropped before the stream.
    _listener: pw::stream::StreamListener<StreamData>,
    stream: pw::stream::StreamRc,
}

struct StreamData {
    producer: rtrb::Producer<f32>,
    channels: usize,
    rate: Arc<AtomicU32>,
    shared: Arc<Mutex<AudioShared>>,
    label: String,
}

struct State {
    core: pw::core::CoreRc,
    selection: SourceSel,
    nodes: BTreeMap<u32, NodeInfo>,
    active: Option<Active>,
    shared: Arc<Mutex<AudioShared>>,
    analysis_tx: crossbeam_channel::Sender<AnalysisMsg>,
    repaint: Box<dyn Fn()>,
    /// PipeWire's "default" metadata: used to move streams (like pavucontrol does).
    metadata: Option<pw::metadata::Metadata>,
    deep: Option<Deep>,
}

pub(super) fn run(
    rx: pw::channel::Receiver<Command>,
    shared: Arc<Mutex<AudioShared>>,
    analysis_tx: crossbeam_channel::Sender<AnalysisMsg>,
    initial: SourceSel,
    repaint: Box<dyn Fn() + Send>,
) -> Result<()> {
    pw::init();
    let mainloop = pw::main_loop::MainLoopRc::new(None).context("create main loop")?;
    let context = pw::context::ContextRc::new(&mainloop, None).context("create context")?;
    let core = context.connect_rc(None).context("connect to PipeWire (is it running?)")?;
    let registry = core.get_registry_rc().context("get registry")?;

    let state = Rc::new(RefCell::new(State {
        core,
        selection: initial,
        nodes: BTreeMap::new(),
        active: None,
        shared,
        analysis_tx,
        repaint,
        metadata: None,
        deep: None,
    }));
    state.borrow_mut().reconcile();

    let _registry_listener = registry
        .add_listener_local()
        .global({
            let state = state.clone();
            let registry = registry.clone();
            move |g| {
                let Some(props) = g.props else { return };
                if g.type_ == ObjectType::Metadata && props.get("metadata.name") == Some("default") {
                    match registry.bind::<pw::metadata::Metadata, _>(g) {
                        Ok(m) => state.borrow_mut().metadata = Some(m),
                        Err(e) => log::warn!("cannot bind default metadata: {e}"),
                    }
                    return;
                }
                if g.type_ != ObjectType::Node {
                    return;
                }
                if props.get("node.name") == Some(deep::SINK_NAME) {
                    let serial = props.get("object.serial").and_then(|s| s.parse().ok());
                    let mut st = state.borrow_mut();
                    if let Some(d) = st.deep.as_mut() {
                        d.sink_serial = serial;
                    }
                    st.reconcile();
                    return;
                }
                if let Some(info) = parse_node(g.id, props) {
                    state.borrow_mut().add_node(info);
                }
            }
        })
        .global_remove({
            let state = state.clone();
            move |id| state.borrow_mut().remove_node(id)
        })
        .register();

    let _commands = rx.attach(mainloop.loop_(), {
        let state = state.clone();
        let ml = mainloop.clone();
        move |cmd| match cmd {
            Command::Select(sel) => state.borrow_mut().select(sel),
            Command::Deep(delay) => state.borrow_mut().set_deep(delay),
            Command::Quit => ml.quit(),
        }
    });

    mainloop.run();
    state.borrow_mut().set_deep(None);
    state.borrow_mut().disconnect();
    Ok(())
}

fn parse_node(id: u32, props: &spa::utils::dict::DictRef) -> Option<NodeInfo> {
    let class = match props.get("media.class")? {
        "Stream/Output/Audio" => NodeClass::AppOutput,
        "Audio/Sink" => NodeClass::Sink,
        "Audio/Source" | "Audio/Duplex" | "Audio/Source/Virtual" => NodeClass::Source,
        _ => return None,
    };
    let node_name = props.get("node.name").unwrap_or_default().to_string();
    if [OUR_NODE_NAME, deep::SINK_NAME, deep::OUT_NAME].contains(&node_name.as_str()) {
        return None;
    }
    Some(NodeInfo {
        id,
        serial: props.get("object.serial")?.parse().ok()?,
        class,
        node_name,
        app_name: props.get("application.name").filter(|s| !s.is_empty()).map(String::from),
        binary: props.get("application.process.binary").map(String::from),
        description: props
            .get("node.description")
            .or_else(|| props.get("node.nick"))
            .filter(|s| !s.is_empty())
            .map(String::from),
    })
}

impl State {
    fn publish_nodes(&self) {
        self.shared.lock().nodes = self.nodes.clone();
        (self.repaint)();
    }

    fn set_status(&self, s: StreamStatus) {
        self.shared.lock().status = s;
        (self.repaint)();
    }

    fn add_node(&mut self, info: NodeInfo) {
        self.nodes.insert(info.id, info);
        self.publish_nodes();
        self.reconcile();
    }

    fn remove_node(&mut self, id: u32) {
        let Some(gone) = self.nodes.remove(&id) else { return };
        self.publish_nodes();
        // If our target vanished, drop the stream so reconcile can pick a replacement.
        if self.active.as_ref().is_some_and(|a| a.target.serial == Some(gone.serial)) {
            self.disconnect();
        }
        self.reconcile();
    }

    fn select(&mut self, sel: SourceSel) {
        if sel != self.selection {
            self.selection = sel;
            self.reconcile();
        }
    }

    fn desired(&self) -> std::result::Result<Target, String> {
        match &self.selection {
            SourceSel::DefaultOutput => Ok(Target { serial: None, capture_sink: true, label: "Default output".into() }),
            SourceSel::App { name } => self
                .nodes
                .values()
                .filter(|n| n.matches_app(name))
                .max_by_key(|n| n.serial) // newest stream wins
                .map(|n| Target { serial: Some(n.serial), capture_sink: false, label: n.label() })
                .ok_or_else(|| name.clone()),
            SourceSel::Device { name } => self
                .nodes
                .values()
                .find(|n| n.class != NodeClass::AppOutput && &n.node_name == name)
                .map(|n| Target { serial: Some(n.serial), capture_sink: n.class == NodeClass::Sink, label: n.label() })
                .ok_or_else(|| name.clone()),
        }
    }

    fn set_deep(&mut self, delay: Option<f32>) {
        match delay {
            Some(d) if self.deep.is_none() => {
                // Analysis now comes from our sink, not the tap.
                self.disconnect();
                match deep::start(&self.core, d, &self.analysis_tx) {
                    Ok(deep) => self.deep = Some(deep),
                    Err(e) => self.set_status(StreamStatus::Error(format!("Deep mode: {e:#}"))),
                }
            }
            None => {
                if let Some(mut d) = self.deep.take() {
                    // Hand the moved streams back to the default output, then remove our nodes.
                    if let Some(md) = &self.metadata {
                        for id in &d.moved {
                            md.set_property(*id, "target.object", None, None);
                        }
                    }
                    d.stop();
                    log::info!("deep mode off");
                }
            }
            _ => {}
        }
        {
            let mut s = self.shared.lock();
            s.deep_delay = self.deep.as_ref().map(|d| d.delay_secs);
            if self.deep.is_some() {
                s.rate = deep::RATE;
                s.channels = 2;
            }
        }
        self.reconcile();
    }

    /// Deep mode: keep the selected app's streams pointed at our sink.
    fn reconcile_deep(&mut self) {
        let Some(deep) = self.deep.as_mut() else { return };
        let label = match &self.selection {
            SourceSel::App { name } => name.clone(),
            _ => "source".into(),
        };
        let (Some(serial), Some(md)) = (deep.sink_serial, &self.metadata) else {
            self.shared.lock().status = StreamStatus::Connecting(label);
            return;
        };
        let targets: Vec<u32> = match &self.selection {
            SourceSel::App { name } => self.nodes.values().filter(|n| n.matches_app(name)).map(|n| n.id).collect(),
            _ => vec![],
        };
        for id in &targets {
            if !deep.moved.contains(id) {
                md.set_property(*id, "target.object", Some("Spa:Id"), Some(&serial.to_string()));
                deep.moved.push(*id);
                log::info!("deep mode: moved node {id} onto the delay sink");
            }
        }
        deep.moved.retain(|id| self.nodes.contains_key(id));
        let status = if targets.is_empty() { StreamStatus::Waiting(label) } else { StreamStatus::Streaming(format!("{label} (Deep)")) };
        self.shared.lock().status = status;
        (self.repaint)();
    }

    fn reconcile(&mut self) {
        if self.deep.is_some() {
            self.reconcile_deep();
            return;
        }
        match self.desired() {
            Err(waiting_for) => {
                self.disconnect();
                self.set_status(StreamStatus::Waiting(waiting_for));
            }
            Ok(target) => {
                if self.active.as_ref().is_some_and(|a| a.target == target) {
                    return;
                }
                self.disconnect();
                self.set_status(StreamStatus::Connecting(target.label.clone()));
                match self.connect(target) {
                    Ok(active) => self.active = Some(active),
                    Err(e) => self.set_status(StreamStatus::Error(format!("{e:#}"))),
                }
            }
        }
    }

    fn disconnect(&mut self) {
        if let Some(a) = self.active.take() {
            let _ = a.stream.disconnect();
        }
    }

    fn connect(&self, target: Target) -> Result<Active> {
        let mut props = pw::properties::properties! {
            *pw::keys::MEDIA_TYPE => "Audio",
            *pw::keys::MEDIA_CATEGORY => "Capture",
            *pw::keys::MEDIA_ROLE => "Music",
            *pw::keys::NODE_NAME => OUR_NODE_NAME,
            *pw::keys::NODE_DESCRIPTION => "Visualizer",
            *pw::keys::APP_NAME => "Visualizer",
            // Small quantum for low visual latency; PipeWire may still pick a larger one.
            *pw::keys::NODE_LATENCY => "256/48000",
        };
        if target.capture_sink {
            props.insert(*pw::keys::STREAM_CAPTURE_SINK, "true");
        }
        if let Some(serial) = target.serial {
            props.insert(*pw::keys::TARGET_OBJECT, serial.to_string());
            // We handle re-targeting ourselves; don't let the session manager move us elsewhere.
            props.insert(*pw::keys::NODE_DONT_RECONNECT, "true");
        }

        let stream = pw::stream::StreamRc::new(self.core.clone(), "visualizer-capture", props)?;
        let (producer, consumer) = rtrb::RingBuffer::<f32>::new(RING_SAMPLES);
        let rate = Arc::new(AtomicU32::new(0));
        let _ = self.analysis_tx.send(AnalysisMsg::NewStream { consumer, rate: rate.clone() });

        let data = StreamData { producer, channels: 2, rate, shared: self.shared.clone(), label: target.label.clone() };
        let listener = stream
            .add_local_listener_with_user_data(data)
            .state_changed(|_, d, _old, new| {
                let status = match new {
                    pw::stream::StreamState::Streaming => StreamStatus::Streaming(d.label.clone()),
                    pw::stream::StreamState::Paused => StreamStatus::Paused(d.label.clone()),
                    pw::stream::StreamState::Connecting => StreamStatus::Connecting(d.label.clone()),
                    pw::stream::StreamState::Error(e) => StreamStatus::Error(e),
                    pw::stream::StreamState::Unconnected => return,
                };
                d.shared.lock().status = status;
            })
            .param_changed(|_, d, id, param| {
                let Some(param) = param else { return };
                if id != spa::param::ParamType::Format.as_raw() {
                    return;
                }
                let Ok((MediaType::Audio, MediaSubtype::Raw)) = format_utils::parse_format(param) else { return };
                let mut info = spa::param::audio::AudioInfoRaw::new();
                if info.parse(param).is_err() {
                    return;
                }
                d.channels = info.channels().max(1) as usize;
                d.rate.store(info.rate(), Ordering::Release);
                let mut s = d.shared.lock();
                s.rate = info.rate();
                s.channels = info.channels();
            })
            .process(|stream, d| {
                // Audio path: no allocation, no locking.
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
                let ch = d.channels;
                let frames = bytes.len() / (4 * ch);
                let n = frames.min(d.producer.slots() / 2);
                if n == 0 {
                    return;
                }
                let sample = |i: usize| f32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]);
                if let Ok(chunk) = d.producer.write_chunk_uninit(n * 2) {
                    chunk.fill_from_iter((0..n).flat_map(|f| {
                        let l = sample(f * ch);
                        let r = if ch > 1 { sample(f * ch + 1) } else { l };
                        [l, r]
                    }));
                }
            })
            .register()?;

        // Ask for f32 and leave rate and channels open, so we get the graph's native format.
        let mut audio_info = spa::param::audio::AudioInfoRaw::new();
        audio_info.set_format(spa::param::audio::AudioFormat::F32LE);
        let obj = spa::pod::Object {
            type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
            id: spa::param::ParamType::EnumFormat.as_raw(),
            properties: audio_info.into(),
        };
        let values: Vec<u8> =
            spa::pod::serialize::PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &spa::pod::Value::Object(obj))
                .map_err(|e| anyhow::anyhow!("serialize format pod: {e:?}"))?
                .0
                .into_inner();
        let mut params = [Pod::from_bytes(&values).context("format pod")?];

        stream.connect(
            spa::utils::Direction::Input,
            None,
            pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
            &mut params,
        )?;
        log::info!("capturing from {:?}", target);
        Ok(Active { target, _listener: listener, stream })
    }
}
