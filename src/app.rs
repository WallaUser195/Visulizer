use std::collections::BTreeMap;

use egui::{Color32, RichText, Stroke};

use crate::analysis::Analysis;
use crate::audio::{AudioHandle, NodeClass, NodeInfo, SourceSel, StreamStatus};
use crate::config::{self, Config};
use crate::layout::{Axis, Layout, LayoutUi, Module, Node};
use crate::presets::{self, Preset, Presets};
use crate::theme::ThemeManager;
use crate::views::{KINDS, View, ViewCtx, waveform};

pub struct VizApp {
    config: Config,
    layout: Layout,
    layout_ui: LayoutUi,
    themes: ThemeManager,
    presets: Presets,
    /// Serialized layout of the active preset when it was loaded or saved ("modified" marker).
    preset_baseline: Option<String>,
    preset_modified: bool,
    new_preset_name: String,
    preset_with_theme: bool,
    audio: AudioHandle,
    nowplaying: crate::nowplaying::Watcher,
    /// Deep mode's model worker while Deep mode is on.
    worker: Option<crate::ml::Worker>,
    /// Deep mode is on; the preset to go back to when it's turned off.
    deep: Option<Option<String>>,
    deep_error: Option<String>,
    /// Stem being listened to instead of the mix (last value sent to the audio routing).
    monitor: Option<usize>,
    analysis: Analysis,
    saved: (String, String),
    last_save_check: f64,
}

/// Which MPRIS player to follow for a source: the app itself, or Spotify otherwise.
fn mpris_hint(source: &SourceSel) -> String {
    match source {
        SourceSel::App { name } => name.to_lowercase(),
        _ => "spotify".into(),
    }
}

fn default_layout() -> Layout {
    Layout {
        root: Some(Node::Split {
            axis: Axis::Row,
            frac: 0.84,
            a: Box::new(Node::Leaf(Module { id: 1, view: View::Waveform(Default::default()) })),
            b: Box::new(Node::Leaf(Module { id: 2, view: View::Meter(Default::default()) })),
        }),
        floating: vec![],
    }
}

fn default_presets() -> Vec<(&'static str, Preset)> {
    let mut minimal = waveform::Waveform::default();
    minimal.layout = waveform::Layout::Mid;
    let leaf = |id, view| Box::new(Node::Leaf(Module { id, view }));
    let split = |axis, frac, a, b| Box::new(Node::Split { axis, frac, a, b });
    let studio = split(
        Axis::Row,
        0.55,
        split(Axis::Column, 0.5, leaf(1, View::Spectrum(Default::default())), leaf(2, View::Spectrogram(Default::default()))),
        split(
            Axis::Row,
            0.55,
            split(Axis::Column, 0.5, leaf(3, View::Scope(Default::default())), leaf(4, View::Vectorscope(Default::default()))),
            split(Axis::Column, 0.4, leaf(5, View::Vu(Default::default())), leaf(6, View::Loudness(Default::default()))),
        ),
    );
    // Every view, for checking that everything works.
    let column3 = |a, b, c| split(Axis::Column, 0.333, a, split(Axis::Column, 0.5, b, c));
    let column4 = |a, b, c, d| split(Axis::Column, 0.5, split(Axis::Column, 0.5, a, b), split(Axis::Column, 0.5, c, d));
    let debug = split(
        Axis::Row,
        0.5,
        split(
            Axis::Row,
            0.5,
            column3(
                leaf(1, View::Waveform(Default::default())),
                leaf(2, View::Spectrum(Default::default())),
                leaf(3, View::Spectrogram(Default::default())),
            ),
            column3(
                leaf(4, View::Scope(Default::default())),
                leaf(5, View::Vectorscope(Default::default())),
                leaf(6, View::Piano(Default::default())),
            ),
        ),
        split(
            Axis::Row,
            0.5,
            column3(
                leaf(7, View::Meter(Default::default())),
                leaf(8, View::Vu(Default::default())),
                leaf(9, View::Loudness(Default::default())),
            ),
            column4(
                leaf(10, View::Chroma(Default::default())),
                leaf(11, View::Pitch(Default::default())),
                leaf(12, View::Beat(Default::default())),
                leaf(13, View::Drums(Default::default())),
            ),
        ),
    );
    // The musical views together, piano along the bottom.
    let musical = split(
        Axis::Column,
        0.74,
        split(
            Axis::Row,
            0.5,
            split(Axis::Column, 0.55, leaf(1, View::Spectrogram(Default::default())), leaf(2, View::Pitch(Default::default()))),
            split(
                Axis::Row,
                0.5,
                split(Axis::Column, 0.55, leaf(3, View::Chroma(Default::default())), leaf(4, View::Beat(Default::default()))),
                leaf(5, View::Drums(Default::default())),
            ),
        ),
        leaf(6, View::Piano(Default::default())),
    );
    // Deep mode: model-powered views, piano roll along the bottom.
    let deep = split(
        Axis::Column,
        0.62,
        split(
            Axis::Row,
            0.32,
            leaf(1, View::Stems(Default::default())),
            split(
                Axis::Row,
                0.55,
                leaf(2, View::Pitch(Default::default())),
                split(Axis::Column, 0.45, leaf(3, View::Beat(Default::default())), leaf(4, View::Drums(Default::default()))),
            ),
        ),
        leaf(5, View::Piano(Default::default())),
    );
    vec![
        ("Main", Preset { layout: default_layout(), theme: None }),
        ("Minimal", Preset { layout: Layout::single(View::Waveform(minimal)), theme: None }),
        ("Studio", Preset { layout: Layout { root: Some(*studio), floating: vec![] }, theme: None }),
        ("Debug", Preset { layout: Layout { root: Some(*debug), floating: vec![] }, theme: None }),
        ("Musical", Preset { layout: Layout { root: Some(*musical), floating: vec![] }, theme: None }),
        ("Deep", Preset { layout: Layout { root: Some(*deep), floating: vec![] }, theme: None }),
    ]
}

/// Add a system font with Japanese/Chinese/Korean glyphs as a fallback (song titles).
fn install_cjk_fallback(ctx: &egui::Context) {
    let mut candidates: Vec<std::path::PathBuf> = vec!["/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf".into()];
    if let Ok(out) = std::process::Command::new("fc-match").args(["-f", "%{file}", "sans-serif:lang=ja"]).output() {
        candidates.push(String::from_utf8_lossy(&out.stdout).trim().into());
    }
    let Some(bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) else {
        log::warn!("no CJK font found; Japanese titles will show as boxes");
        return;
    };
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert("cjk-fallback".into(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts.families.entry(family).or_default().push("cjk-fallback".into());
    }
    ctx.set_fonts(fonts);
}

impl VizApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Result<Self, String> {
        install_cjk_fallback(&cc.egui_ctx);
        let rs = cc.wgpu_render_state.as_ref().ok_or("the wgpu renderer is not available")?;
        crate::gpu::init(rs);
        waveform::init_gpu(rs);
        crate::views::spectrogram::init_gpu(rs);

        let config = config::load_config();
        let themes = ThemeManager::new(config::themes_dir(), &config.theme);
        themes.current.apply_to_egui(&cc.egui_ctx);
        let presets = Presets::new(config::presets_dir(), default_presets);

        let analysis = Analysis::start();
        let ctx = cc.egui_ctx.clone();
        let audio = AudioHandle::start(config.source.clone(), analysis.tx.clone(), analysis.shared.clone(), move || ctx.request_repaint());

        let mut config = config;
        let nowplaying = {
            let shared = analysis.shared.clone();
            crate::nowplaying::Watcher::start(mpris_hint(&config.source), move |t| {
                shared.lock().track_change = Some(t.clone());
            })
        };

        let layout = config::load_layout().unwrap_or_else(|| {
            // First run (or unreadable layout): start on the "Main" preset.
            if config.preset.is_none() && presets.names.iter().any(|n| n == "Main") {
                config.preset = Some("Main".into());
            }
            default_layout()
        });
        let preset_baseline =
            config.preset.as_deref().and_then(|n| presets.load(n).ok()).map(|p| config::layout_json(&p.layout));
        let saved = config::serialize(&config, &layout);
        let mut app = VizApp {
            config,
            layout,
            layout_ui: LayoutUi::default(),
            themes,
            presets,
            preset_baseline,
            preset_modified: false,
            new_preset_name: String::new(),
            preset_with_theme: false,
            audio,
            nowplaying,
            worker: None,
            deep: None,
            deep_error: None,
            monitor: Default::default(),
            analysis,
            saved,
            last_save_check: 0.0,
        };
        app.update_modified();
        // For testing without clicking: start in Deep mode.
        if std::env::var_os("VISUALIZER_DEEP").is_some() {
            app.set_deep(&cc.egui_ctx, true);
            // For testing: hear one stem (vocals / drums / bass / other).
            use crate::views::AudioSource as A;
            let hear = match std::env::var("VISUALIZER_HEAR").as_deref() {
                Ok("vocals") => A::Vocals,
                Ok("drums") => A::Drums,
                Ok("bass") => A::Bass,
                Ok("other") => A::Other,
                _ => A::Mix,
            };
            app.analysis.shared.lock().hear = hear.stem();
        }
        Ok(app)
    }

    fn update_modified(&mut self) {
        self.preset_modified =
            self.preset_baseline.as_ref().is_some_and(|b| *b != config::layout_json(&self.layout));
    }

    fn save_if_changed(&mut self) {
        let now = config::serialize(&self.config, &self.layout);
        if now != self.saved {
            config::write(&now);
            self.saved = now;
        }
        self.update_modified();
    }

    fn set_theme(&mut self, ctx: &egui::Context, name: &str) {
        if name != self.themes.current_name && self.themes.set(name).is_ok() {
            self.themes.current.apply_to_egui(ctx);
            self.config.theme = name.to_string();
        }
    }

    fn apply_preset(&mut self, ctx: &egui::Context, name: &str) {
        match self.presets.load(name) {
            Ok(p) => {
                self.layout_ui.interaction = Default::default();
                self.preset_baseline = Some(config::layout_json(&p.layout));
                self.layout = p.layout;
                if let Some(t) = p.theme {
                    self.set_theme(ctx, &t);
                }
                self.config.preset = Some(name.to_string());
                self.preset_modified = false;
            }
            Err(e) => log::warn!("preset {name}: {e:#}"),
        }
    }

    fn save_preset(&mut self, name: &str) {
        let name = name.trim().to_string();
        let theme = self.preset_with_theme.then(|| self.themes.current_name.clone());
        let preset = Preset { layout: self.layout.clone(), theme };
        match self.presets.save(&name, &preset) {
            Ok(()) => {
                self.preset_baseline = Some(config::layout_json(&self.layout));
                self.config.preset = Some(name);
                self.preset_modified = false;
            }
            Err(e) => log::warn!("saving preset: {e:#}"),
        }
    }

    fn source_label(&self, nodes: &BTreeMap<u32, NodeInfo>) -> String {
        match &self.config.source {
            SourceSel::DefaultOutput => "Default output".into(),
            SourceSel::App { name } => {
                nodes.values().find(|n| n.matches_app(name)).map(|n| n.label()).unwrap_or_else(|| name.clone())
            }
            SourceSel::Device { name } => {
                nodes.values().find(|n| &n.node_name == name).map(|n| n.label()).unwrap_or_else(|| name.clone())
            }
        }
    }

    fn source_picker(&mut self, ui: &mut egui::Ui) {
        let (nodes, status, rate) = {
            let s = self.audio.shared.lock();
            (s.nodes.clone(), s.status.clone(), s.rate)
        };
        let colors = self.themes.current.colors.clone();
        let mut sel = self.config.source.clone();
        egui::ComboBox::from_id_salt("source").width(200.0).selected_text(self.source_label(&nodes)).show_ui(ui, |ui| {
            ui.selectable_value(&mut sel, SourceSel::DefaultOutput, "Default output");
            let mut apps: Vec<String> = nodes
                .values()
                .filter(|n| n.class == NodeClass::AppOutput)
                .filter_map(|n| n.app_name.clone().or_else(|| n.binary.clone()))
                .collect();
            if let SourceSel::App { name } = &self.config.source {
                apps.push(name.clone()); // keep the selection visible even when it isn't running
            }
            apps.sort_by_key(|a| a.to_lowercase());
            apps.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
            ui.separator();
            ui.label(RichText::new("Applications").small().color(colors.text_dim.c32()));
            for a in apps {
                let running = nodes.values().any(|n| n.matches_app(&a));
                let text = if running { RichText::new(&a) } else { RichText::new(format!("{a} (not running)")).italics() };
                ui.selectable_value(&mut sel, SourceSel::App { name: a.clone() }, text);
            }
            for (title, class) in [("Output devices", NodeClass::Sink), ("Input devices", NodeClass::Source)] {
                ui.separator();
                ui.label(RichText::new(title).small().color(colors.text_dim.c32()));
                for n in nodes.values().filter(|n| n.class == class) {
                    ui.selectable_value(&mut sel, SourceSel::Device { name: n.node_name.clone() }, n.label());
                }
            }
        });
        if sel != self.config.source {
            if self.deep.is_some() {
                self.set_deep(ui.ctx(), false);
            }
            self.audio.select(sel.clone());
            *self.nowplaying.hint.lock() = mpris_hint(&sel);
            self.config.source = sel;
        }

        let (dot, text): (Color32, String) = match &status {
            StreamStatus::Starting => (colors.text_dim.c32(), "Starting…".into()),
            StreamStatus::Waiting(n) => (colors.warn.c32(), format!("Waiting for {n}…")),
            StreamStatus::Connecting(_) => (colors.text_dim.c32(), "Connecting…".into()),
            StreamStatus::Streaming(_) => (colors.accent.c32(), format!("{:.1} kHz", rate as f32 / 1000.0)),
            StreamStatus::Paused(_) => (colors.text_dim.c32(), "Idle".into()),
            StreamStatus::Error(e) => (colors.clip.c32(), e.clone()),
        };
        let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
        ui.painter().circle_filled(dot_rect.center(), 4.0, dot);
        ui.label(RichText::new(text).color(colors.text_dim.c32()));
        let np = self.nowplaying.shared.lock().clone();
        if let Some(t) = np.track {
            let mut s = format!("{} · {}", t.title, t.artist);
            if s.chars().count() > 48 {
                s = s.chars().take(47).collect::<String>() + "…";
            }
            ui.label(RichText::new(s).color(colors.text.c32())).on_hover_text(format!("{}\n{}", t.title, t.artist));
        }
    }

    fn preset_picker(&mut self, ui: &mut egui::Ui) {
        let label = match &self.config.preset {
            Some(p) if self.preset_modified => format!("{p} •"),
            Some(p) => p.clone(),
            None => "No preset".into(),
        };
        let mut load: Option<String> = None;
        let mut save_as: Option<String> = None;
        let mut delete = false;
        let button = ui.button(format!("{label}      ")).on_hover_text("Presets: keys 1–9 switch between them");
        // Drop-down arrow, drawn (the bundled font has no arrow glyph).
        let r = button.rect;
        let c = r.right_center() - egui::vec2(12.0, 0.0);
        let col = self.themes.current.colors.text_dim.c32();
        ui.painter().add(egui::Shape::convex_polygon(
            vec![c + egui::vec2(-4.0, -2.0), c + egui::vec2(4.0, -2.0), c + egui::vec2(0.0, 3.0)],
            col,
            egui::Stroke::NONE,
        ));
        // Stays open while typing a name; closes on a click outside or after loading a preset.
        egui::Popup::from_toggle_button_response(&button)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
            ui.set_min_width(260.0);
            for (i, n) in self.presets.names.iter().enumerate() {
                let key = if i < 9 { format!("{}   ", i + 1) } else { "     ".into() };
                let active = self.config.preset.as_deref() == Some(n);
                if ui.selectable_label(active, format!("{key}{n}")).clicked() {
                    load = Some(n.clone());
                    ui.close();
                }
            }
            ui.separator();
            if let Some(active) = self.config.preset.clone() {
                ui.add_enabled_ui(self.preset_modified, |ui| {
                    if ui.button(format!("Save changes to \"{active}\"")).clicked() {
                        save_as = Some(active.clone());
                    }
                });
            }
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.new_preset_name).hint_text("New preset name").desired_width(150.0));
                let ok = presets::valid_name(&self.new_preset_name);
                if ui.add_enabled(ok, egui::Button::new("Save as new")).clicked() {
                    save_as = Some(self.new_preset_name.clone());
                    self.new_preset_name.clear();
                }
            });
            ui.checkbox(&mut self.preset_with_theme, "Also remember the current theme");
            if let Some(active) = &self.config.preset {
                ui.separator();
                if ui.button(format!("Delete \"{active}\"")).clicked() {
                    delete = true;
                }
            }
        });
        if let Some(n) = load {
            self.apply_preset(ui.ctx(), &n);
        }
        if let Some(n) = save_as {
            self.save_preset(&n);
        }
        if delete && let Some(active) = self.config.preset.take() {
            self.presets.delete(&active);
            self.preset_baseline = None;
            self.preset_modified = false;
        }
    }

    fn theme_picker(&mut self, ui: &mut egui::Ui) {
        let colors = self.themes.current.colors.clone();
        let mut pick: Option<String> = None;
        egui::ComboBox::from_id_salt("theme").selected_text(&self.themes.current.name).show_ui(ui, |ui| {
            for n in &self.themes.available {
                if ui.selectable_label(*n == self.themes.current_name, n).clicked() {
                    pick = Some(n.clone());
                }
            }
            ui.separator();
            if ui.button("Edit themes…").on_hover_text("Open the themes folder. Saved changes apply instantly.").clicked() {
                let _ = std::process::Command::new("xdg-open").arg(self.themes.dir()).spawn();
            }
        });
        if let Some(n) = pick {
            self.set_theme(ui.ctx(), &n);
        }
        if let Some(err) = &self.themes.error {
            ui.label(RichText::new("Theme error").color(colors.warn.c32())).on_hover_text(err);
        }
    }

    fn settings_menu(&mut self, ui: &mut egui::Ui) {
        let config = egui::containers::menu::MenuConfig::new().close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
        egui::containers::menu::MenuButton::new("Settings").config(config).ui(ui, |ui| {
            ui.set_min_width(300.0);
            ui.strong("Auto gain");
            ui.label(
                RichText::new("Views with Auto gain on follow each song's loudness, so loud and quiet songs look alike.")
                    .small()
                    .color(self.themes.current.colors.text_dim.c32()),
            );
            let g = &mut self.config.auto_gain;
            crate::views::slider(ui, "Target", &mut g.target_lufs, -30.0..=-6.0, " LUFS", 1.0)
                .on_hover_text("Songs this loud get no change. Spotify plays at about −14.");
            crate::views::slider(ui, "Speed", &mut g.speed_secs, 0.2..=10.0, " s", 0.2);
            crate::views::slider(ui, "Max change", &mut g.max_db, 0.0..=30.0, " dB", 1.0);
            ui.checkbox(&mut g.follow_short_term, "Follow moment to moment")
                .on_hover_text("Off: one gain per song (keeps quiet and loud parts of a song different). On: follows the last 3 seconds.");
            let now = self.analysis.shared.lock().auto_gain_db;
            ui.label(format!("Current: {now:+.1} dB"));
            ui.separator();
            ui.strong("Deep mode");
            crate::views::slider(ui, "Delay", &mut self.config.deep_delay_secs, 4.0..=12.0, " s", 0.5)
                .on_hover_text("How far Spotify's audio is delayed in Deep mode. More = models see more ahead. Applies next time Deep mode is turned on.");
            let current = if self.config.deep_preset.is_empty() { "keep current layout".to_string() } else { self.config.deep_preset.clone() };
            let model = crate::ml::MODELS.iter().find(|m| m.0 == self.config.deep_model).map_or(self.config.deep_model.as_str(), |m| m.1);
            ui.menu_button(format!("Stems: {model}"), |ui| {
                for (name, label) in crate::ml::MODELS {
                    if ui.selectable_label(self.config.deep_model == name, label).clicked() {
                        self.config.deep_model = name.into();
                    }
                }
            })
            .response
            .on_hover_text("Stem separation model. 6 stems also splits guitar and piano out of \"other\" but takes about twice the GPU time. Applies next time Deep mode is turned on.");
            ui.menu_button(format!("On Deep: {current}"), |ui| {
                if ui.selectable_label(self.config.deep_preset.is_empty(), "Keep current layout").clicked() {
                    self.config.deep_preset.clear();
                }
                for n in &self.presets.names {
                    if ui.selectable_label(self.config.deep_preset == *n, format!("Switch to \"{n}\"")).clicked() {
                        self.config.deep_preset = n.clone();
                    }
                }
            });
        })
        .0
        .on_hover_text("Global settings");
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            self.source_picker(ui);
            ui.separator();
            self.deep_toggle(ui);
            ui.separator();
            self.preset_picker(ui);
            self.theme_picker(ui);
            ui.separator();
            ui.menu_button("Add view", |ui| {
                for (name, make) in KINDS {
                    if ui.button(*name).clicked() {
                        if self.layout.root.is_none() {
                            let id = self.layout.next_id();
                            self.layout.root = Some(Node::Leaf(Module { id, view: make() }));
                        } else {
                            self.layout_ui.interaction = crate::layout::Interaction::Placing { view: make(), restore: false };
                        }
                        ui.close();
                    }
                }
                ui.separator();
                if ui.button("Reset layout").clicked() {
                    self.layout = default_layout();
                    ui.close();
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.settings_menu(ui));
        });
    }

    fn set_deep(&mut self, ctx: &egui::Context, on: bool) {
        if on && self.deep.is_none() {
            let delay = self.config.deep_delay_secs.clamp(2.0, 15.0);
            self.audio.set_deep(Some(delay));
            self.analysis.shared.lock().delay_frames = (delay * crate::audio::DEEP_RATE as f32) as u64;
            self.deep_error = None;
            match crate::ml::Worker::start(self.analysis.shared.clone(), &self.config.deep_model) {
                Ok(w) => self.worker = Some(w),
                Err(e) => self.deep_error = Some(format!("{e:#}")),
            }
            self.deep = Some(self.config.preset.clone());
            let target = self.config.deep_preset.clone();
            if !target.is_empty() && self.presets.names.iter().any(|n| *n == target) {
                self.apply_preset(ctx, &target);
            }
        } else if !on && let Some(previous) = self.deep.take() {
            self.audio.set_deep(None);
            self.monitor = None;
            self.analysis.shared.lock().hear = None;
            self.audio.set_monitor(None);
            self.worker = None; // stops the process
            {
                let mut a = self.analysis.shared.lock();
                a.delay_frames = 0;
                a.ml_tx = None;
                a.deep.running = false;
            }
            // Go back to the layout from before, if Deep mode switched away from it.
            if !self.config.deep_preset.is_empty()
                && let Some(p) = previous
            {
                self.apply_preset(ctx, &p);
            }
        }
    }

    fn deep_toggle(&mut self, ui: &mut egui::Ui) {
        let colors = self.themes.current.colors.clone();
        let allowed = matches!(self.config.source, SourceSel::App { .. });
        let on = self.deep.is_some();
        let label = if on { RichText::new("Deep").color(colors.accent.c32()).strong() } else { RichText::new("Deep") };
        let resp = ui
            .add_enabled(allowed || on, egui::Button::selectable(on, label))
            .on_hover_text(format!(
                "Deep mode: delays the app's audio by {:.0} s so stem separation and trained models (drums, vocal pitch, notes, beats) can look ahead. Only for an app source (Spotify).",
                self.config.deep_delay_secs
            ))
            .on_disabled_hover_text("Deep mode needs an app as the source (e.g. Spotify).");
        if resp.clicked() {
            self.set_deep(ui.ctx(), !on);
        }
        if on {
            let (status, load) = {
                let a = self.analysis.shared.lock();
                (a.deep.status.clone(), a.deep.load)
            };
            let conflict = self.audio.shared.lock().deep_conflict.clone();
            // Loading: models starting, then the delay filling up until the first sound.
            let fill = self.audio.shared.lock().deep_fill.load(std::sync::atomic::Ordering::Relaxed);
            if self.deep_error.is_none() && conflict.is_none() && fill < 1000 {
                let delay = self.config.deep_delay_secs;
                let secs = fill as f32 / 1000.0 * delay;
                let label = if status == "Running" || status.is_empty() {
                    format!("{secs:.1} / {delay:.0} s until sound")
                } else {
                    format!("{status}  {secs:.1} / {delay:.0} s")
                };
                ui.add(egui::ProgressBar::new(fill as f32 / 1000.0).desired_width(190.0).text(RichText::new(label).small()));
                ui.ctx().request_repaint();
                return;
            }
            let text = match self.deep_error.as_ref().or(conflict.as_ref()) {
                Some(e) => e.clone(),
                None if status == "Running" => format!("models {:.0}% busy", load / 2.0 * 100.0),
                None => status,
            };
            let problem = self.deep_error.is_some() || conflict.is_some() || text.starts_with("Error");
            let col = if problem { colors.clip.c32() } else { colors.text_dim.c32() };
            if problem {
                // Long explanations go in the tooltip; the bar shows a short version.
                ui.label(RichText::new("Deep mode can't route the audio — hover").small().color(col)).on_hover_text(text);
            } else {
                ui.label(RichText::new(text).small().color(col));
            }
        }
    }

    fn hotkeys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() || self.layout_ui.is_busy() {
            return;
        }
        use egui::Key::*;
        let keys = [Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9];
        let hit = ctx.input(|i| keys.iter().position(|k| i.key_pressed(*k)));
        if let Some(i) = hit
            && let Some(name) = self.presets.names.get(i).cloned()
        {
            self.apply_preset(ctx, &name);
        }
    }
}

impl eframe::App for VizApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if self.themes.poll() {
            self.themes.current.apply_to_egui(&ctx);
        }
        self.hotkeys(&ctx);

        let c = self.themes.current.colors.clone();
        let bar = egui::Panel::top("top_bar")
            .frame(egui::Frame::new().fill(c.panel_alt.c32()).inner_margin(egui::Margin::symmetric(8, 6)))
            .show(ui, |ui| self.top_bar(ui));
        let r = bar.response.rect;
        ui.painter().hline(r.x_range(), r.bottom(), Stroke::new(1.0, c.grid.c32()));

        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(c.panel.c32())).show(ui, |ui| {
            let deep_on = self.deep.is_some();
            crate::views::set_deep_on(ui.ctx(), deep_on);
            let auto_gain_db = {
                let mut a = self.analysis.shared.lock();
                a.auto_gain_cfg = self.config.auto_gain.clone();
                // Live note and melody detection only feeds views that need Deep mode now.
                a.music.notes_enabled = deep_on;
                a.auto_gain_db
            };
            let cx = ViewCtx { theme: &self.themes.current, analysis: &self.analysis.shared, auto_gain_db };
            self.layout_ui.show(&mut self.layout, ui, &cx);
        });

        // The Stems view's "hear" switches → audio routing.
        let hear = self.analysis.shared.lock().hear;
        if hear != self.monitor {
            self.monitor = hear;
            self.audio.set_monitor(hear);
        }

        // Visualizer: always animate.
        ctx.request_repaint();

        let now = ctx.input(|i| i.time);
        if now - self.last_save_check > 1.0 {
            self.last_save_check = now;
            self.save_if_changed();
        }
    }

    fn on_exit(&mut self) {
        self.save_if_changed();
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        self.themes.current.colors.background.c32().to_normalized_gamma_f32()
    }
}
