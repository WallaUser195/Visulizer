mod analysis;
mod app;
mod audio;
mod chords;
mod config;
mod filemode;
mod gpu;
mod layout;
mod ml;
mod modes;
mod music;
mod nowplaying;
mod presets;
mod study;
mod theme;
mod trackcache;
mod views;

fn main() -> eframe::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"))
        .init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Visualizer")
            .with_app_id("visualizer")
            .with_inner_size([1200.0, 640.0])
            .with_min_inner_size([320.0, 200.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "Visualizer",
        options,
        Box::new(|cc| Ok(Box::new(app::VizApp::new(cc)?))),
    )
}
