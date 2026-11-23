# Audio Visualizer — Plan

A real-time audio visualizer for this Linux machine that captures one app (mainly Spotify) or a
device through PipeWire. It shows classic analysis views and, more importantly, musical views
(notes, pitch, beats, drums) that add to the listening experience. It is for personal use on
this one computer: no packaging, no cross-platform work.

## Target system
- Nobara (Fedora 44), KDE Plasma on **Wayland**, PipeWire 1.6 (pipewire-pulse)
- RTX 4060 (Vulkan), 12 cores
- EasyEffects is installed, so apps may be routed through `easyeffects_sink`. Per-app capture
  targets the app's own node, so this doesn't matter for tap mode.
- Main source: **Spotify** (`application.name = "spotify"`). Test source: local .mp3 files.

## Decisions
| Topic | Decision |
|---|---|
| Language | Rust (stable) |
| Audio | `pipewire` crate (native API; no PulseAudio or JACK shims) |
| Rendering | `wgpu` (Vulkan) with custom WGSL shaders for every view |
| UI shell | `egui` + `egui_dock` (dockable panels), themed from the same theme file |
| DSP | `rustfft`, `ebur128`, hand-written constant-Q, pYIN and onset code |
| ML (later) | `ort` (ONNX Runtime, CUDA or CPU) |
| Config | Human-editable TOML in `~/.config/visualizer/`, hot-reloaded |
| Window | Standard app first → later a borderless, transparent, always-on-top widget mode (KWin supports layer-shell and keep-above) |

## Architecture
```
PipeWire stream ─► RT callback ─► lock-free SPSC ring ─► analysis workers ─► shared "frames" ─► wgpu renderer
  (tap or insert)     (no alloc/lock)     (f32 stereo)        (FFT, meters,      (triple buffer)    (per-view shaders
                                                                pitch, beats, ML)                    + post-FX stack)
```
- **Tap mode** (default first): capture the app's output while it also plays normally.
- **Insert mode** (Phase 3): virtual sink "Visualizer In" → Spotify routed there → app outputs
  delayed audio (configurable 0–500 ms) to the real sink or EasyEffects. Analysis gets lookahead,
  so visuals land exactly on the sound. This is safe with Spotify because there's no video to desync.
- Latency compensation: PipeWire-reported latency plus a user offset slider.

## Themes (first-class, designed in from the start)
Themes are TOML files in `~/.config/visualizer/themes/`, hot-reloaded on save, and are also
editable in-app with a live preview.
- **Tokens**: background (color, alpha, gradient), panel, text, accent, line width, corner radius, font.
- **Named gradients and colormaps**, used by the spectrum fill, spectrogram and meters.
- **Note colors**: 12 pitch-class colors shared by the piano roll, chromagram, pitch trace and
  keyboard overlay, so one note always has one color everywhere.
- **Post-FX stack per theme**: bloom/glow, phosphor persistence, scanlines, chromatic aberration, grain.
- **Per-view overrides**: any view can override any token.
- Later: an optional user WGSL shader per view for fully custom looks.

## Customizability
- Every view has its own settings (FFT size, smoothing, scales, ranges, ballistics, colors, …)
  that are editable in-app and saved to TOML.
- Dockable layout, saved and restored.
- **Presets** = layout + theme + view settings bundle; switch with a hotkey.
- No hidden constants: if a number affects the look or feel, it's a setting.

## Phases (difficulty 1–5)
### Phase 0 — Skeleton
- [ ] PipeWire node discovery + app/device picker, auto-reconnect when Spotify restarts (3)
- [ ] RT callback → ring buffer → analysis thread (2)
- [ ] wgpu + egui window, dock layout, theme loader with hot reload (2–3)
- [ ] Waveform + peak meter as the first two views (1)

### Phase 1 — Classic views
- [ ] Spectrum: log/musical axis, multi-resolution, smoothing, peak hold (2→3)
- [ ] Spectrogram: scrolling GPU texture, colormaps (2–3)
- [ ] Oscilloscope with trigger (2)
- [ ] Vectorscope/goniometer + correlation meter, phosphor shader (1–2)
- [ ] VU / PPM / true-peak meters (1–2)
- [ ] Loudness: EBU R128 momentary, short-term, integrated, loudness range (2)

### Phase 2 — Musical DSP
- [ ] Constant-Q spectrum with piano keyboard overlay (2–3)
- [ ] Chromagram (2), key detection (2–3)
- [ ] Onset detection (2), tempo + beat grid (3–4)
- [ ] pYIN monophonic pitch trace, plus a pitch-locked oscilloscope (2–3)
- [ ] Drums level 1: band-split onsets → kick/snare/hat lanes (2–3)

### Phase 3 — ML + insert mode (consider Fable 5.2 here)
- [ ] Insert mode with lookahead delay (3–4)
- [ ] Polyphonic piano roll via Basic Pitch (ONNX) (4)
- [ ] Drums level 2: NMF with drum templates (3–4)
- [ ] Drums level 3: CRNN drum transcription (ONNX) (4–5)
- [ ] Offline evaluation harness: labelled test tracks → precision/recall per drum (needed for tuning)

### Phase 4 — Listening mode
- [ ] Widget/overlay mode (transparent, borderless, always on top)
- [ ] Beat-synced theme effects, preset switching, chord display
