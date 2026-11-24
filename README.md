# Visualizer

Real-time audio visualizer for this machine (PipeWire, Rust, wgpu). See [PLAN.md](PLAN.md) for the roadmap.

```bash
cargo run --release
```

## Controls

| Where | Action |
|---|---|
| Top bar | Pick the source (app, output, input), preset, theme; **Add view** places a new module |
| Module grip (⠿, top-left) | **Drag** to move: drop on a module's edge to split beside it, its center to swap, a window edge to span that side, or **Pop out** for its own window. **Click** for the module menu (settings, duplicate, pop out / dock back, remove) |
| Right-click a module | Its settings |
| Gap between modules | Drag to resize, double-click to reset to 50/50 |
| Placing a new module | Click to drop, **Esc** or right-click to cancel |
| Any settings slider | Scroll to adjust (Shift: finer steps) |
| Over a waveform | Scroll to change its gain (Shift: 0.1 dB steps) |
| Keys **1–9** | Switch to preset 1–9 (alphabetical order, numbers shown in the preset menu) |

Closing a popped-out window docks the module back into the main window.

## Files (`~/.config/visualizer/`)

- `config.toml`: source, theme, active preset
- `layout.json`: the current layout and every module's settings (autosaved)
- `presets/*.json`: saved presets. A preset can also remember a theme.
- `themes/`: your themes. Saving a file applies it immediately. `themes/README.txt` explains
  the format, and `themes/reference/` holds read-only copies of the built-ins (midnight lists every option).

## Tips

- **Keep Spotify's own volume at 100%** and use system volume. The app hears audio after the
  app's volume slider, so turning Spotify down shrinks every reading.
- Loud modern masters really do peak at 0 dBFS all the time; the meters are telling the truth.
  The RMS bar (and the loudness meter, coming in Phase 1) shows how loud they actually are. To make the
  waveform readable, scroll over it to lower the gain or turn on **Auto gain** in its settings.
