# Visualizer

Real-time PipeWire audio visualizer in Rust (wgpu + egui). See PLAN.md for decisions, architecture,
the theme system and the phase checklist; keep its checkboxes up to date as work lands.
README.md is the user's quick reference for controls; update it when controls change.
Commits: subject is the version (`v0.1`, `v0.2`, …), details in the body.

- Personal use on one Linux desktop (Fedora-based, KDE Plasma Wayland, NVIDIA GPU). Don't add
  cross-platform code.
- Themes and customizability are core requirements: no hard-coded colors or magic numbers in views.
  Visual values come from the theme, and behavior values come from view settings.
- The audio callback must never allocate, lock, or log.
- Deep mode: views must read analysis at "now" (`now_frame`/`now_block`/`now_hop`/`recent()`),
  never at the newest data. The model worker is ml/worker.py (embedded with include_str!,
  written to ~/.local/share/visualizer/worker.py at start; venv next to it).
- Test switches: VISUALIZER_HEAR=vocals|drums|bass|other (with VISUALIZER_DEEP) plays one stem;
  VISUALIZER_DEEP=1 starts in Deep mode; VISUALIZER_MODE=live skips the start screen (=study: VISUALIZER_FILE opens in Study mode);
  VISUALIZER_FILE=<path> opens a file in file mode (VISUALIZER_SEEK=<secs> starts part-way,
  VISUALIZER_SPEED=<factor> plays slower/faster);
  VISUALIZER_DEEP_TARGET=<sink> sends Deep mode's delayed output and file playback elsewhere
  (e.g. a null sink).
- File mode: analysis frames = file frames (a seek restarts the stream and rebuilds history
  from the file); results live in DeepShared via `load_file`; views use `deep_at()`.
