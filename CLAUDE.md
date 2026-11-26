# Visualizer

Real-time PipeWire audio visualizer in Rust (wgpu + egui). See PLAN.md for decisions, architecture,
the theme system and the phase checklist; keep its checkboxes up to date as work lands.
README.md is the user's quick reference for controls; update it when controls change.
Commits: subject is the version (`v0.1`, `v0.2`, …), details in the body.

- Personal use on this one machine (Nobara KDE Wayland, RTX 4060). Don't add cross-platform code.
- Themes and customizability are core requirements: no hard-coded colors or magic numbers in views.
  Visual values come from the theme, and behavior values come from view settings.
- The audio callback must never allocate, lock, or log.
- Deep mode: views must read analysis at "now" (`now_frame`/`now_block`/`now_hop`/`recent()`),
  never at the newest data. The model worker is ml/worker.py (embedded with include_str!,
  written to ~/.local/share/visualizer/worker.py at start; venv next to it).
- Test switches: VISUALIZER_HEAR=vocals|drums|bass|other (with VISUALIZER_DEEP) plays one stem;
  VISUALIZER_DEEP=1 starts in Deep mode; VISUALIZER_DEEP_TARGET=<sink> sends the
  delayed output elsewhere (e.g. a null sink).
