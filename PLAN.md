# Audio Visualizer — Plan

A real-time audio visualizer for this Linux machine that captures one app (mainly Spotify) or a
device through PipeWire. It shows classic analysis views and, more importantly, musical views
(notes, pitch, beats, drums) that add to the listening experience. It is for personal use on
this one computer: no packaging, no cross-platform work.

## Target system
- Fedora-based Linux, KDE Plasma on **Wayland**, PipeWire 1.6 (pipewire-pulse)
- NVIDIA GPU (Vulkan, CUDA for the models)
- EasyEffects is installed, so apps may be routed through `easyeffects_sink`. Per-app capture
  targets the app's own node, so this doesn't matter for tap mode.
- Main source: **Spotify** (`application.name = "spotify"`). Test source: local .mp3 files.

## Decisions
| Topic | Decision |
|---|---|
| Language | Rust (stable) |
| Audio | `pipewire` crate (native API; no PulseAudio or JACK shims) |
| Rendering | `wgpu` (Vulkan) with custom WGSL shaders for every view |
| UI shell | `egui` + our own module layout (split tree, grip drag-and-drop, pop-out windows), themed from the same theme file |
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
- Module layout: drag modules by their grip to split, swap, span an edge or pop out; saved and restored.
- **Presets** = layout + view settings (+ optional theme); keys 1–9 switch. Meant for quick
  fallbacks, e.g. a "basic" preset for songs the musical analysis struggles with.
- Every settings slider responds to the scroll wheel with its own step size.
- No hidden constants: if a number affects the look or feel, it's a setting.

## Phases (difficulty 1–5)
### Phase 0 — Skeleton ✅
- [x] PipeWire node discovery + app/device picker, auto-reconnect when Spotify restarts (3)
- [x] Capture callback → ring buffer → analysis thread (2)
- [x] wgpu + egui window, dock layout, theme loader with hot reload + inheritance (2–3)
- [x] Waveform (wgpu shader) + peak/RMS meter as the first two views (1)

Notes from Phase 0:
- Per-app capture sees audio **after** the app's own volume slider. Keep Spotify at 100% and
  use system volume, or levels and loudness readings will be scaled down.
- The process callback runs on the PipeWire main-loop thread (not `RT_PROCESS`). That's simpler,
  and latency is fine for visuals. Revisit for insert mode.
- Views draw straight into egui's render pass. Phase 1's glow and phosphor effects need an
  offscreen texture per view plus a composite pass (render in `prepare()`, blit in `paint()`).
- Theme `background` = inside modules; `panel` = window around modules; `panel_alt` = top bar/menus.
- Built-in themes are embedded in the binary; `~/.config/visualizer/themes/` holds only user
  themes (+ read-only `reference/` copies), so built-in improvements are never shadowed.

### v0.1 feedback round ✅
- [x] Module layout replaces tabs (grip drag, drop zones, pop-out windows, Add view → place)
- [x] Presets with 1–9 hotkeys
- [x] Scroll-to-adjust on all sliders; scroll-for-gain + auto gain on the waveform
- [x] Pixel-exact waveform bars (bar width / gap in px; old "bar gap" made bars vanish)
- [x] Distinct top bar in dark themes; "Edit themes…" moved into the theme menu

### Phase 1 — Classic views ✅
- [x] GPU effects pipeline: per-view offscreen float scene, trails (phosphor persistence), glow
- [x] Spectrum: log/linear axis, slope, attack/release, peak hold, line/fill/octave bars, note colors
- [x] Spectrogram: GPU ring texture, theme colormap, horizontal or waterfall
- [x] Oscilloscope with low-passed rising-edge trigger
- [x] Vectorscope/goniometer + correlation meter, additive phosphor drawing
- [x] Peak meter: digital or PPM ballistics; analog VU meter view (mass-spring needles)
- [x] Loudness: EBU R128 momentary, short-term, integrated, loudness range, true peak; history graph;
      auto reset on silence between songs

Notes from Phase 1:
- Analysis thread keeps ~5.5 s of raw stereo frames (`copy_latest` / `copy_frames`) next to
  the block summaries; views do their own FFTs (cheap at these sizes) so each can have its own settings.
- Loudness uses the `ebur128` crate in histogram mode (constant memory) inside the analysis thread.
- Not done: multi-resolution spectrum (one FFT size per view for now).
- Idea for later: Spotify's MPRIS (D-Bus) gives track changes and titles. Use it to reset loudness
  per song, show the song title, or switch presets per track.

### v0.3 feedback round ✅
- [x] Settings choices as side submenus (combo boxes don't work inside egui menus)
- [x] Preset menu is a popup that stays open while typing a name
- [x] Global loudness-based auto gain (per song by default; Settings menu) in all visual views
- [x] Spectrogram "loudest sounds only" + "peaks only" + contrast; Mel axis (default)
- [x] Per-view-kind glow in themes + per-module glow amount
- [x] Pop-out → dock back by placing; Debug preset; loudness tooltips, bars at the bottom
- Later: identify a song's level/character up front (MPRIS track change + loudness) to switch
  settings or presets automatically.

### Phase 2 — Musical DSP ✅
- [x] Piano view: FFT folded onto keys (16384-pt for bass), strongest-notes filter, note colors
- [x] Chroma (spectral-peak based) with circle-of-fifths / bars / history; key detection
      (Krumhansl–Kessler on ~20 s weighted chroma)
- [x] Onset detection (log spectral flux); tempo by onset autocorrelation with a 120 BPM prior;
      beat clock phase-corrected toward onsets; Beat view
- [x] YIN pitch (÷4 downsampled, 55–1000 Hz) with confidence; Pitch view (piano roll + tuner);
      oscilloscope pitch-lock trigger
- [x] Drums level 1: band-split flux (kick 35–130 Hz, snare 1–5 kHz, hat 7–16 kHz), adaptive
      thresholds, per-drum sensitivity; Drums view (lanes or highway)

Notes from Phase 2:
- `music.rs` runs per 512-frame hop on the analysis thread and keeps 30 s of per-hop history.
- Tests: 220 Hz → A / 220 Hz; synthetic 128 BPM kick loop → 128 BPM and the right kick count.
- Synthetic 120 BPM song: tempo 120 (91%), key "C major" for Am–F–C–G (relative major), kicks
  on every beat, snare mostly on 2 and 4 with some false hits.
- Known limits: downbeat is a guess; pitch is monophonic; snare lane catches vocals/guitars.

### v0.5–v0.6 feedback round ✅
- [x] Spotify now playing (MPRIS) → per-song resets; per-track cache of tempo/key/loudness
- [x] Tempo commits (streaks + margins; half/double time needs 5 s of clear evidence)
- [x] Meter headroom: movable top of scale (+auto), VU auto gain, scroll to adjust
- [x] Pre-processing: causal HPSS (median filtering) on both FFT sizes
- [x] Kicks from percussive flux + shape check (decay / pitch drop within ~85 ms); strictness setting
- [x] Key: harmonic chroma, bass-weighted, whole-song memory, Albrecht–Shanahan pop profiles, relative-key "A minor / C major"
- [x] Notes: harmonic-salience multi-pitch (iterative removal, virtual-root rejection) + note tracker → piano roll
- [x] Melody (center-weighted, 150–1000 Hz) and bass (35–250 Hz) pitch lines; YIN kept as "Solo"
- Tests: bass line → no kicks; C–F–G–C → C major; C–E–G triad → exactly 60/64/67; centered G4 over wide pad; 55 Hz bass

### Phase 3 — Deep mode: delay + trained models ✅ (first version)
- [x] Insert mode: the app is a virtual sink ("Visualizer (Deep mode)"); the selected app is moved
      onto it via PipeWire's default metadata (target.object); delayed playback (default 6 s)
      to the normal output; the delay holds across pauses so it never drifts
- [x] Every view reads at "now" = newest − delay (`now_frame`, `now_block`, `now_hop`)
- [x] Python model worker (ml/worker.py, venv in ~/.local/share/visualizer): 2 s regions with
      2 s / 1.5 s context; Demucs htdemucs stems, CREPE vocal pitch, Basic Pitch notes (ONNX,
      CPU), Beat This! beats/downbeats; ~0.5 s per 2 s region on a mid-range NVIDIA GPU
- [x] Drums from the drum stem (drums-only analyzer); Piano roll from Basic Pitch; Pitch view
      from CREPE with note bars; Beat view from Beat This!; new Stems view; Deep preset
- Next: tune on real songs; consider a trained drum-transcription model on the drum stem;
  per-stem spectrogram/chroma; key from the harmonic stems

### v0.9 feedback round ✅
- [x] Deep tempo: committed, from downbeat bar length ÷ beats per bar; half/double needs ~10 s;
      beat grid drawn from the committed tempo
- [x] Vibrato-aware vocal notes (centered smoothing + hysteresis + look-ahead into the delay)
- [x] Piano roll: steadier notes (join gaps, shortest note), faster default (3 s)
- [x] Spectrogram "loudest only": density limit keeps loud, dense masters readable
- [x] CJK font fallback (song titles)
- [x] Hear a stem (sample-aligned through the delay line)
- [x] Chord recognition (templates + Viterbi) shown on the piano roll and keys
- Open: which other modules misbehave on very loud songs (needs examples)

### v0.10 feedback round ✅
- [x] Kicks on the drum stem skip the shape check (it rejected boomy kicks)
- [x] Tempo folded into 60–180 BPM (half time instead of 280+), whole-number snapping; tonal
      onsets help songs with few drums; Deep: bar-based tempo folded the same way
- [x] Piano roll speed: scroll over the roll; "Speed" at the top of its settings
- [x] Chords: look-ahead in Deep mode, min length 0.6 s, confidence gating; dots on chord notes;
      chord-colored notes in Part mode (bands removed)
- [x] Pitch view sources: Vocals / Bass line (CREPE on bass stem) / Lead melody (instrument
      skyline) / Solo; auto range
- [x] CREPE fixes: plain level gate instead of A-weighted silence filter (it muted bass and dulled
      low voices); bass fmin 33 Hz (below 32.7 Hz CREPE returns nothing)
- [x] Hear switches on the Stems module; Deep loading bar; beats per bar in the Beat view

### v0.11 — 6-stem separation ✅
- [x] Demucs htdemucs_6s (adds guitar and piano) as the default; Settings → Deep mode → Stems
      switches to 4-stem htdemucs; worker takes the model name, Rust side handles 4 or 6 stems
- [x] Stems view lanes, Piano parts, Pitch sources (Guitar / Piano), Listen to, theme
      `[stems] guitar/piano`; chords and the Lead skyline use guitar and piano notes
- [x] Worker skips CREPE / Basic Pitch on stems silent in the window (6-stem cost: ~1.5 s per 2 s
      region with everything active, much less in sparse music)
- [x] Router re-points a stream once if the session manager moves it right after we did; only
      a repeat counts as a conflict

### v0.12 feedback round ✅
- [x] Color by part: parts on the same note at the same time split the note (and key) into stripes
- [x] Deep-only views (Pitch, Drums, Stems, Piano notes) show a placeholder when Deep is off; live
      note/melody detection skipped then; stem "Listen to" options grayed out
- [x] Beat view: configurable shown tempo range (half/double, pulse follows); half/double readout

### v0.13 — Start screen and file mode (basics) ✅
- [x] Start screen: Live / Deep / File cards, recent files, drop a file; Modes button returns
- [x] File mode: ffmpeg decode → worker `--file` (htdemucs_6s with 2 shifts, CREPE full +
      Viterbi on vocals/bass, Basic Pitch per stem, Beat This! on the whole song) → cache per
      file; live analyzers run over the whole file once for key/tempo seed; EBU R128 loudness
      for auto gain from the first second
- [x] Playback stream feeds the analysis with file positions; seek = new stream + history
      rebuilt from the file (8 s); drum stem analyzer; hear a stem; whole-song tempo
- [x] Transport bar: play/pause, time, whole-song overview to seek; Space, ←/→
- Next (user-guided): more file-mode features; overlay and other modes on the start screen

### Phase 4 — Listening mode
- [ ] Widget/overlay mode (transparent, borderless, always on top)
- [ ] Beat-synced theme effects, preset switching, chord display

### Phase 5 — Study mode: guided analysis and simple notation (planned)
A fourth mode on the start screen. Builds on file mode's whole-song analysis: the user guides
the analysis (or is told the song won't work), then sees the song as music: chord charts and
simple notation for vocals, piano and other well-defined parts. Live, Deep and File stay as
they are (processing improvements come later). Importing files stays.

Decisions (user, 2026-12-05):
- Notation starts simple: pitch blocks on a staff-like grid (not engraved noteheads). Real
  notation comes with export: an Export button that processes the song to MusicXML / MIDI.
- Lyrics: no Whisper. Use a Spicy Lyrics API key (user's developer account). Spicy Lyrics is
  timed to Spotify's version of a song; other versions (YouTube, downloads) can differ, so
  lyrics must be checked against the audio (see 5d) and are most reliable on recorded
  Spotify songs (5e).
- Research agent: skipped for now. When tested, try Google AI Studio's free tier first to see
  whether it helps at all; use Anthropic only if something more capable is needed.
- Record Spotify songs in Deep mode for study: yes (then Spicy Lyrics is always in sync).
- Far future: Spicy Lyrics as a module in Live and Deep mode.

Steps:
- [x] 5a Song project + beat grid (v0.14): corrections per song in ~/.local/share/visualizer/
      projects/ (user data, not cache); beat grid from Beat This! + corrections (tempo
      as detected/double/half, beats per bar, beat 1 shift), key (live detection overridden
      only by a chosen key), sections (librosa Laplacian segmentation on beat-synchronous CQT +
      MFCC, snapped to bars, labelled A/B/C…; rename/join/split), parts; Study side panel with
      "Looks right" per step; click track (lock-free swap into the player); sections on the
      transport overview; Study preset. Worker file analysis is now incremental (missing
      stages only). All-In-One skipped: natten has no wheel for our torch.
      Later: tap tempo; tempo changes within a song; sections from chords once 5c exists.
- [x] v0.15 feedback: check panel open by default (Hide / Check toggle) and redesigned (large
      now-card, numbered stepper, one step at a time, filled choice buttons, summary list);
      chords per beat in Deep/File (catches two-beat changes; file mode looks 4 s ahead);
      split notes keep part colors with a pixel gap; playback speed 0.5–1.25× with
      pitch-preserving WSOLA in the player (click keeps its pitch); seeks build the new
      history aside and swap it in at once (no visible fill-up)
- [x] v0.16: tree start screen (Live → Basic / Advanced; Pre-process → viewing / exporting;
      Tools row); falling notes in File / Study; beat and bar lines on the piano roll (bar
      numbers from the study grid); bar/beat readout in the Beat view
- [x] 5b "Will it work" report (v0.17): beat spread (MAD of beat intervals), share of beats
      with a clear chord, vocals sung vs spoken (CREPE voiced share vs vocal stem activity),
      which instruments play → colored findings and a verdict at the top of the panel
- [x] 5c Chord chart view (v0.17): whole-song chords per beat on the study grid (template +
      Viterbi, unclear beats left empty), rows of bars, new row per section, names where they
      change (shrunk to fit), current bar + beat highlighted, smooth follow, click to seek.
      "Study chart" preset (chart + tempo + falling piano roll) used by Study mode.
      Later: trained chord model (BTC needs a manual checkpoint download); key per section;
      chord corrections by the user.
- [ ] 5d Lead sheet view (simple notation): vocal melody quantized to the beat grid (settings:
      shortest note, ornament simplification, swing) as blocks on a staff-like grid, chord
      symbols above, lyrics below (Spicy Lyrics, offset/version check by matching lyric
      timing against the vocal stem's activity; warn when they don't fit).
- [ ] 5e Record in Deep mode: save the routed Spotify audio per track (Spotify track id from
      MPRIS) when a song is heard start to finish without seeking; open it in Study.
- [ ] 5f Piano / instrument sheets: dedicated piano transcription model on the piano stem;
      two-staff layout; bass and guitar later. Cleaner vocal stem (htdemucs_ft for vocals).
- [ ] 5g Export: MusicXML / MIDI (proper notation in MuseScore).
- [ ] 5h Research agent (later): song facts (key, tempo, chords, structure) as hints shown
      next to the analysis; Google AI Studio free tier first.
