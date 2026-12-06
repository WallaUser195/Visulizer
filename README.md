# Visualizer

Real-time audio visualizer for Linux (PipeWire, Rust, wgpu). See [PLAN.md](PLAN.md) for the roadmap.

```bash
cargo run --release
```

## Modes

The app opens on a start screen; **Modes** (top bar, left) comes back to it. It's a tree:
**Live** → **Basic** (any app or device) or **Advanced** (Deep mode, below), and
**Pre-process** → **Optimize for viewing** (File mode) or **Optimize for exporting** (Study
mode). **Tools** (below the tree) will hold setup helpers such as song recording.

- **Live → Basic**: visualize whatever is playing (pick the app or device in the top bar).
- **Live → Advanced (Deep)**: Spotify through a few seconds of delay so trained models can look ahead (below).
- **Pre-process → Optimize for viewing (File)**: open an audio file (mp3, flac, wav, ogg, m4a, …; or drop one on the window). The whole
  song is analyzed first at the highest quality (stems with two Demucs passes, CREPE pitch,
  note model, beats; a few seconds per minute of music on a mid-range NVIDIA GPU), then it plays in the
  app with every Deep view working, no delay. Results are cached per file in
  `~/.cache/visualizer/files/` (about 1.2 MB per second of audio; delete folders there to free
  space), so a file opens instantly the second time. Uses the stem model from Settings → Deep
  mode and switches to the same preset as Deep mode.

- **Pre-process → Optimize for exporting (Study)**: like File, plus the study layout. In both, the **Check the song** panel (right;
  **Hide**, or **Check** in the top bar) walks through the analysis one step at a time while it
  plays, with a click on the beats (higher click = beat 1; on/off and volume at the top):
  **Tempo** (half / as found / double), **Bars** (beats per bar, move beat 1), **Key** (choose,
  or try the relative major/minor), **Sections** (repeats are labelled A, B, C…; rename, join,
  add one at the current bar, click a time to play from there) and **Parts** to write out.
  The top shows the current bar, beat and section large; the numbered stepper jumps between
  steps; **Looks right, next** marks a step checked. Corrections are saved per song in
  `~/.local/share/visualizer/projects/`. Sections show on the song overview.
  - **Will it work?** (top of the panel): plain findings with a colored dot each (beat
    steadiness, how many beats have a clear chord, whether the vocals are sung with clear
    pitch or spoken, which instruments play) and a verdict.
  - **Chord chart** view (Add view → Chord chart; on in the "Study chart" preset that Study
    mode switches to): bars in rows with the chord names where they change, a new row for
    each section (named on the left), the current bar highlighted and kept in view (scroll
    by hand to look around; it follows again after a few seconds). **Click a bar** to play
    from there. Settings: bars per row, text size, colors, bar numbers, follow.
    Chords come from the whole song, one per beat at most, on the corrected beat grid.

| File / Study | Action |
|---|---|
| **Space** / play button | Play / pause (at the end: play from the start) |
| **← / →** | Back / forward 5 s |
| Song overview (bottom) | Click or drag to seek |
| **Speed** (bottom bar) | 0.5× – 1.25×, pitch stays the same |
| **Open…** (top bar) | Open another file (recent files are on the start screen) |

## Controls

| Where | Action |
|---|---|
| Top bar | **Modes** (start screen); pick the source (app, output, input), preset, theme; **Add view** places a new module; **Settings** (right) holds global auto gain |
| Module grip (⠿, top-left) | **Drag** to move: drop on a module's edge to split beside it, its center to swap, a window edge to span that side, or **Pop out** for its own window. **Click** for the module menu (settings, duplicate, pop out / dock back, remove) |
| Grip in a popped-out window | **Drag** it (or menu → **Dock back…**), then click where it should go in the main window |
| Right-click a module | Its settings (choices open as side submenus) |
| Gap between modules | Drag to resize, double-click to reset to 50/50 |
| Placing a new module | Click to drop, **Esc** or right-click to cancel |
| Any settings slider | Scroll to adjust (Shift: finer steps) |
| Over a waveform, oscilloscope or vectorscope | Scroll to change its gain (Shift: 0.1 dB steps) |
| Peak meter | Click to reset the clip lights; scroll to move the top of the scale |
| VU meter | Scroll to move the 0 VU reference |
| Loudness | Click to reset the integrated measurement (also resets itself in the silence between songs); hover a readout for what it means |
| Keys **1–9** | Switch to preset 1–9 (alphabetical order, numbers shown in the preset menu) |

Closing a popped-out window docks the module back into the main window.

## Views

Waveform · Spectrum (line / fill / octave bars, optional note colors) · Spectrogram ·
Oscilloscope (bass-locked trigger) · Vectorscope + correlation · Peak meter (digital / PPM) ·
VU meter (analog needles) · Loudness (EBU R128: momentary, short-term, integrated, LRA, true peak).

Musical views: **Piano** (spectrum on a keyboard, keys lit in note colors) · **Chroma & key**
(circle of fifths / bars / history, detected key) · **Pitch** (piano-roll pitch trace + tuner) ·
**Beat & tempo** (BPM, beat pulse, bar position) · **Drums** (kick / snare / hi-hat lanes, or a
falling "highway"). The oscilloscope's **Pitch lock** trigger freezes sustained notes in place.

**Deep mode only:** Pitch, Drums, Stems and the Piano's notes/piano roll show a placeholder while
Deep mode is off (the live guesses weren't reliable enough); the Piano's **Spectrum on keys** and
everything else, tempo included, work without it. Stem choices under **Listen to** are grayed out
while Deep is off.

**Tempo:** the Beat view's **Slowest / Fastest tempo** set the range the BPM is shown in (default
60–180): a fast song can read as half time, or the other way round, and the pulse and bar dots
follow. **Also show** puts the half-time and/or double-time reading beside the number.

**Song awareness:** the top bar shows what Spotify is playing (via MPRIS). Each new song resets
tempo, key, beats and loudness, and what was learned about a song (tempo, key, loudness) is
remembered in `~/.cache/visualizer/tracks.json`, so replays start right from the first second.

**How the guessing works:** the sound is first split into a tonal part and a percussive part
(harmonic/percussive separation). Drums and tempo use the percussive part; key, notes and pitch use
the tonal part. Kicks are confirmed only if their low end dies away quickly (bass notes ring on);
**Kick strictness** in the Drums settings tunes that. Tempo, key and chroma come from the
live analysis; notes and pitch come from Deep mode's models.

Musical analysis is approximate: tempo needs a few seconds to lock on, the bar's first beat is a
guess, pitch follows the most periodic sound (often bass or vocal), and drum lanes can mistake
bass notes for kicks and vocals for snares on dense mixes (per-drum sensitivity in its settings).

Every view's settings include **Glow** (strength comes from the theme) and **Trails** (phosphor
persistence; the theme's `trail_scale` multiplies it).

**Auto gain** (on by default in waveform, spectrum, spectrogram, oscilloscope, vectorscope) turns
loud songs down and quiet ones up, based on each song's loudness (LUFS), so visuals stay readable.
Settings → Auto gain sets the target and speed. Meters always show true levels.

The spectrogram defaults to **Loudest sounds only** + **Peaks only**: each moment is judged
against its own loudest frequency, and only spectral peaks are drawn, so notes show as sharp lines.
Switch to "Everything" for a classic spectrogram. Frequency axes default to **Mel**; "Log" gives
piano-like equal octaves.

Default presets (alphabetical = hotkey order): **Debug** (every view), **Main** (waveform + meter),
**Minimal**, **Musical** (the musical views), **Studio** (analysis views), and **Deep** (used by
Deep mode). New default presets are added once; deleting one sticks.

## Deep mode (Spotify)

The **Deep** button in the top bar (app sources only) routes the app's audio through the
visualizer and delays it by 6 s (Settings → Deep mode → Delay). With that head start, trained
models run on the GPU and every view still lines up with what you hear:

- **Demucs** splits the song into vocals, drums, bass, guitar, piano and other (**Stems** view).
  Settings → Deep mode → **Stems** picks the model: **6 stems** (default) or **4 stems** (no
  guitar/piano, lighter on the GPU); applies the next time Deep turns on
- **Drums** come from the drum stem alone, so bass and vocals no longer leak into the lanes
- **CREPE** tracks the vocal pitch on the vocal stem (**Pitch** view → Melody/vocals), drawn
  as note bars with the pitch curve on top
- **Basic Pitch** finds notes in every stem except drums (**Piano** roll); stems that are silent
  at the moment are skipped
- **Beat This!** finds beats and the real first beat of each bar (**Beat** view)

**With Easy Effects:** Easy Effects moves every app it processes back to itself, so it would undo
Deep mode's routing. Exclude Spotify in Easy Effects (its app list). While the visualizer is open
it then routes Spotify itself: Spotify → visualizer → Easy Effects → output, with no delay
normally and the Deep delay when Deep is on, so your effects still apply. With the visualizer
closed, an excluded Spotify skips Easy Effects. If something takes the app back, the Deep status
in the top bar turns red; hover it for what to do.

**Hear** (the switches under each lane name in the **Stems** module): listen to one separated
stem instead of the mix, in sync with the visuals; click again for the mix. Turning Deep on shows
a loading bar until the delayed sound starts.

**Piano roll:** scroll over it (or **Speed** in its settings) to change how fast it moves.
**Join gaps** and **Shortest note** steady the notes. **Chords**: notes that belong to the current
chord get a dot (on the roll and on the keys), the chord's name shows in the corner while it's
clear, and with **Color by: Part** chord notes take the chord's color. In Deep mode chords look
1.5 s ahead (File / Study: 4 s), so they change less and only show where the harmony is clear;
there they're found per beat, so quick changes (every two beats, or one) are caught. With
Color by: Part, notes split by part always show their part colors. **Beat and bar lines** mark
the beats (bar starts stronger, numbered in File / Study). In File / Study, **Notes fall toward
the keys** shows what's coming instead of what was played. The Beat view shows the current bar
and beat in File / Study.

**Pitch view** follows **Vocals**, the **Bass line**, the **Lead melody** (highest instrument
note), **Guitar** or **Piano** (6 stems), or a **Solo** instrument; Deep mode uses the separated stems. **Auto range** fits the
notes being played. **Vocals:** notes are decided on the pitch averaged over **Vibrato smoothing**
(about one vibrato cycle), using the Deep delay to look slightly ahead, so wide vibrato stays
one note; the tuner shows the vibrato depth. **Min confidence** is how sure the pitch tracker
must be before a point is drawn; with the vocal stem, very low values (~0.01–0.05) work best.

**Choosing what's shown where (Deep mode):**
- **Piano** (Notes mode): switch the **Vocals**, **Bass**, **Guitar**, **Piano** and **Other
  instruments** parts on or off (with Color by: Part, parts playing the same note at once split
  the note's column and the key into one stripe each), take vocal notes from the vocal pitch tracker (most accurate) or the note model, and
  **Color by** note or by part (part colors are the theme's `[stems]` colors).
- **Spectrum**, **Spectrogram**, **Oscilloscope** and the Piano's spectrum mode have **Listen to**:
  the whole mix, or just the vocals, drums, bass, guitar, piano or other instruments.
- Build the layout you want, save it as a preset, and pick it under Settings → Deep mode →
  **On Deep** (or keep the current layout).

Turning Deep on switches to the **Deep** preset (or the one chosen in Settings); turning it off restores Spotify's normal output
and your previous preset. Play/pause/skip are heard after the delay. The models live in
`~/.local/share/visualizer/venv` (about 6 GB; delete the folder to remove them). If the app
closes unexpectedly, Spotify falls back to its normal output on its own.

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
  The RMS bar and the Loudness view (LUFS) show how loud they actually are. To make the
  waveform readable, scroll over it to lower the gain or turn on **Auto gain** in its settings.
- The VU meter's 0 VU reference defaults to −18 dBFS (studio convention). Modern masters will pin
  it; raise the reference (e.g. −10) in its settings to keep the needles moving.
