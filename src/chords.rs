//! Chord recognition: template matching on pitch-class profiles, with Viterbi smoothing so a
//! passing note doesn't flip the chord.

use crate::music::PITCH_CLASSES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Major,
    Minor,
    Dom7,
    Maj7,
    Min7,
    Dim,
    Sus4,
    Sus2,
}

impl Quality {
    fn intervals(self) -> &'static [usize] {
        match self {
            Quality::Major => &[0, 4, 7],
            Quality::Minor => &[0, 3, 7],
            Quality::Dom7 => &[0, 4, 7, 10],
            Quality::Maj7 => &[0, 4, 7, 11],
            Quality::Min7 => &[0, 3, 7, 10],
            Quality::Dim => &[0, 3, 6],
            Quality::Sus4 => &[0, 5, 7],
            Quality::Sus2 => &[0, 2, 7],
        }
    }

    fn suffix(self) -> &'static str {
        match self {
            Quality::Major => "",
            Quality::Minor => "m",
            Quality::Dom7 => "7",
            Quality::Maj7 => "maj7",
            Quality::Min7 => "m7",
            Quality::Dim => "dim",
            Quality::Sus4 => "sus4",
            Quality::Sus2 => "sus2",
        }
    }

    /// Richer chords need clearer evidence than plain triads.
    fn penalty(self) -> f32 {
        match self {
            Quality::Major | Quality::Minor => 0.0,
            Quality::Dom7 | Quality::Maj7 | Quality::Min7 => 0.04,
            Quality::Dim | Quality::Sus4 | Quality::Sus2 => 0.1,
        }
    }
}

const TRIADS: [Quality; 2] = [Quality::Major, Quality::Minor];
const ALL: [Quality; 8] =
    [Quality::Major, Quality::Minor, Quality::Dom7, Quality::Maj7, Quality::Min7, Quality::Dim, Quality::Sus4, Quality::Sus2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chord {
    pub root: usize,
    pub quality: Quality,
}

impl Chord {
    pub fn name(&self) -> String {
        format!("{}{}", PITCH_CLASSES[self.root], self.quality.suffix())
    }

    /// Pitch classes in the chord.
    pub fn tones(&self) -> impl Iterator<Item = usize> + '_ {
        self.quality.intervals().iter().map(|i| (self.root + i) % 12)
    }
}

/// Pitch-class profile for one time step.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChromaFrame {
    /// Chord instruments (any octave).
    pub treble: [f32; 12],
    /// Bass notes (any octave).
    pub bass: [f32; 12],
}

pub struct Settings {
    /// Allow 7th, dim and sus chords (else major/minor only).
    pub rich: bool,
    /// Viterbi bonus for keeping the same chord; higher = changes less often.
    pub stickiness: f32,
}

/// A recognized chord over frames `[start, end)` with its average match (0..~1.2).
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub chord: Chord,
    pub score: f32,
}

/// `detect`, then merge into spans: chords shorter than `min_frames` are absorbed by the
/// previous chord, and spans whose average match is below `min_score` are dropped (sections
/// without a clear chord show nothing rather than a guess).
pub fn spans(frames: &[ChromaFrame], settings: &Settings, min_frames: usize, min_score: f32) -> Vec<Span> {
    let per = detect(frames, settings);
    let mut out: Vec<Span> = Vec::new();
    for (i, c) in per.iter().enumerate() {
        let Some(c) = c else { continue };
        let sc = score(&frames[i], c);
        match out.last_mut() {
            Some(last) if last.chord == *c && last.end == i => {
                last.score = (last.score * (last.end - last.start) as f32 + sc) / (last.end - last.start + 1) as f32;
                last.end = i + 1;
            }
            _ => out.push(Span { start: i, end: i + 1, chord: *c, score: sc }),
        }
    }
    // Absorb chords that are too short into the previous one when they touch.
    let mut merged: Vec<Span> = Vec::new();
    for s in out {
        match merged.last_mut() {
            Some(last) if s.end - s.start < min_frames && last.end == s.start => last.end = s.end,
            _ => merged.push(s),
        }
    }
    merged.retain(|s| s.score >= min_score && s.end - s.start >= min_frames.min(2));
    merged
}

pub fn score(f: &ChromaFrame, c: &Chord) -> f32 {
    let norm = f.treble.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm < 1e-6 {
        return 0.0;
    }
    let tones = c.quality.intervals();
    let mut dot = 0.0;
    for (k, &i) in tones.iter().enumerate() {
        // Root and fifth matter most.
        let w = if k == 0 { 1.2 } else { 1.0 };
        dot += f.treble[(c.root + i) % 12] * w;
    }
    let cos = dot / (norm * (tones.len() as f32 + 0.44).sqrt());
    let bmax = f.bass.iter().copied().fold(0.0, f32::max);
    let bass = if bmax > 0.0 { f.bass[c.root] / bmax } else { 0.0 };
    cos + 0.25 * bass - c.quality.penalty()
}

/// Best chord per frame (None where there's too little harmony), smoothed over time.
pub fn detect(frames: &[ChromaFrame], settings: &Settings) -> Vec<Option<Chord>> {
    let qualities: &[Quality] = if settings.rich { &ALL } else { &TRIADS };
    let states: Vec<Chord> = (0..12).flat_map(|root| qualities.iter().map(move |&quality| Chord { root, quality })).collect();
    let n = states.len(); // the extra state `n` is "no chord"
    const NO_CHORD: f32 = 0.55;
    let silent = |f: &ChromaFrame| f.treble.iter().sum::<f32>() + f.bass.iter().sum::<f32>() < 1e-4;
    let mut acc = vec![0.0f32; n + 1];
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(frames.len());
    for f in frames {
        let obs: Vec<f32> = states.iter().map(|c| if silent(f) { 0.0 } else { score(f, c) }).chain([if silent(f) { 1.0 } else { NO_CHORD }]).collect();
        // Best previous state overall (for a change) vs staying (with a bonus).
        let (best_prev, best_val) = acc.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((n, 0.0));
        let mut next = vec![0.0; n + 1];
        let mut bp = vec![0usize; n + 1];
        for s in 0..=n {
            let stay = acc[s] + settings.stickiness;
            if stay >= best_val {
                (next[s], bp[s]) = (stay + obs[s], s);
            } else {
                (next[s], bp[s]) = (best_val + obs[s], best_prev);
            }
        }
        acc = next;
        back.push(bp);
    }
    // Trace back.
    let mut out = vec![None; frames.len()];
    let Some((mut s, _)) = acc.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1)) else { return out };
    for t in (0..frames.len()).rev() {
        out[t] = (s < n).then(|| states[s]);
        s = back[t][s];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(notes: &[usize], bass: usize) -> ChromaFrame {
        let mut f = ChromaFrame::default();
        for &n in notes {
            f.treble[n % 12] = 1.0;
        }
        f.bass[bass % 12] = 1.0;
        f
    }

    #[test]
    fn recognizes_progression() {
        let s = Settings { rich: true, stickiness: 0.15 };
        // C – Am7 – F – G7, four frames each.
        let mut frames = Vec::new();
        for (notes, bass) in [(&[0, 4, 7][..], 0), (&[9, 0, 4, 7][..], 9), (&[5, 9, 0][..], 5), (&[7, 11, 2, 5][..], 7)] {
            for _ in 0..4 {
                frames.push(frame(notes, bass));
            }
        }
        // One passing note in the middle of the C chord shouldn't change it.
        frames[1].treble[2] = 0.6;
        let names: Vec<String> = detect(&frames, &s).iter().map(|c| c.map_or("-".into(), |c| c.name())).collect();
        assert_eq!(names[0..4], ["C", "C", "C", "C"], "{names:?}");
        assert_eq!(names[4..8], ["Am7", "Am7", "Am7", "Am7"], "{names:?}");
        assert_eq!(names[8..12], ["F", "F", "F", "F"], "{names:?}");
        assert_eq!(names[12..16], ["G7", "G7", "G7", "G7"], "{names:?}");
    }
}

