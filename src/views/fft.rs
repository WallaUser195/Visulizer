//! Windowed FFT magnitude analysis shared by the spectrum and spectrogram views.

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

pub const MIN_LOG2: u32 = 9; // 512
pub const MAX_LOG2: u32 = 15; // 32768

pub struct Analyzer {
    pub size: usize,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    buf: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    /// Scale so a full-scale sine reads 0 dB at its peak bin.
    norm: f32,
}

impl Analyzer {
    pub fn new(size: usize) -> Self {
        let fft = FftPlanner::new().plan_fft_forward(size);
        // 4-term Blackman–Harris: ~92 dB sidelobes, so quiet detail isn't buried in leakage.
        let n = size as f32;
        let window: Vec<f32> = (0..size)
            .map(|i| {
                let x = 2.0 * std::f32::consts::PI * i as f32 / n;
                0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
            })
            .collect();
        let norm = 2.0 / window.iter().sum::<f32>();
        let scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        Analyzer { size, fft, window, buf: vec![Complex::default(); size], scratch, norm }
    }

    /// Bin magnitudes in dBFS (`size / 2 + 1` values) from exactly `size` input samples.
    pub fn magnitudes_db(&mut self, input: impl Iterator<Item = f32>, out: &mut Vec<f32>) {
        for (i, (b, x)) in self.buf.iter_mut().zip(input.chain(std::iter::repeat(0.0))).enumerate() {
            *b = Complex::new(x * self.window[i], 0.0);
        }
        self.fft.process_with_scratch(&mut self.buf, &mut self.scratch);
        out.clear();
        out.extend(self.buf[..=self.size / 2].iter().map(|c| 20.0 * (c.norm() * self.norm).max(1e-9).log10()));
    }
}

/// Value of a magnitude spectrum (dB per bin) over the frequency span `f0..f1`: the loudest bin
/// inside it, or linear interpolation at the center when the span falls between bins.
pub fn span_db(mags: &[f32], bin_hz: f32, f0: f32, f1: f32) -> f32 {
    let b0 = f0 / bin_hz;
    let b1 = f1 / bin_hz;
    let first = b0.ceil() as usize;
    let last = (b1.floor() as usize).min(mags.len().saturating_sub(1));
    if first <= last {
        mags[first..=last].iter().copied().fold(f32::MIN, f32::max)
    } else {
        let c = 0.5 * (b0 + b1);
        let i = (c.floor() as usize).min(mags.len().saturating_sub(2));
        let f = (c - i as f32).clamp(0.0, 1.0);
        mags[i] + (mags[i + 1] - mags[i]) * f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sine_reads_zero_db() {
        let n = 4096;
        let rate = 48_000.0;
        let bin = 64.0; // exactly on a bin
        let f = bin * rate / n as f32;
        let mut a = Analyzer::new(n);
        let mut out = Vec::new();
        a.magnitudes_db((0..n).map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / rate).sin()), &mut out);
        assert!((out[bin as usize]).abs() < 0.1, "peak bin = {} dB", out[bin as usize]);
        assert!(out[bin as usize + 20] < -80.0);
    }
}
