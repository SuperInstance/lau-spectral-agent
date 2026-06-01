use crate::spectral_agent::SpectralCoefficients;

/// Observation in the spectral domain — FFT of sensor data.
#[derive(Clone, Debug)]
pub struct SpectralObservation {
    /// Raw spectral data from FFT.
    pub spectral_data: SpectralCoefficients,
    /// Observation timestamp.
    pub timestamp: f64,
    /// Noise floor estimate.
    pub noise_floor: f64,
}

impl SpectralObservation {
    /// Create from raw time-domain signal via DFT.
    pub fn from_signal(signal: &[f64], timestamp: f64) -> Self {
        let coeffs = Self::dft(signal);
        let energy: f64 = coeffs.coefficients.iter().map(|c| c.norm_sqr()).sum();
        let n = coeffs.len().max(1);
        let noise_floor = energy / n as f64 * 0.01;
        Self {
            spectral_data: coeffs,
            timestamp,
            noise_floor,
        }
    }

    /// Discrete Fourier Transform.
    pub fn dft(signal: &[f64]) -> SpectralCoefficients {
        let n = signal.len();
        let mut coefficients = Vec::with_capacity(n);
        let frequencies: Vec<f64> = (0..n).map(|k| k as f64).collect();

        for k in 0..n {
            let mut re = 0.0;
            let mut im = 0.0;
            for t in 0..n {
                let angle = 2.0 * std::f64::consts::PI * k as f64 * t as f64 / n as f64;
                re += signal[t] * angle.cos();
                im -= signal[t] * angle.sin();
            }
            coefficients.push(num_complex::Complex64::new(re, im));
        }
        SpectralCoefficients::new(coefficients, frequencies)
    }

    /// Inverse DFT to time domain.
    pub fn idft(coeffs: &SpectralCoefficients) -> Vec<f64> {
        coeffs.reconstruct()
    }

    /// Filter coefficients below noise floor.
    pub fn denoise(&self) -> SpectralObservation {
        let mut denoised = self.clone();
        for c in denoised.spectral_data.coefficients.iter_mut() {
            if c.norm() < self.noise_floor {
                *c = num_complex::Complex64::new(0.0, 0.0);
            }
        }
        denoised
    }

    /// Extract signal-to-noise ratio.
    pub fn snr(&self) -> f64 {
        let signal_energy: f64 = self.spectral_data.coefficients.iter()
            .filter(|c| c.norm() >= self.noise_floor)
            .map(|c| c.norm_sqr())
            .sum();
        let noise_energy = self.noise_floor.powi(2) * self.spectral_data.len() as f64;
        if noise_energy < 1e-15 { return f64::MAX; }
        signal_energy / noise_energy
    }
}

/// Extracts harmonics from spectral observations.
pub struct HarmonicExtractor {
    /// Maximum number of harmonics to extract.
    pub max_harmonics: usize,
    /// Minimum magnitude threshold.
    pub magnitude_threshold: f64,
}

impl HarmonicExtractor {
    pub fn new(max_harmonics: usize, magnitude_threshold: f64) -> Self {
        Self { max_harmonics, magnitude_threshold }
    }

    /// Extract dominant harmonics from spectral data.
    pub fn extract(&self, obs: &SpectralObservation) -> Vec<(usize, f64, num_complex::Complex64)> {
        let mut indexed: Vec<_> = obs.spectral_data.coefficients.iter().enumerate()
            .filter(|(_, c)| c.norm() >= self.magnitude_threshold)
            .map(|(i, c)| (i, obs.spectral_data.frequencies[i], c.norm_sqr(), *c))
            .collect();
        indexed.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        indexed.truncate(self.max_harmonics);
        indexed.into_iter().map(|(i, freq, _, c)| (i, freq, c)).collect()
    }

    /// Extract fundamental frequency and its harmonics.
    pub fn extract_harmonic_series(&self, obs: &SpectralObservation) -> Option<(f64, Vec<num_complex::Complex64>)> {
        let harmonics = self.extract(obs);
        if harmonics.is_empty() { return None; }
        let fundamental_freq = harmonics[0].1;
        let fundamental_idx = harmonics[0].0;
        let _max_harmonic = fundamental_idx * self.max_harmonics;
        let series: Vec<num_complex::Complex64> = (1..=self.max_harmonics)
            .filter_map(|h| {
                let idx = fundamental_idx * h;
                if idx < obs.spectral_data.len() {
                    Some(obs.spectral_data.coefficients[idx])
                } else {
                    None
                }
            })
            .collect();
        Some((fundamental_freq, series))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_dft_dc_signal() {
        let signal = vec![1.0, 1.0, 1.0, 1.0];
        let obs = SpectralObservation::from_signal(&signal, 0.0);
        // DC component should be 4.0
        assert_relative_eq!(obs.spectral_data.coefficients[0].re, 4.0);
        // All other components should be ~0
        for k in 1..4 {
            assert!(obs.spectral_data.coefficients[k].norm() < 1e-10);
        }
    }

    #[test]
    fn test_dft_idft_roundtrip() {
        let signal: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 3.0, 2.0];
        let coeffs = SpectralObservation::dft(&signal);
        let reconstructed = SpectralObservation::idft(&coeffs);
        for i in 0..signal.len() {
            assert_relative_eq!(reconstructed[i], signal[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_dft_sine_wave() {
        let n = 16;
        let signal: Vec<f64> = (0..n).map(|t| (2.0 * std::f64::consts::PI * t as f64 / n as f64).sin()).collect();
        let obs = SpectralObservation::from_signal(&signal, 0.0);
        // k=1 should have large magnitude (imaginary part)
        let k1_mag = obs.spectral_data.coefficients[1].norm();
        assert!(k1_mag > 5.0);
    }

    #[test]
    fn test_denoise() {
        let signal = vec![1.0, 0.0, 0.0, 0.0];
        let mut obs = SpectralObservation::from_signal(&signal, 0.0);
        obs.noise_floor = 2.0;
        let denoised = obs.denoise();
        // All coefficients should be zero since all have magnitude < 2.0
        let energy: f64 = denoised.spectral_data.coefficients.iter().map(|c| c.norm_sqr()).sum();
        assert_relative_eq!(energy, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_snr() {
        let signal = vec![10.0, 10.0, 10.0, 10.0];
        let obs = SpectralObservation::from_signal(&signal, 0.0);
        let snr = obs.snr();
        assert!(snr > 1.0);
    }

    #[test]
    fn test_harmonic_extractor() {
        let n = 32;
        let signal: Vec<f64> = (0..n).map(|t| {
            (2.0 * std::f64::consts::PI * t as f64 / n as f64).sin()
            + 0.5 * (4.0 * std::f64::consts::PI * t as f64 / n as f64).sin()
        }).collect();
        let obs = SpectralObservation::from_signal(&signal, 0.0);
        let extractor = HarmonicExtractor::new(3, 0.1);
        let harmonics = extractor.extract(&obs);
        assert!(!harmonics.is_empty());
        assert!(harmonics.len() <= 3);
    }

    #[test]
    fn test_harmonic_series() {
        let n = 64;
        let signal: Vec<f64> = (0..n).map(|t| {
            (2.0 * std::f64::consts::PI * t as f64 / n as f64).sin()
        }).collect();
        let obs = SpectralObservation::from_signal(&signal, 0.0);
        let extractor = HarmonicExtractor::new(5, 1.0);
        let result = extractor.extract_harmonic_series(&obs);
        assert!(result.is_some());
    }

    #[test]
    fn test_from_signal_timestamp() {
        let signal = vec![1.0, 2.0, 3.0];
        let obs = SpectralObservation::from_signal(&signal, 42.5);
        assert_relative_eq!(obs.timestamp, 42.5);
    }
}
