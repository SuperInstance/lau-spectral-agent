use crate::spectral_agent::{SpectralBelief, SpectralCoefficients};

/// Spectral controller — projects onto desired frequency band, filters via Laplacian.
pub struct SpectralController {
    /// Band-pass frequency range (low, high).
    pub band: (f64, f64),
    /// Control gain.
    pub gain: f64,
}

impl SpectralController {
    pub fn new(low_freq: f64, high_freq: f64, gain: f64) -> Self {
        Self { band: (low_freq, high_freq), gain }
    }

    /// Band-pass filter: keep only coefficients within [low, high] frequency range.
    pub fn bandpass(&self, coeffs: &SpectralCoefficients) -> SpectralCoefficients {
        let filtered: Vec<num_complex::Complex64> = coeffs.coefficients.iter()
            .zip(coeffs.frequencies.iter())
            .map(|(c, f)| {
                if *f >= self.band.0 && *f <= self.band.1 {
                    *c
                } else {
                    num_complex::Complex64::new(0.0, 0.0)
                }
            })
            .collect();
        SpectralCoefficients::new(filtered, coeffs.frequencies.clone())
    }

    /// Low-pass filter: keep coefficients below cutoff.
    pub fn lowpass(coeffs: &SpectralCoefficients, cutoff: f64) -> SpectralCoefficients {
        let filtered: Vec<num_complex::Complex64> = coeffs.coefficients.iter()
            .zip(coeffs.frequencies.iter())
            .map(|(c, f)| {
                if *f <= cutoff { *c } else { num_complex::Complex64::new(0.0, 0.0) }
            })
            .collect();
        SpectralCoefficients::new(filtered, coeffs.frequencies.clone())
    }

    /// High-pass filter: keep coefficients above cutoff.
    pub fn highpass(coeffs: &SpectralCoefficients, cutoff: f64) -> SpectralCoefficients {
        let filtered: Vec<num_complex::Complex64> = coeffs.coefficients.iter()
            .zip(coeffs.frequencies.iter())
            .map(|(c, f)| {
                if *f >= cutoff { *c } else { num_complex::Complex64::new(0.0, 0.0) }
            })
            .collect();
        SpectralCoefficients::new(filtered, coeffs.frequencies.clone())
    }

    /// Laplacian smoothing: apply one step of diffusion.
    pub fn laplacian_smooth(coeffs: &SpectralCoefficients, eigenvalues: &[f64], alpha: f64) -> SpectralCoefficients {
        let smoothed: Vec<num_complex::Complex64> = coeffs.coefficients.iter()
            .zip(eigenvalues.iter())
            .map(|(c, lambda)| c * (-alpha * lambda).exp())
            .collect();
        SpectralCoefficients::new(smoothed, coeffs.frequencies.clone())
    }

    /// Compute control action: error = desired - current, projected onto band.
    pub fn compute_control(
        &self,
        current: &SpectralBelief,
        desired: &SpectralCoefficients,
    ) -> SpectralCoefficients {
        let mut control = Vec::with_capacity(current.coefficients.len());
        for i in 0..current.coefficients.len() {
            let error = desired.coefficients[i] - current.coefficients.coefficients[i];
            let freq = current.coefficients.frequencies[i];
            if freq >= self.band.0 && freq <= self.band.1 {
                control.push(error * self.gain);
            } else {
                control.push(num_complex::Complex64::new(0.0, 0.0));
            }
        }
        SpectralCoefficients::new(control, current.coefficients.frequencies.clone())
    }

    /// Apply control to belief.
    pub fn apply_control(&self, belief: &mut SpectralBelief, control: &SpectralCoefficients) {
        for i in 0..belief.coefficients.len() {
            belief.coefficients.coefficients[i] += control.coefficients[i];
        }
    }

    /// Notch filter: remove specific frequency.
    pub fn notch_filter(coeffs: &SpectralCoefficients, notch_freq: f64, bandwidth: f64) -> SpectralCoefficients {
        let filtered: Vec<num_complex::Complex64> = coeffs.coefficients.iter()
            .zip(coeffs.frequencies.iter())
            .map(|(c, f)| {
                if (*f - notch_freq).abs() < bandwidth {
                    num_complex::Complex64::new(0.0, 0.0)
                } else {
                    *c
                }
            })
            .collect();
        SpectralCoefficients::new(filtered, coeffs.frequencies.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_bandpass_filter() {
        let coeffs = SpectralCoefficients::new(
            vec![
                num_complex::Complex64::new(1.0, 0.0),
                num_complex::Complex64::new(2.0, 0.0),
                num_complex::Complex64::new(3.0, 0.0),
                num_complex::Complex64::new(4.0, 0.0),
            ],
            vec![0.0, 1.0, 2.0, 3.0],
        );
        let ctrl = SpectralController::new(1.0, 2.0, 1.0);
        let filtered = ctrl.bandpass(&coeffs);
        assert_relative_eq!(filtered.coefficients[0].re, 0.0);
        assert_relative_eq!(filtered.coefficients[1].re, 2.0);
        assert_relative_eq!(filtered.coefficients[2].re, 3.0);
        assert_relative_eq!(filtered.coefficients[3].re, 0.0);
    }

    #[test]
    fn test_lowpass() {
        let coeffs = SpectralCoefficients::new(
            vec![num_complex::Complex64::new(1.0, 0.0); 4],
            vec![0.0, 1.0, 2.0, 3.0],
        );
        let filtered = SpectralController::lowpass(&coeffs, 1.0);
        assert_relative_eq!(filtered.coefficients[0].re, 1.0);
        assert_relative_eq!(filtered.coefficients[1].re, 1.0);
        assert_relative_eq!(filtered.coefficients[2].re, 0.0);
    }

    #[test]
    fn test_highpass() {
        let coeffs = SpectralCoefficients::new(
            vec![num_complex::Complex64::new(1.0, 0.0); 4],
            vec![0.0, 1.0, 2.0, 3.0],
        );
        let filtered = SpectralController::highpass(&coeffs, 2.0);
        assert_relative_eq!(filtered.coefficients[0].re, 0.0);
        assert_relative_eq!(filtered.coefficients[2].re, 1.0);
        assert_relative_eq!(filtered.coefficients[3].re, 1.0);
    }

    #[test]
    fn test_laplacian_smooth() {
        let coeffs = SpectralCoefficients::new(
            vec![num_complex::Complex64::new(1.0, 0.0); 3],
            vec![0.0, 1.0, 2.0],
        );
        let eigenvalues = vec![0.0, 1.0, 2.0];
        let smoothed = SpectralController::laplacian_smooth(&coeffs, &eigenvalues, 1.0);
        assert_relative_eq!(smoothed.coefficients[0].re, 1.0);
        assert!(smoothed.coefficients[1].re < 1.0);
        assert!(smoothed.coefficients[2].re < smoothed.coefficients[1].re);
    }

    #[test]
    fn test_compute_control() {
        let ctrl = SpectralController::new(0.0, 100.0, 0.5);
        let mut belief = SpectralBelief::zeros(3);
        belief.coefficients.coefficients[0] = num_complex::Complex64::new(1.0, 0.0);
        let mut desired = SpectralCoefficients::zeros(3);
        desired.coefficients[0] = num_complex::Complex64::new(3.0, 0.0);
        let control = ctrl.compute_control(&belief, &desired);
        // error = 3 - 1 = 2, gain = 0.5, control = 1.0
        assert_relative_eq!(control.coefficients[0].re, 1.0);
    }

    #[test]
    fn test_apply_control() {
        let ctrl = SpectralController::new(0.0, 100.0, 1.0);
        let mut belief = SpectralBelief::zeros(2);
        let mut control = SpectralCoefficients::zeros(2);
        control.coefficients[0] = num_complex::Complex64::new(5.0, 0.0);
        ctrl.apply_control(&mut belief, &control);
        assert_relative_eq!(belief.coefficients.coefficients[0].re, 5.0);
    }

    #[test]
    fn test_notch_filter() {
        let coeffs = SpectralCoefficients::new(
            vec![
                num_complex::Complex64::new(1.0, 0.0),
                num_complex::Complex64::new(2.0, 0.0),
                num_complex::Complex64::new(3.0, 0.0),
            ],
            vec![0.0, 1.0, 2.0],
        );
        let filtered = SpectralController::notch_filter(&coeffs, 1.0, 0.5);
        assert_relative_eq!(filtered.coefficients[0].re, 1.0);
        assert_relative_eq!(filtered.coefficients[1].re, 0.0);
        assert_relative_eq!(filtered.coefficients[2].re, 3.0);
    }
}
