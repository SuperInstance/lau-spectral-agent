use crate::spectral_agent::SpectralAgent;

/// Tracks conservation ratios during spectral updates and verifies invariants.
pub struct SpectralConservationTracker {
    /// History of conservation ratios.
    pub ratio_history: Vec<f64>,
    /// Tolerance for conservation verification.
    pub tolerance: f64,
    /// Cumulative energy drift.
    pub cumulative_drift: f64,
}

impl SpectralConservationTracker {
    pub fn new(tolerance: f64) -> Self {
        Self {
            ratio_history: Vec::new(),
            tolerance,
            cumulative_drift: 0.0,
        }
    }

    /// Record a conservation ratio and return whether it's within tolerance.
    pub fn record_ratio(&mut self, energy_before: f64, energy_after: f64) -> bool {
        let ratio = if energy_before.abs() < 1e-15 { 1.0 } else { energy_after / energy_before };
        self.ratio_history.push(ratio);
        self.cumulative_drift += (ratio - 1.0).abs();
        (ratio - 1.0).abs() < self.tolerance
    }

    /// Check if spectral energy is conserved (ratio ≈ 1).
    pub fn verify_conservation(&self, ratio: f64) -> bool {
        (ratio - 1.0).abs() < self.tolerance
    }

    /// Verify Parseval's theorem: sum of squared time-domain samples = sum of squared spectral coefficients / n.
    pub fn verify_parseval(signal: &[f64], spectral_coeffs: &[num_complex::Complex64]) -> bool {
        let time_energy: f64 = signal.iter().map(|s| s * s).sum();
        let n = spectral_coeffs.len().max(1) as f64;
        let spectral_energy: f64 = spectral_coeffs.iter().map(|c| c.norm_sqr()).sum::<f64>() / n;
        let ratio = if time_energy.abs() < 1e-15 { 1.0 } else { spectral_energy / time_energy };
        (ratio - 1.0).abs() < 0.01 // 1% tolerance for numerical error
    }

    /// Track energy across an agent update cycle.
    pub fn track_update<F>(&mut self, agent: &mut SpectralAgent, update_fn: F) -> UpdateReport
    where
        F: FnOnce(&mut SpectralAgent),
    {
        let energy_before = agent.belief.coefficients.energy();
        update_fn(agent);
        let energy_after = agent.belief.coefficients.energy();
        let ratio = if energy_before.abs() < 1e-15 { 1.0 } else { energy_after / energy_before };
        let conserved = self.record_ratio(energy_before, energy_after);

        UpdateReport {
            energy_before,
            energy_after,
            ratio,
            conserved,
            cumulative_drift: self.cumulative_drift,
        }
    }

    /// Mean conservation ratio across all recorded updates.
    pub fn mean_ratio(&self) -> f64 {
        if self.ratio_history.is_empty() { return 1.0; }
        self.ratio_history.iter().sum::<f64>() / self.ratio_history.len() as f64
    }

    /// Maximum deviation from conservation.
    pub fn max_deviation(&self) -> f64 {
        self.ratio_history.iter()
            .map(|r| (r - 1.0).abs())
            .fold(0.0, f64::max)
    }

    /// Reset tracking history.
    pub fn reset(&mut self) {
        self.ratio_history.clear();
        self.cumulative_drift = 0.0;
    }
}

/// Report from a tracked update.
#[derive(Debug, Clone)]
pub struct UpdateReport {
    pub energy_before: f64,
    pub energy_after: f64,
    pub ratio: f64,
    pub conserved: bool,
    pub cumulative_drift: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_record_ratio_conserved() {
        let mut tracker = SpectralConservationTracker::new(0.1);
        let ok = tracker.record_ratio(10.0, 10.0);
        assert!(ok);
        assert_relative_eq!(tracker.ratio_history[0], 1.0);
    }

    #[test]
    fn test_record_ratio_violated() {
        let mut tracker = SpectralConservationTracker::new(0.1);
        let ok = tracker.record_ratio(10.0, 8.0);
        assert!(!ok);
    }

    #[test]
    fn test_cumulative_drift() {
        let mut tracker = SpectralConservationTracker::new(1.0);
        tracker.record_ratio(10.0, 9.0); // drift = 0.1
        tracker.record_ratio(10.0, 11.0); // drift = 0.1
        assert_relative_eq!(tracker.cumulative_drift, 0.2, epsilon = 1e-10);
    }

    #[test]
    fn test_verify_conservation() {
        let tracker = SpectralConservationTracker::new(0.05);
        assert!(tracker.verify_conservation(1.01));
        assert!(!tracker.verify_conservation(1.1));
    }

    #[test]
    fn test_verify_parseval() {
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let coeffs = crate::spectral_observation::SpectralObservation::dft(&signal);
        let coeff_vec: Vec<_> = coeffs.coefficients;
        assert!(SpectralConservationTracker::verify_parseval(&signal, &coeff_vec));
    }

    #[test]
    fn test_track_update() {
        let mut tracker = SpectralConservationTracker::new(0.1);
        let mut agent = SpectralAgent::new("test", 3);
        agent.belief.coefficients.coefficients[0] = num_complex::Complex64::new(1.0, 0.0);

        let report = tracker.track_update(&mut agent, |a| {
            a.belief.coefficients.coefficients[0] = num_complex::Complex64::new(2.0, 0.0);
        });

        assert_relative_eq!(report.energy_before, 1.0);
        assert_relative_eq!(report.energy_after, 4.0);
        assert_relative_eq!(report.ratio, 4.0);
        assert!(!report.conserved);
    }

    #[test]
    fn test_mean_ratio() {
        let mut tracker = SpectralConservationTracker::new(1.0);
        tracker.record_ratio(10.0, 10.0);
        tracker.record_ratio(10.0, 11.0);
        assert_relative_eq!(tracker.mean_ratio(), 1.05);
    }

    #[test]
    fn test_max_deviation() {
        let mut tracker = SpectralConservationTracker::new(1.0);
        tracker.record_ratio(10.0, 10.0);
        tracker.record_ratio(10.0, 8.0);
        tracker.record_ratio(10.0, 9.0);
        assert_relative_eq!(tracker.max_deviation(), 0.2);
    }

    #[test]
    fn test_reset() {
        let mut tracker = SpectralConservationTracker::new(0.1);
        tracker.record_ratio(10.0, 10.0);
        tracker.reset();
        assert!(tracker.ratio_history.is_empty());
        assert_relative_eq!(tracker.cumulative_drift, 0.0);
    }

    #[test]
    fn test_zero_energy_ratio() {
        let mut tracker = SpectralConservationTracker::new(0.1);
        let ok = tracker.record_ratio(0.0, 0.0);
        assert!(ok); // should handle gracefully
    }
}
