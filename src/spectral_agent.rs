use nalgebra::DMatrix;
use serde::{Serialize, Deserialize};
use std::fmt;

/// Spectral coefficients representing agent state in frequency domain.
#[derive(Clone, Serialize, Deserialize)]
pub struct SpectralCoefficients {
    /// Complex-valued spectral coefficients.
    pub coefficients: Vec<num_complex::Complex64>,
    /// Frequencies corresponding to each coefficient.
    pub frequencies: Vec<f64>,
}

impl SpectralCoefficients {
    pub fn new(coefficients: Vec<num_complex::Complex64>, frequencies: Vec<f64>) -> Self {
        assert_eq!(coefficients.len(), frequencies.len(),
            "Coefficients and frequencies must have same length");
        Self { coefficients, frequencies }
    }

    pub fn zeros(n: usize) -> Self {
        Self {
            coefficients: vec![num_complex::Complex64::new(0.0, 0.0); n],
            frequencies: (0..n).map(|i| i as f64).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.coefficients.len()
    }

    pub fn is_empty(&self) -> bool {
        self.coefficients.is_empty()
    }

    /// Total spectral energy.
    pub fn energy(&self) -> f64 {
        self.coefficients.iter().map(|c| c.norm_sqr()).sum()
    }

    /// Get coefficient magnitude at given frequency index.
    pub fn magnitude_at(&self, idx: usize) -> f64 {
        self.coefficients.get(idx).map(|c| c.norm()).unwrap_or(0.0)
    }

    /// Reconstruct time-domain signal via inverse DFT.
    pub fn reconstruct(&self) -> Vec<f64> {
        let n = self.coefficients.len();
        if n == 0 { return vec![]; }
        let mut signal = vec![0.0; n];
        for t in 0..n {
            let mut val = 0.0;
            for k in 0..n {
                let angle = 2.0 * std::f64::consts::PI * k as f64 * t as f64 / n as f64;
                val += self.coefficients[k].re * angle.cos() - self.coefficients[k].im * angle.sin();
            }
            signal[t] = val / n as f64;
        }
        signal
    }

    /// Extract dominant frequency.
    pub fn dominant_frequency(&self) -> Option<(f64, f64)> {
        self.coefficients.iter().enumerate()
            .max_by(|(_, a), (_, b)| a.norm_sqr().partial_cmp(&b.norm_sqr()).unwrap())
            .map(|(i, c)| (self.frequencies[i], c.norm()))
    }
}

impl fmt::Debug for SpectralCoefficients {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpectralCoefficients")
            .field("len", &self.coefficients.len())
            .field("energy", &self.energy())
            .finish()
    }
}

/// Belief state in the frequency domain.
#[derive(Clone, Serialize, Deserialize)]
pub struct SpectralBelief {
    /// Spectral coefficients of the belief.
    pub coefficients: SpectralCoefficients,
    /// Covariance represented as diagonal spectral variances.
    pub spectral_variances: Vec<f64>,
    /// Timestamp of this belief.
    pub timestamp: f64,
}

impl SpectralBelief {
    pub fn new(coefficients: SpectralCoefficients, spectral_variances: Vec<f64>) -> Self {
        assert_eq!(coefficients.len(), spectral_variances.len());
        Self { coefficients, spectral_variances, timestamp: 0.0 }
    }

    pub fn zeros(n: usize) -> Self {
        Self {
            coefficients: SpectralCoefficients::zeros(n),
            spectral_variances: vec![1.0; n],
            timestamp: 0.0,
        }
    }

    /// Entropy of the belief (sum of log-variances).
    pub fn entropy(&self) -> f64 {
        self.spectral_variances.iter()
            .map(|v| 0.5 * (v + 1e-10).ln())
            .sum()
    }

    /// Total uncertainty (trace of spectral covariance).
    pub fn total_uncertainty(&self) -> f64 {
        self.spectral_variances.iter().sum()
    }

    /// Marginalize over a subset of frequencies.
    pub fn marginalize(&self, indices: &[usize]) -> SpectralBelief {
        let coeffs: Vec<_> = indices.iter().map(|&i| self.coefficients.coefficients[i]).collect();
        let freqs: Vec<_> = indices.iter().map(|&i| self.coefficients.frequencies[i]).collect();
        let vars: Vec<_> = indices.iter().map(|&i| self.spectral_variances[i]).collect();
        SpectralBelief {
            coefficients: SpectralCoefficients::new(coeffs, freqs),
            spectral_variances: vars,
            timestamp: self.timestamp,
        }
    }
}

/// The unified spectral agent.
///
/// State = spectral coefficients, belief = frequency-domain representation.
/// The entire update cycle operates in spectral space.
pub struct SpectralAgent {
    /// Unique agent identifier.
    pub id: String,
    /// Current belief state.
    pub belief: SpectralBelief,
    /// Laplacian matrix for spectral evolution.
    pub laplacian: DMatrix<f64>,
    /// History of belief energies.
    pub energy_history: Vec<f64>,
    /// Dequantization parameter ℏ (controls exploration vs exploitation).
    pub hbar: f64,
    /// Conservation ratio tracker.
    pub conservation_ratios: Vec<f64>,
}

impl SpectralAgent {
    /// Create a new spectral agent with n frequency bands.
    pub fn new(id: &str, n: usize) -> Self {
        let laplacian = Self::build_laplacian(n);
        Self {
            id: id.to_string(),
            belief: SpectralBelief::zeros(n),
            laplacian,
            energy_history: Vec::new(),
            hbar: 1.0,
            conservation_ratios: Vec::new(),
        }
    }

    /// Create agent with custom Laplacian.
    pub fn with_laplacian(id: &str, belief: SpectralBelief, laplacian: DMatrix<f64>) -> Self {
        Self {
            id: id.to_string(),
            belief,
            laplacian,
            energy_history: Vec::new(),
            hbar: 1.0,
            conservation_ratios: Vec::new(),
        }
    }

    /// Build a combinatorial Laplacian for a chain graph of size n.
    pub fn build_laplacian(n: usize) -> DMatrix<f64> {
        if n == 0 { return DMatrix::zeros(0, 0); }
        let mut l = DMatrix::zeros(n, n);
        for i in 0..n {
            let mut degree = 0.0;
            if i > 0 { l[(i, i - 1)] = -1.0; degree += 1.0; }
            if i < n - 1 { l[(i, i + 1)] = -1.0; degree += 1.0; }
            l[(i, i)] = degree;
        }
        l
    }

    /// Number of frequency bands.
    pub fn dim(&self) -> usize {
        self.belief.coefficients.len()
    }

    /// Record current energy.
    pub fn record_energy(&mut self) {
        self.energy_history.push(self.belief.coefficients.energy());
    }

    /// Compute conservation ratio (energy_after / energy_before).
    pub fn compute_conservation_ratio(&mut self, energy_before: f64, energy_after: f64) -> f64 {
        let ratio = if energy_before.abs() < 1e-15 { 1.0 } else { energy_after / energy_before };
        self.conservation_ratios.push(ratio);
        ratio
    }

    /// Reset belief to zero state.
    pub fn reset(&mut self) {
        let n = self.dim();
        self.belief = SpectralBelief::zeros(n);
        self.energy_history.clear();
        self.conservation_ratios.clear();
    }

    /// Merge belief with another agent's belief (spectral averaging).
    pub fn merge(&mut self, other: &SpectralBelief) {
        let n = self.dim();
        for i in 0..n {
            let my_var = self.belief.spectral_variances[i];
            let other_var = other.spectral_variances[i];
            let total_var = my_var + other_var;
            if total_var > 1e-15 {
                let w_self = other_var / total_var;
                let w_other = my_var / total_var;
                self.belief.coefficients.coefficients[i] = self.belief.coefficients.coefficients[i] * w_self
                    + other.coefficients.coefficients[i] * w_other;
                self.belief.spectral_variances[i] = 1.0 / (1.0 / my_var + 1.0 / other_var + 1e-15);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_spectral_coefficients_zeros() {
        let sc = SpectralCoefficients::zeros(5);
        assert_eq!(sc.len(), 5);
        assert_relative_eq!(sc.energy(), 0.0);
        assert!(sc.dominant_frequency().is_none() || sc.dominant_frequency().unwrap().1 < 1e-10);
    }

    #[test]
    fn test_spectral_coefficients_energy() {
        let coeffs = vec![
            num_complex::Complex64::new(1.0, 0.0),
            num_complex::Complex64::new(0.0, 1.0),
        ];
        let freqs = vec![0.0, 1.0];
        let sc = SpectralCoefficients::new(coeffs, freqs);
        assert_relative_eq!(sc.energy(), 2.0);
    }

    #[test]
    fn test_spectral_coefficients_dominant_frequency() {
        let coeffs = vec![
            num_complex::Complex64::new(0.5, 0.0),
            num_complex::Complex64::new(3.0, 4.0),
        ];
        let freqs = vec![0.0, 1.0];
        let sc = SpectralCoefficients::new(coeffs, freqs);
        let (freq, mag) = sc.dominant_frequency().unwrap();
        assert_relative_eq!(freq, 1.0);
        assert_relative_eq!(mag, 5.0);
    }

    #[test]
    fn test_spectral_belief_zeros() {
        let b = SpectralBelief::zeros(4);
        assert_eq!(b.coefficients.len(), 4);
        // entropy = sum of 0.5 * ln(1 + 1e-10) ≈ very small negative ≈ 0
        let ent = b.entropy();
        assert!(ent.abs() < 1.0, "entropy was {ent}");
    }

    #[test]
    fn test_spectral_belief_marginalize() {
        let mut b = SpectralBelief::zeros(4);
        b.coefficients.coefficients[0] = num_complex::Complex64::new(1.0, 0.0);
        b.coefficients.coefficients[2] = num_complex::Complex64::new(2.0, 0.0);
        let marg = b.marginalize(&[0, 2]);
        assert_eq!(marg.coefficients.len(), 2);
        assert_relative_eq!(marg.coefficients.coefficients[0].re, 1.0);
        assert_relative_eq!(marg.coefficients.coefficients[1].re, 2.0);
    }

    #[test]
    fn test_spectral_agent_new() {
        let agent = SpectralAgent::new("test", 5);
        assert_eq!(agent.dim(), 5);
        assert_eq!(agent.id, "test");
    }

    #[test]
    fn test_build_laplacian() {
        let l = SpectralAgent::build_laplacian(4);
        assert_eq!(l[(0, 0)], 1.0);
        assert_eq!(l[(1, 1)], 2.0);
        assert_eq!(l[(0, 1)], -1.0);
        assert_eq!(l[(3, 3)], 1.0);
    }

    #[test]
    fn test_record_energy() {
        let mut agent = SpectralAgent::new("test", 3);
        agent.record_energy();
        assert_eq!(agent.energy_history.len(), 1);
        assert_relative_eq!(agent.energy_history[0], 0.0);
    }

    #[test]
    fn test_conservation_ratio() {
        let mut agent = SpectralAgent::new("test", 3);
        let ratio = agent.compute_conservation_ratio(10.0, 9.5);
        assert_relative_eq!(ratio, 0.95);
    }

    #[test]
    fn test_agent_reset() {
        let mut agent = SpectralAgent::new("test", 3);
        agent.record_energy();
        agent.reset();
        assert!(agent.energy_history.is_empty());
        assert!(agent.conservation_ratios.is_empty());
    }

    #[test]
    fn test_merge_beliefs() {
        let mut agent = SpectralAgent::new("a", 2);
        agent.belief.coefficients.coefficients[0] = num_complex::Complex64::new(2.0, 0.0);
        agent.belief.spectral_variances[0] = 1.0;

        let mut other = SpectralBelief::zeros(2);
        other.coefficients.coefficients[0] = num_complex::Complex64::new(4.0, 0.0);
        other.spectral_variances[0] = 1.0;

        agent.merge(&other);
        // Both variances equal, so weighted average = (2+4)/2 = 3
        assert_relative_eq!(agent.belief.coefficients.coefficients[0].re, 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_reconstruct_roundtrip() {
        let n = 8;
        let signal: Vec<f64> = (0..n).map(|i| (2.0 * std::f64::consts::PI * i as f64 / n as f64).sin()).collect();
        // Forward DFT
        let mut coeffs = vec![num_complex::Complex64::new(0.0, 0.0); n];
        for k in 0..n {
            let mut re = 0.0;
            let mut im = 0.0;
            for t in 0..n {
                let angle = 2.0 * std::f64::consts::PI * k as f64 * t as f64 / n as f64;
                re += signal[t] * angle.cos();
                im -= signal[t] * angle.sin();
            }
            coeffs[k] = num_complex::Complex64::new(re, im);
        }
        let freqs: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let sc = SpectralCoefficients::new(coeffs, freqs);
        let reconstructed = sc.reconstruct();
        for i in 0..n {
            assert_relative_eq!(reconstructed[i], signal[i], epsilon = 1e-10);
        }
    }
}
