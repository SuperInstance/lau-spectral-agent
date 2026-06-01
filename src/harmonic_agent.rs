use crate::spectral_agent::SpectralAgent;

/// Harmonic agent — an agent whose behavior IS a harmonic on the group manifold.
///
/// The state evolves as a pure harmonic: c_k(t) = c_k(0) * e^{iω_k t}
/// where ω_k are the natural frequencies of the group manifold.
pub struct HarmonicAgent {
    /// Base spectral agent.
    pub agent: SpectralAgent,
    /// Natural frequencies for each mode.
    pub natural_frequencies: Vec<f64>,
    /// Phase offsets.
    pub phases: Vec<f64>,
    /// Amplitudes.
    pub amplitudes: Vec<f64>,
}

impl HarmonicAgent {
    /// Create a harmonic agent with given natural frequencies.
    pub fn new(id: &str, natural_frequencies: Vec<f64>) -> Self {
        let n = natural_frequencies.len();
        let mut agent = SpectralAgent::new(id, n);
        let amplitudes = vec![1.0; n];
        let phases = vec![0.0; n];

        // Initialize coefficients as harmonics
        for i in 0..n {
            agent.belief.coefficients.coefficients[i] = num_complex::Complex64::from_polar(
                amplitudes[i],
                phases[i],
            );
        }

        Self { agent, natural_frequencies, phases, amplitudes }
    }

    /// Create with custom amplitudes and phases.
    pub fn with_modes(id: &str, frequencies: Vec<f64>, amplitudes: Vec<f64>, phases: Vec<f64>) -> Self {
        let n = frequencies.len();
        let mut agent = SpectralAgent::new(id, n);
        for i in 0..n {
            agent.belief.coefficients.coefficients[i] = num_complex::Complex64::from_polar(amplitudes[i], phases[i]);
        }
        Self { agent, natural_frequencies: frequencies, phases, amplitudes }
    }

    /// Evolve harmonically: c_k(t) = A_k * e^{i(ω_k t + φ_k)}
    pub fn evolve(&mut self, t: f64) {
        for i in 0..self.natural_frequencies.len() {
            let phase = self.phases[i] + self.natural_frequencies[i] * t;
            self.agent.belief.coefficients.coefficients[i] =
                num_complex::Complex64::from_polar(self.amplitudes[i], phase);
        }
        self.agent.record_energy();
    }

    /// Compute instantaneous frequency (rate of phase change).
    pub fn instantaneous_frequency(&self, mode: usize) -> f64 {
        self.natural_frequencies.get(mode).copied().unwrap_or(0.0)
    }

    /// Resonance energy: how much energy is concentrated at the natural frequencies.
    pub fn resonance_energy(&self) -> f64 {
        self.amplitudes.iter().map(|a| a * a).sum()
    }

    /// Check if mode is in resonance (amplitude above threshold).
    pub fn is_resonant(&self, mode: usize, threshold: f64) -> bool {
        self.amplitudes.get(mode).map(|a| *a > threshold).unwrap_or(false)
    }

    /// Damp a specific mode.
    pub fn damp_mode(&mut self, mode: usize, factor: f64) {
        if mode < self.amplitudes.len() {
            self.amplitudes[mode] *= factor;
        }
    }

    /// Excite a specific mode.
    pub fn excite_mode(&mut self, mode: usize, factor: f64) {
        if mode < self.amplitudes.len() {
            self.amplitudes[mode] *= factor;
        }
    }

    /// Compute group velocity (derivative of frequency w.r.t. wavenumber).
    pub fn group_velocity(&self) -> Vec<f64> {
        let mut velocities = Vec::with_capacity(self.natural_frequencies.len());
        for i in 1..self.natural_frequencies.len() {
            let dk = 1.0;
            velocities.push((self.natural_frequencies[i] - self.natural_frequencies[i-1]) / dk);
        }
        velocities
    }

    /// Superpose with another harmonic agent.
    pub fn superpose(&mut self, other: &HarmonicAgent) {
        let n = self.agent.dim().min(other.agent.dim());
        for i in 0..n {
            self.agent.belief.coefficients.coefficients[i] =
                self.agent.belief.coefficients.coefficients[i] + other.agent.belief.coefficients.coefficients[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_harmonic_agent_creation() {
        let ha = HarmonicAgent::new("h1", vec![1.0, 2.0, 3.0]);
        assert_eq!(ha.natural_frequencies.len(), 3);
        assert_relative_eq!(ha.resonance_energy(), 3.0);
    }

    #[test]
    fn test_harmonic_evolution() {
        let mut ha = HarmonicAgent::new("h1", vec![1.0]);
        ha.evolve(std::f64::consts::PI);
        // After π radians, phase = 0 + 1*π = π
        let coeff = ha.agent.belief.coefficients.coefficients[0];
        assert_relative_eq!(coeff.re, -1.0, epsilon = 1e-10);
        assert_relative_eq!(coeff.im, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_energy_conservation_during_evolution() {
        let mut ha = HarmonicAgent::new("h1", vec![1.0, 2.0, 3.0]);
        let energy_0 = ha.resonance_energy();
        ha.evolve(1.0);
        let energy_1 = ha.resonance_energy();
        assert_relative_eq!(energy_0, energy_1);
    }

    #[test]
    fn test_is_resonant() {
        let ha = HarmonicAgent::with_modes("h1",
            vec![1.0, 2.0],
            vec![0.5, 1.5],
            vec![0.0, 0.0],
        );
        assert!(!ha.is_resonant(0, 1.0));
        assert!(ha.is_resonant(1, 1.0));
    }

    #[test]
    fn test_damp_mode() {
        let mut ha = HarmonicAgent::new("h1", vec![1.0, 2.0]);
        ha.damp_mode(0, 0.5);
        assert_relative_eq!(ha.amplitudes[0], 0.5);
        assert_relative_eq!(ha.amplitudes[1], 1.0);
    }

    #[test]
    fn test_excite_mode() {
        let mut ha = HarmonicAgent::new("h1", vec![1.0, 2.0]);
        ha.excite_mode(1, 3.0);
        assert_relative_eq!(ha.amplitudes[0], 1.0);
        assert_relative_eq!(ha.amplitudes[1], 3.0);
    }

    #[test]
    fn test_group_velocity() {
        let ha = HarmonicAgent::new("h1", vec![1.0, 3.0, 6.0]);
        let gv = ha.group_velocity();
        assert_eq!(gv.len(), 2);
        assert_relative_eq!(gv[0], 2.0);
        assert_relative_eq!(gv[1], 3.0);
    }

    #[test]
    fn test_superpose() {
        let mut ha1 = HarmonicAgent::new("h1", vec![1.0]);
        let ha2 = HarmonicAgent::new("h2", vec![1.0]);
        // Both start with amplitude 1, phase 0 → coeff = 1+0i
        ha1.superpose(&ha2);
        let coeff = ha1.agent.belief.coefficients.coefficients[0];
        assert_relative_eq!(coeff.re, 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_with_modes_custom() {
        let ha = HarmonicAgent::with_modes("h1",
            vec![0.5, 1.0],
            vec![2.0, 0.5],
            vec![0.0, std::f64::consts::PI / 2.0],
        );
        assert_relative_eq!(ha.amplitudes[0], 2.0);
        assert_relative_eq!(ha.phases[1], std::f64::consts::PI / 2.0);
    }
}
