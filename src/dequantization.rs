use crate::spectral_agent::SpectralAgent;

/// Dequantization controller — tunes ℏ parameter for exploration vs exploitation.
///
/// In the spectral agent framework, ℏ controls the rate of variance growth under
/// diffusion-like prediction. Higher ℏ = more exploration (wider uncertainty),
/// lower ℏ = more exploitation (tighter uncertainty).
pub struct DequantizationController {
    /// Current ℏ value.
    pub hbar: f64,
    /// Minimum allowed ℏ.
    pub hbar_min: f64,
    /// Maximum allowed ℏ.
    pub hbar_max: f64,
    /// Adaptation rate.
    pub learning_rate: f64,
    /// Target entropy for the belief.
    pub target_entropy: f64,
}

impl DequantizationController {
    pub fn new(hbar: f64, hbar_min: f64, hbar_max: f64, learning_rate: f64, target_entropy: f64) -> Self {
        Self { hbar, hbar_min, hbar_max, learning_rate, target_entropy }
    }

    /// Default controller with sensible defaults.
    pub fn default_controller() -> Self {
        Self::new(1.0, 0.01, 10.0, 0.1, 2.0)
    }

    /// Adapt ℏ based on current belief entropy.
    /// If entropy > target: decrease ℏ (exploit more).
    /// If entropy < target: increase ℏ (explore more).
    pub fn adapt(&mut self, current_entropy: f64) -> f64 {
        let entropy_error = current_entropy - self.target_entropy;
        self.hbar -= self.learning_rate * entropy_error;
        self.hbar = self.hbar.clamp(self.hbar_min, self.hbar_max);
        self.hbar
    }

    /// Compute exploration bonus for a frequency band.
    /// Higher ℏ = more exploration bonus for higher frequencies.
    pub fn exploration_bonus(&self, frequency: f64) -> f64 {
        self.hbar * frequency * 0.1
    }

    /// Compute exploitation weight for a frequency band.
    pub fn exploitation_weight(&self, coefficient_magnitude: f64) -> f64 {
        (-self.hbar * coefficient_magnitude).exp()
    }

    /// Effective temperature for decision-making.
    pub fn effective_temperature(&self) -> f64 {
        self.hbar
    }

    /// Anneal ℏ over time (cooling schedule).
    pub fn anneal(&mut self, step: usize, total_steps: usize) -> f64 {
        let progress = step as f64 / total_steps.max(1) as f64;
        let annealed = self.hbar_max * (1.0 - progress) + self.hbar_min * progress;
        self.hbar = annealed.clamp(self.hbar_min, self.hbar_max);
        self.hbar
    }

    /// Apply ℏ to agent and return previous value.
    pub fn apply_to_agent(&self, agent: &mut SpectralAgent) -> f64 {
        let prev = agent.hbar;
        agent.hbar = self.hbar;
        prev
    }

    /// Spectral uncertainty scaling: how ℏ affects variance evolution.
    pub fn uncertainty_scale(&self, eigenvalue: f64, dt: f64) -> f64 {
        1.0 + 2.0 * eigenvalue * dt * self.hbar
    }

    /// Compute the dequantized action: blend exploitation and exploration.
    pub fn dequantized_action(
        &self,
        exploitation_coeffs: &[num_complex::Complex64],
        exploration_noise: &[num_complex::Complex64],
    ) -> Vec<num_complex::Complex64> {
        let beta = 1.0 / (1.0 + self.hbar); // exploitation weight (higher ℏ → more exploration)
        exploitation_coeffs.iter()
            .zip(exploration_noise.iter())
            .map(|(e, n)| e * beta + n * (1.0 - beta))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_adapt_increase() {
        let mut ctrl = DequantizationController::new(1.0, 0.01, 10.0, 0.1, 2.0);
        // Entropy < target → increase hbar
        ctrl.adapt(0.5);
        assert!(ctrl.hbar > 1.0);
    }

    #[test]
    fn test_adapt_decrease() {
        let mut ctrl = DequantizationController::new(1.0, 0.01, 10.0, 0.1, 2.0);
        // Entropy > target → decrease hbar
        ctrl.adapt(5.0);
        assert!(ctrl.hbar < 1.0);
    }

    #[test]
    fn test_adapt_clamp() {
        let mut ctrl = DequantizationController::new(0.1, 0.01, 10.0, 1.0, 0.0);
        // Very high entropy, large learning rate → should clamp to min
        ctrl.adapt(100.0);
        assert_relative_eq!(ctrl.hbar, 0.01);
    }

    #[test]
    fn test_exploration_bonus() {
        let ctrl = DequantizationController::new(2.0, 0.01, 10.0, 0.1, 2.0);
        let bonus = ctrl.exploration_bonus(5.0);
        assert_relative_eq!(bonus, 1.0); // 2.0 * 5.0 * 0.1
    }

    #[test]
    fn test_exploitation_weight() {
        let ctrl = DequantizationController::new(1.0, 0.01, 10.0, 0.1, 2.0);
        let w = ctrl.exploitation_weight(0.0);
        assert_relative_eq!(w, 1.0); // e^0 = 1
    }

    #[test]
    fn test_anneal() {
        let mut ctrl = DequantizationController::new(1.0, 0.01, 10.0, 0.1, 2.0);
        ctrl.anneal(0, 100);
        assert_relative_eq!(ctrl.hbar, 10.0); // start at max
        ctrl.anneal(100, 100);
        assert_relative_eq!(ctrl.hbar, 0.01); // end at min
    }

    #[test]
    fn test_anneal_halfway() {
        let mut ctrl = DequantizationController::new(1.0, 0.01, 10.0, 0.1, 2.0);
        ctrl.anneal(50, 100);
        assert_relative_eq!(ctrl.hbar, 5.005, epsilon = 0.01);
    }

    #[test]
    fn test_apply_to_agent() {
        let ctrl = DequantizationController::new(2.5, 0.01, 10.0, 0.1, 2.0);
        let mut agent = SpectralAgent::new("test", 3);
        let prev = ctrl.apply_to_agent(&mut agent);
        assert_relative_eq!(prev, 1.0);
        assert_relative_eq!(agent.hbar, 2.5);
    }

    #[test]
    fn test_uncertainty_scale() {
        let ctrl = DequantizationController::new(1.0, 0.01, 10.0, 0.1, 2.0);
        let scale = ctrl.uncertainty_scale(0.5, 1.0);
        assert_relative_eq!(scale, 2.0); // 1 + 2*0.5*1*1
    }

    #[test]
    fn test_dequantized_action() {
        let ctrl = DequantizationController::new(1.0, 0.01, 10.0, 0.1, 2.0);
        let expl = vec![num_complex::Complex64::new(2.0, 0.0)];
        let noise = vec![num_complex::Complex64::new(0.0, 1.0)];
        let action = ctrl.dequantized_action(&expl, &noise);
        // beta = 1/(1+1) = 0.5, action = 0.5*2 + 0.5*(0+i) = 1 + 0.5i
        assert_relative_eq!(action[0].re, 1.0);
        assert_relative_eq!(action[0].im, 0.5);
    }

    #[test]
    fn test_default_controller() {
        let ctrl = DequantizationController::default_controller();
        assert_relative_eq!(ctrl.hbar, 1.0);
        assert_relative_eq!(ctrl.hbar_min, 0.01);
        assert_relative_eq!(ctrl.hbar_max, 10.0);
    }
}
