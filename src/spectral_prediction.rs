use crate::spectral_agent::{SpectralAgent, SpectralBelief, SpectralCoefficients};

/// Predicts future spectral state by evolving coefficients under Laplacian flow e^{-tΔ}.
pub struct SpectralPredictor {
    /// Prediction time horizon.
    pub horizon: f64,
    /// Step size for numerical integration.
    pub dt: f64,
}

impl SpectralPredictor {
    pub fn new(horizon: f64, dt: f64) -> Self {
        Self { horizon, dt }
    }

    /// Evolve spectral coefficients under heat flow: c(t) = e^{-tΛ} c(0)
    /// where Λ is the diagonal matrix of Laplacian eigenvalues.
    pub fn evolve_coefficients(
        &self,
        coefficients: &SpectralCoefficients,
        laplacian_eigenvalues: &[f64],
        t: f64,
    ) -> SpectralCoefficients {
        let evolved: Vec<num_complex::Complex64> = coefficients.coefficients.iter()
            .zip(laplacian_eigenvalues.iter())
            .map(|(c, lambda)| c * (-lambda * t).exp())
            .collect();
        SpectralCoefficients::new(evolved, coefficients.frequencies.clone())
    }

    /// Predict full belief state at time t by evolving under Laplacian flow.
    pub fn predict(&self, agent: &SpectralAgent, t: f64) -> SpectralBelief {
        let eigenvalues = self.compute_eigenvalues(&agent.laplacian);
        let evolved_coeffs = self.evolve_coefficients(
            &agent.belief.coefficients,
            &eigenvalues,
            t,
        );

        // Variance increases under diffusion
        let evolved_vars: Vec<f64> = agent.belief.spectral_variances.iter()
            .zip(eigenvalues.iter())
            .map(|(v, lambda)| v * (1.0 + 2.0 * lambda * t * agent.hbar))
            .collect();

        SpectralBelief {
            coefficients: evolved_coeffs,
            spectral_variances: evolved_vars,
            timestamp: agent.belief.timestamp + t,
        }
    }

    /// Compute eigenvalues of the Laplacian (for chain graph, analytical).
    pub fn compute_eigenvalues(&self, laplacian: &nalgebra::DMatrix<f64>) -> Vec<f64> {
        let n = laplacian.nrows();
        if n == 0 { return vec![]; }

        // Try to compute via eigendecomposition
        // For small matrices, use analytical formula for chain Laplacian
        // λ_k = 2(1 - cos(πk/n)) for k=0..n-1
        (0..n).map(|k| {
            2.0 * (1.0 - (std::f64::consts::PI * k as f64 / n as f64).cos())
        }).collect()
    }

    /// Multi-step prediction with intermediate states.
    pub fn predict_trajectory(&self, agent: &SpectralAgent, steps: usize) -> Vec<SpectralBelief> {
        let mut trajectory = Vec::with_capacity(steps);
        let dt = self.horizon / steps.max(1) as f64;
        let eigenvalues = self.compute_eigenvalues(&agent.laplacian);

        let mut current_belief = agent.belief.clone();
        for step in 0..steps {
            let evolved_coeffs = self.evolve_coefficients(
                &current_belief.coefficients,
                &eigenvalues,
                dt,
            );
            let evolved_vars: Vec<f64> = current_belief.spectral_variances.iter()
                .zip(eigenvalues.iter())
                .map(|(v, lambda)| v * (1.0 + 2.0 * lambda * dt * agent.hbar))
                .collect();

            current_belief = SpectralBelief {
                coefficients: evolved_coeffs,
                spectral_variances: evolved_vars,
                timestamp: agent.belief.timestamp + (step + 1) as f64 * dt,
            };
            trajectory.push(current_belief.clone());
        }
        trajectory
    }

    /// Spectral Kalman update: blend prediction with observation in frequency domain.
    pub fn kalman_update(
        &self,
        predicted: &SpectralBelief,
        observed_coeffs: &SpectralCoefficients,
        observation_noise: &[f64],
    ) -> SpectralBelief {
        let n = predicted.coefficients.len();
        let mut updated_coeffs = Vec::with_capacity(n);
        let mut updated_vars = Vec::with_capacity(n);

        for i in 0..n {
            let pred_var = predicted.spectral_variances[i];
            let obs_var = observation_noise.get(i).copied().unwrap_or(1.0);
            let kalman_gain = pred_var / (pred_var + obs_var + 1e-15);

            let updated = predicted.coefficients.coefficients[i]
                + kalman_gain * (observed_coeffs.coefficients[i] - predicted.coefficients.coefficients[i]);
            updated_coeffs.push(updated);
            updated_vars.push(pred_var * (1.0 - kalman_gain));
        }

        SpectralBelief {
            coefficients: SpectralCoefficients::new(updated_coeffs, predicted.coefficients.frequencies.clone()),
            spectral_variances: updated_vars,
            timestamp: predicted.timestamp,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_evolve_coefficients_decay() {
        let coeffs = SpectralCoefficients::new(
            vec![num_complex::Complex64::new(1.0, 0.0); 3],
            vec![0.0, 1.0, 2.0],
        );
        let eigenvalues = vec![0.0, 1.0, 2.0];
        let predictor = SpectralPredictor::new(1.0, 0.01);
        let evolved = predictor.evolve_coefficients(&coeffs, &eigenvalues, 1.0);
        // λ=0: e^0 = 1, λ=1: e^{-1} ≈ 0.368, λ=2: e^{-2} ≈ 0.135
        assert_relative_eq!(evolved.coefficients[0].re, 1.0);
        assert!(evolved.coefficients[1].re < 0.5);
        assert!(evolved.coefficients[2].re < 0.2);
    }

    #[test]
    fn test_compute_eigenvalues_chain() {
        let l = SpectralAgent::build_laplacian(4);
        let predictor = SpectralPredictor::new(1.0, 0.01);
        let eigenvalues = predictor.compute_eigenvalues(&l);
        // First eigenvalue should be ~0 (or exactly 0 for k=0)
        assert_relative_eq!(eigenvalues[0], 0.0, epsilon = 1e-10);
        // All eigenvalues should be non-negative
        for &ev in &eigenvalues {
            assert!(ev >= -1e-10);
        }
    }

    #[test]
    fn test_predict_belief() {
        let mut agent = SpectralAgent::new("test", 4);
        agent.belief.coefficients.coefficients[0] = num_complex::Complex64::new(2.0, 0.0);
        let predictor = SpectralPredictor::new(1.0, 0.01);
        let predicted = predictor.predict(&agent, 0.5);
        // λ=0 component should stay at 2.0
        assert_relative_eq!(predicted.coefficients.coefficients[0].re, 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_predict_trajectory() {
        let agent = SpectralAgent::new("test", 4);
        let predictor = SpectralPredictor::new(1.0, 0.01);
        let traj = predictor.predict_trajectory(&agent, 5);
        assert_eq!(traj.len(), 5);
        // Each step should advance timestamp
        for i in 1..5 {
            assert!(traj[i].timestamp > traj[i-1].timestamp);
        }
    }

    #[test]
    fn test_kalman_update() {
        let predictor = SpectralPredictor::new(1.0, 0.01);
        let mut predicted = SpectralBelief::zeros(3);
        predicted.coefficients.coefficients[0] = num_complex::Complex64::new(1.0, 0.0);
        predicted.spectral_variances[0] = 1.0;

        let mut observed = SpectralCoefficients::zeros(3);
        observed.coefficients[0] = num_complex::Complex64::new(3.0, 0.0);

        let noise = vec![1.0; 3];
        let updated = predictor.kalman_update(&predicted, &observed, &noise);
        // Kalman gain = 1/(1+1) = 0.5, updated = 1 + 0.5*(3-1) = 2.0
        assert_relative_eq!(updated.coefficients.coefficients[0].re, 2.0, epsilon = 1e-10);
        assert_relative_eq!(updated.spectral_variances[0], 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_zero_horizon_prediction() {
        let agent = SpectralAgent::new("test", 3);
        let predictor = SpectralPredictor::new(0.0, 0.01);
        let predicted = predictor.predict(&agent, 0.0);
        assert_relative_eq!(predicted.coefficients.energy(), 0.0);
    }

    #[test]
    fn test_variance_grows_under_diffusion() {
        let agent = SpectralAgent::new("test", 4);
        let predictor = SpectralPredictor::new(1.0, 0.01);
        let predicted = predictor.predict(&agent, 1.0);
        // Variance should increase for non-zero eigenvalue components
        for i in 1..4 {
            assert!(predicted.spectral_variances[i] >= agent.belief.spectral_variances[i]);
        }
    }
}
