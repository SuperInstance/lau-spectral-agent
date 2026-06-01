use crate::spectral_agent::{SpectralAgent, SpectralBelief, SpectralCoefficients};
use crate::spectral_observation::SpectralObservation;
use crate::spectral_prediction::SpectralPredictor;
use crate::spectral_control::SpectralController;
use crate::spectral_conservation::SpectralConservationTracker;
use crate::spectral_communication::{SpectralCommunicator, SpectralFingerprint};
use crate::dequantization::DequantizationController;

/// PLATO agent — powered entirely by spectral methods, dispatchable to GPU via CUDAclaw.
///
/// This is the top-level agent that integrates all spectral components:
/// - Spectral observation (FFT + harmonic extraction)
/// - Spectral prediction (Laplacian flow)
/// - Spectral control (band-pass filtering)
/// - Spectral communication (fingerprint exchange)
/// - Spectral conservation (invariant tracking)
/// - Dequantization (ℏ tuning)
pub struct PlatoAgent {
    /// Core spectral agent.
    pub agent: SpectralAgent,
    /// Spectral predictor.
    pub predictor: SpectralPredictor,
    /// Spectral controller.
    pub controller: SpectralController,
    /// Conservation tracker.
    pub conservation: SpectralConservationTracker,
    /// Dequantization controller.
    pub dequant: DequantizationController,
    /// Communicator.
    pub communicator: SpectralCommunicator,
    /// Observation history.
    pub observation_history: Vec<SpectralObservation>,
    /// Prediction horizon.
    pub horizon: f64,
}

impl PlatoAgent {
    /// Create a new PLATO agent with n frequency bands.
    pub fn new(id: &str, n: usize) -> Self {
        Self {
            agent: SpectralAgent::new(id, n),
            predictor: SpectralPredictor::new(1.0, 0.01),
            controller: SpectralController::new(0.0, n as f64, 1.0),
            conservation: SpectralConservationTracker::new(0.1),
            dequant: DequantizationController::default_controller(),
            communicator: SpectralCommunicator::new(5.0),
            observation_history: Vec::new(),
            horizon: 1.0,
        }
    }

    /// Full spectral update cycle: observe → predict → control → conserve.
    pub fn update_cycle(&mut self, signal: &[f64]) -> PlatoUpdateReport {
        let n = self.agent.dim();

        // 1. Observe
        let obs = SpectralObservation::from_signal(signal, self.agent.belief.timestamp + 1.0);
        self.observation_history.push(obs.clone());

        // 2. Predict
        let predicted = self.predictor.predict(&self.agent, self.horizon);

        // 3. Kalman update with observation
        let obs_noise = vec![1.0; n];
        let updated = self.predictor.kalman_update(&predicted, &obs.spectral_data, &obs_noise);

        // 4. Control (band-pass filter)
        let control = self.controller.compute_control(&updated, &updated.coefficients);
        let mut controlled_belief = updated.clone();
        self.controller.apply_control(&mut controlled_belief, &control);

        // 5. Conservation check
        let energy_before = self.agent.belief.coefficients.energy();
        self.agent.belief = controlled_belief;
        let energy_after = self.agent.belief.coefficients.energy();
        let conserved = self.conservation.record_ratio(energy_before, energy_after);

        // 6. Dequantization adaptation
        let entropy = self.agent.belief.entropy();
        self.dequant.adapt(entropy);
        self.dequant.apply_to_agent(&mut self.agent);

        // 7. Record
        self.agent.record_energy();

        PlatoUpdateReport {
            energy_before,
            energy_after,
            conservation_ratio: if energy_before.abs() < 1e-15 { 1.0 } else { energy_after / energy_before },
            conserved,
            entropy,
            hbar: self.agent.hbar,
        }
    }

    /// Generate spectral fingerprint for communication.
    pub fn generate_fingerprint(&self) -> SpectralFingerprint {
        SpectralFingerprint::from_coefficients(
            &self.agent.id,
            &self.agent.belief.coefficients,
            self.agent.belief.timestamp,
            5,
        )
    }

    /// Merge with another agent's fingerprint.
    pub fn merge_fingerprint(&mut self, other: &SpectralFingerprint) {
        let other_belief = SpectralBelief::new(
            SpectralCoefficients::new(
                other.energy_spectrum.iter()
                    .map(|e| num_complex::Complex64::new(e.sqrt(), 0.0))
                    .collect(),
                (0..other.energy_spectrum.len()).map(|i| i as f64).collect(),
            ),
            vec![1.0; other.energy_spectrum.len()],
        );
        self.agent.merge(&other_belief);
    }

    /// Run multi-step prediction trajectory.
    pub fn predict_trajectory(&self, steps: usize) -> Vec<SpectralBelief> {
        self.predictor.predict_trajectory(&self.agent, steps)
    }

    /// Check if agent is operating within conservation bounds.
    pub fn is_healthy(&self) -> bool {
        self.conservation.max_deviation() < 0.5
    }

    /// Reset agent state.
    pub fn reset(&mut self) {
        self.agent.reset();
        self.conservation.reset();
        self.observation_history.clear();
    }

    /// Export state for GPU dispatch (serializable representation).
    pub fn export_for_gpu(&self) -> PlatoGPUState {
        PlatoGPUState {
            id: self.agent.id.clone(),
            coefficients_real: self.agent.belief.coefficients.coefficients.iter().map(|c| c.re).collect(),
            coefficients_imag: self.agent.belief.coefficients.coefficients.iter().map(|c| c.im).collect(),
            variances: self.agent.belief.spectral_variances.clone(),
            hbar: self.agent.hbar,
            timestamp: self.agent.belief.timestamp,
        }
    }
}

/// Report from a single PLATO update cycle.
#[derive(Debug, Clone)]
pub struct PlatoUpdateReport {
    pub energy_before: f64,
    pub energy_after: f64,
    pub conservation_ratio: f64,
    pub conserved: bool,
    pub entropy: f64,
    pub hbar: f64,
}

/// Serializable state for GPU dispatch.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PlatoGPUState {
    pub id: String,
    pub coefficients_real: Vec<f64>,
    pub coefficients_imag: Vec<f64>,
    pub variances: Vec<f64>,
    pub hbar: f64,
    pub timestamp: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_plato_agent_creation() {
        let pa = PlatoAgent::new("plato", 8);
        assert_eq!(pa.agent.dim(), 8);
    }

    #[test]
    fn test_plato_update_cycle() {
        let mut pa = PlatoAgent::new("plato", 4);
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let report = pa.update_cycle(&signal);
        assert_relative_eq!(report.conservation_ratio, 1.0); // first update from zero
        assert_eq!(pa.observation_history.len(), 1);
    }

    #[test]
    fn test_plato_generate_fingerprint() {
        let pa = PlatoAgent::new("plato", 4);
        let fp = pa.generate_fingerprint();
        assert_eq!(fp.agent_id, "plato");
    }

    #[test]
    fn test_plato_predict_trajectory() {
        let pa = PlatoAgent::new("plato", 4);
        let traj = pa.predict_trajectory(5);
        assert_eq!(traj.len(), 5);
    }

    #[test]
    fn test_plato_is_healthy() {
        let pa = PlatoAgent::new("plato", 4);
        assert!(pa.is_healthy());
    }

    #[test]
    fn test_plato_reset() {
        let mut pa = PlatoAgent::new("plato", 4);
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        pa.update_cycle(&signal);
        pa.reset();
        assert!(pa.observation_history.is_empty());
    }

    #[test]
    fn test_plato_export_gpu() {
        let mut pa = PlatoAgent::new("plato", 4);
        pa.agent.belief.coefficients.coefficients[0] = num_complex::Complex64::new(1.0, 2.0);
        let state = pa.export_for_gpu();
        assert_eq!(state.id, "plato");
        assert_relative_eq!(state.coefficients_real[0], 1.0);
        assert_relative_eq!(state.coefficients_imag[0], 2.0);
    }

    #[test]
    fn test_plato_multiple_updates() {
        let mut pa = PlatoAgent::new("plato", 4);
        for i in 0..5 {
            let signal = vec![i as f64, (i+1) as f64, (i+2) as f64, (i+3) as f64];
            pa.update_cycle(&signal);
        }
        assert_eq!(pa.observation_history.len(), 5);
        assert!(pa.agent.energy_history.len() >= 5);
    }

    #[test]
    fn test_plato_merge_fingerprint() {
        let mut pa = PlatoAgent::new("plato", 3);
        let fp = SpectralFingerprint {
            agent_id: "other".to_string(),
            eigenvalue_signature: vec![1.0, 2.0],
            energy_spectrum: vec![4.0, 9.0, 1.0],
            timestamp: 0.0,
        };
        pa.merge_fingerprint(&fp);
        // Should not crash, belief updated
        assert_eq!(pa.agent.dim(), 3);
    }

    #[test]
    fn test_gpu_state_serialization() {
        let pa = PlatoAgent::new("plato", 3);
        let state = pa.export_for_gpu();
        let json = serde_json::to_string(&state).unwrap();
        let deserialized: PlatoGPUState = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.id, "plato");
        assert_eq!(deserialized.variances.len(), 3);
    }
}
