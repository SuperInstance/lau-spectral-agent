use crate::spectral_agent::{SpectralAgent, SpectralCoefficients};
use serde::{Serialize, Deserialize};

/// Spectral fingerprint for inter-agent communication.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct SpectralFingerprint {
    /// Agent identifier.
    pub agent_id: String,
    /// Top-k eigenvalue magnitudes (sorted).
    pub eigenvalue_signature: Vec<f64>,
    /// Energy distribution across bands.
    pub energy_spectrum: Vec<f64>,
    /// Timestamp.
    pub timestamp: f64,
}

impl SpectralFingerprint {
    /// Create fingerprint from spectral coefficients.
    pub fn from_coefficients(agent_id: &str, coeffs: &SpectralCoefficients, timestamp: f64, top_k: usize) -> Self {
        let mut magnitudes: Vec<(usize, f64)> = coeffs.coefficients.iter()
            .enumerate()
            .map(|(i, c)| (i, c.norm_sqr()))
            .collect();
        magnitudes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        magnitudes.truncate(top_k);

        let eigenvalue_signature: Vec<f64> = magnitudes.iter().map(|(_, m)| *m).collect();
        let energy_spectrum: Vec<f64> = coeffs.coefficients.iter()
            .map(|c| c.norm_sqr())
            .collect();

        Self {
            agent_id: agent_id.to_string(),
            eigenvalue_signature,
            energy_spectrum,
            timestamp,
        }
    }

    /// Compare two fingerprints using eigenvalue distance.
    pub fn distance(&self, other: &SpectralFingerprint) -> f64 {
        let n = self.eigenvalue_signature.len().min(other.eigenvalue_signature.len());
        if n == 0 { return f64::MAX; }
        let mut dist = 0.0;
        for i in 0..n {
            let diff = self.eigenvalue_signature[i] - other.eigenvalue_signature[i];
            dist += diff * diff;
        }
        dist.sqrt()
    }

    /// Detect anomaly: distance exceeds threshold.
    pub fn is_anomalous(&self, reference: &SpectralFingerprint, threshold: f64) -> bool {
        self.distance(reference) > threshold
    }

    /// Cosine similarity between energy spectra.
    pub fn cosine_similarity(&self, other: &SpectralFingerprint) -> f64 {
        let n = self.energy_spectrum.len().min(other.energy_spectrum.len());
        if n == 0 { return 0.0; }
        let mut dot = 0.0;
        let mut norm_a = 0.0;
        let mut norm_b = 0.0;
        for i in 0..n {
            dot += self.energy_spectrum[i] * other.energy_spectrum[i];
            norm_a += self.energy_spectrum[i].powi(2);
            norm_b += other.energy_spectrum[i].powi(2);
        }
        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom < 1e-15 { return 0.0; }
        dot / denom
    }
}

/// Spectral communicator for inter-agent message exchange.
pub struct SpectralCommunicator {
    /// Known agent fingerprints.
    pub known_fingerprints: Vec<SpectralFingerprint>,
    /// Anomaly detection threshold.
    pub anomaly_threshold: f64,
}

impl SpectralCommunicator {
    pub fn new(anomaly_threshold: f64) -> Self {
        Self {
            known_fingerprints: Vec::new(),
            anomaly_threshold,
        }
    }

    /// Register a fingerprint.
    pub fn register(&mut self, fingerprint: SpectralFingerprint) {
        self.known_fingerprints.push(fingerprint);
    }

    /// Detect anomalies by comparing against all known fingerprints.
    pub fn detect_anomalies(&self, candidate: &SpectralFingerprint) -> Vec<(String, f64)> {
        self.known_fingerprints.iter()
            .filter_map(|fp| {
                let dist = candidate.distance(fp);
                if dist > self.anomaly_threshold {
                    Some((fp.agent_id.clone(), dist))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Find nearest neighbor in fingerprint space.
    pub fn find_nearest(&self, candidate: &SpectralFingerprint) -> Option<&SpectralFingerprint> {
        self.known_fingerprints.iter()
            .min_by(|a, b| {
                candidate.distance(a).partial_cmp(&candidate.distance(b)).unwrap()
            })
    }

    /// Broadcast spectral state to fleet (returns serialized fingerprint).
    pub fn broadcast(&self, agent: &SpectralAgent) -> String {
        let fp = SpectralFingerprint::from_coefficients(
            &agent.id,
            &agent.belief.coefficients,
            agent.belief.timestamp,
            5,
        );
        serde_json::to_string(&fp).unwrap_or_default()
    }

    /// Receive and deserialize a spectral fingerprint.
    pub fn receive(&mut self, data: &str) -> Option<SpectralFingerprint> {
        serde_json::from_str(data).ok()
    }

    /// Compute consensus fingerprint (average energy spectra).
    pub fn consensus(&self) -> Option<SpectralFingerprint> {
        if self.known_fingerprints.is_empty() { return None; }
        let n = self.known_fingerprints[0].energy_spectrum.len();
        let k = self.known_fingerprints.len() as f64;
        let consensus_spectrum: Vec<f64> = (0..n)
            .map(|i| {
                self.known_fingerprints.iter().map(|fp| fp.energy_spectrum.get(i).copied().unwrap_or(0.0)).sum::<f64>() / k
            })
            .collect();

        let mut consensus_eigenvalues: Vec<f64> = consensus_spectrum.clone();
        consensus_eigenvalues.sort_by(|a, b| b.partial_cmp(a).unwrap());
        consensus_eigenvalues.truncate(5);

        Some(SpectralFingerprint {
            agent_id: "consensus".to_string(),
            eigenvalue_signature: consensus_eigenvalues,
            energy_spectrum: consensus_spectrum,
            timestamp: 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn make_coeffs(values: Vec<f64>) -> SpectralCoefficients {
        let complex: Vec<_> = values.into_iter()
            .map(|v| num_complex::Complex64::new(v, 0.0))
            .collect();
        let n = complex.len();
        SpectralCoefficients::new(complex, (0..n).map(|i| i as f64).collect())
    }

    #[test]
    fn test_fingerprint_creation() {
        let coeffs = make_coeffs(vec![1.0, 2.0, 3.0, 4.0, 0.5]);
        let fp = SpectralFingerprint::from_coefficients("agent1", &coeffs, 0.0, 3);
        assert_eq!(fp.eigenvalue_signature.len(), 3);
        // Should be sorted descending: 16, 9, 4
        assert_relative_eq!(fp.eigenvalue_signature[0], 16.0);
        assert_relative_eq!(fp.eigenvalue_signature[1], 9.0);
        assert_relative_eq!(fp.eigenvalue_signature[2], 4.0);
    }

    #[test]
    fn test_fingerprint_distance() {
        let coeffs1 = make_coeffs(vec![1.0, 2.0, 3.0]);
        let coeffs2 = make_coeffs(vec![1.0, 2.0, 3.0]);
        let fp1 = SpectralFingerprint::from_coefficients("a", &coeffs1, 0.0, 3);
        let fp2 = SpectralFingerprint::from_coefficients("b", &coeffs2, 0.0, 3);
        assert_relative_eq!(fp1.distance(&fp2), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_fingerprint_distance_different() {
        let coeffs1 = make_coeffs(vec![1.0, 0.0, 0.0]);
        let coeffs2 = make_coeffs(vec![0.0, 0.0, 2.0]);
        let fp1 = SpectralFingerprint::from_coefficients("a", &coeffs1, 0.0, 3);
        let fp2 = SpectralFingerprint::from_coefficients("b", &coeffs2, 0.0, 3);
        // Both have only one nonzero but different positions, eigenvalue signatures will differ
        let dist = fp1.distance(&fp2);
        assert!(dist > 0.0, "distance was {dist}");
    }

    #[test]
    fn test_anomaly_detection() {
        let coeffs_normal = make_coeffs(vec![1.0, 2.0, 3.0]);
        let coeffs_anomaly = make_coeffs(vec![100.0, 0.0, 0.0]);
        let fp_normal = SpectralFingerprint::from_coefficients("normal", &coeffs_normal, 0.0, 3);
        let fp_anomaly = SpectralFingerprint::from_coefficients("anomaly", &coeffs_anomaly, 0.0, 3);
        assert!(fp_anomaly.is_anomalous(&fp_normal, 5.0));
        assert!(!fp_normal.is_anomalous(&fp_normal, 5.0));
    }

    #[test]
    fn test_cosine_similarity() {
        let coeffs1 = make_coeffs(vec![1.0, 2.0, 3.0]);
        let coeffs2 = make_coeffs(vec![2.0, 4.0, 6.0]);
        let fp1 = SpectralFingerprint::from_coefficients("a", &coeffs1, 0.0, 3);
        let fp2 = SpectralFingerprint::from_coefficients("b", &coeffs2, 0.0, 3);
        assert_relative_eq!(fp1.cosine_similarity(&fp2), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_communicator_register_and_detect() {
        let mut comm = SpectralCommunicator::new(5.0);
        let coeffs = make_coeffs(vec![1.0, 2.0, 3.0]);
        let fp = SpectralFingerprint::from_coefficients("agent1", &coeffs, 0.0, 3);
        comm.register(fp);

        let coeffs_anomaly = make_coeffs(vec![100.0, 0.0, 0.0]);
        let fp_anomaly = SpectralFingerprint::from_coefficients("anomaly", &coeffs_anomaly, 0.0, 3);
        let anomalies = comm.detect_anomalies(&fp_anomaly);
        assert_eq!(anomalies.len(), 1);
    }

    #[test]
    fn test_find_nearest() {
        let mut comm = SpectralCommunicator::new(100.0);
        let c1 = make_coeffs(vec![1.0, 2.0, 3.0]);
        let c2 = make_coeffs(vec![10.0, 20.0, 30.0]);
        comm.register(SpectralFingerprint::from_coefficients("a", &c1, 0.0, 3));
        comm.register(SpectralFingerprint::from_coefficients("b", &c2, 0.0, 3));

        let query = make_coeffs(vec![1.5, 2.5, 3.5]);
        let fp_query = SpectralFingerprint::from_coefficients("q", &query, 0.0, 3);
        let nearest = comm.find_nearest(&fp_query).unwrap();
        assert_eq!(nearest.agent_id, "a");
    }

    #[test]
    fn test_broadcast_receive() {
        let comm = SpectralCommunicator::new(10.0);
        let agent = SpectralAgent::new("test", 4);
        let json = comm.broadcast(&agent);

        let mut comm2 = SpectralCommunicator::new(10.0);
        let received = comm2.receive(&json);
        assert!(received.is_some());
        assert_eq!(received.unwrap().agent_id, "test");
    }

    #[test]
    fn test_consensus() {
        let mut comm = SpectralCommunicator::new(10.0);
        let c1 = make_coeffs(vec![2.0, 4.0, 6.0]);
        let c2 = make_coeffs(vec![4.0, 6.0, 8.0]);
        comm.register(SpectralFingerprint::from_coefficients("a", &c1, 0.0, 3));
        comm.register(SpectralFingerprint::from_coefficients("b", &c2, 0.0, 3));

        let consensus = comm.consensus().unwrap();
        // Average energy: [(4+16)/2, (16+36)/2, (36+64)/2] = [10, 26, 50]
        assert_relative_eq!(consensus.energy_spectrum[0], 10.0);
        assert_relative_eq!(consensus.energy_spectrum[1], 26.0);
        assert_relative_eq!(consensus.energy_spectrum[2], 50.0);
    }
}
