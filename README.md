# lau-spectral-agent

Unified spectral agent — belief updates in frequency domain, conservation-aware, GPU-dispatchable.

This crate implements an agent whose entire belief update cycle is spectral:
observe in frequency domain, predict via spectral evolution, control via spectral projection.

## Architecture

- **SpectralAgent**: State = spectral coefficients, belief = frequency-domain representation
- **SpectralObservation**: FFT of sensor data, harmonic extraction
- **SpectralPrediction**: Evolve coefficients under Laplacian flow e^{-tΔ}
- **SpectralControl**: Project onto desired frequency band, filter via Laplacian
- **SpectralCommunication**: Agents exchange spectral fingerprints, detect anomalies via eigenvalue comparison
- **SpectralConservation**: Track conservation ratios during updates, verify invariants
- **DequantizationControl**: Tune ℏ parameter for exploration vs exploitation
- **HarmonicAgent**: Agent whose behavior IS a harmonic on the group manifold
- **FiedlerAgent**: Agent that follows the Fiedler vector for optimal fleet splitting
- **PlatoAgent**: Top-level agent powered entirely by spectral methods, dispatchable to GPU

## Usage

```rust
use lau_spectral_agent::{PlatoAgent, SpectralAgent, HarmonicAgent, FiedlerAgent};

// Create a PLATO agent with 16 frequency bands
let mut plato = PlatoAgent::new("plato-1", 16);

// Run spectral update cycle on sensor data
let signal = vec![0.0; 16]; // your sensor data here
let report = plato.update_cycle(&signal);

// Create harmonic agent
let mut harmonic = HarmonicAgent::new("harmonic-1", vec![1.0, 2.0, 3.0]);
harmonic.evolve(1.0);

// Create Fiedler agent for fleet splitting
use nalgebra::DMatrix;
let adj = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![])); // your adjacency
```

## License

MIT
