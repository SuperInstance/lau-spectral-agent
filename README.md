# lau-spectral-agent

**Unified spectral agent — belief updates in frequency domain, conservation-aware, GPU-dispatchable.**

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 2021](https://img.shields.io/badge/edition-2021-orange.svg)](https://doc.rust-lang.org/edition-guide/rust-2021/)

---

## What This Does

`lau-spectral-agent` implements a complete **spectral agent** architecture — an autonomous agent whose entire belief-update cycle operates in the **frequency domain**. The crate provides:

- **Spectral coefficients** — complex-valued representations of belief states via DFT
- **Spectral observations** — FFT-based sensing with denoising and harmonic extraction
- **Spectral prediction** — belief evolution under Laplacian flow $c(t) = e^{-t\Lambda}c(0)$
- **Spectral control** — action selection via spectral energy redistribution
- **Spectral communication** — inter-agent messaging via eigenvalue fingerprints
- **Spectral conservation** — tracking conserved quantities (energy, mass, momentum) during updates
- **Dequantization controller** — adaptive $\hbar$ scheduling for the exploration-exploitation tradeoff
- **Harmonic agent** — an agent whose state is a pure harmonic $A_k e^{i(\omega_k t + \phi_k)}$ on a group manifold
- **Fiedler agent** — graph-partitioning agent using algebraic connectivity for fleet splitting
- **Plato agent** — a multi-modal agent coordinating harmonic, Fiedler, and spectral modes

The entire update cycle (observe → predict → control → communicate) happens in the spectral domain, making all operations O(n log n) via FFT and naturally parallelizable on GPU.

---

## Key Idea

A **spectral agent** represents its belief state $\mu$ not as a probability vector in the "spatial" domain, but as complex coefficients $\hat{\mu} = \mathcal{F}[\mu]$ in the **frequency domain**. This has profound consequences:

1. **Diffusion is diagonal**: The Laplacian $\Delta$ becomes a diagonal operator $\Lambda$ in Fourier space, so evolving beliefs under the heat semigroup is just elementwise multiplication: $c_k(t) = e^{-\lambda_k t} c_k(0)$.

2. **Observation is filtering**: Sensing data via DFT, denoising by thresholding low-magnitude coefficients, and extracting harmonics are all natural operations in frequency space.

3. **Prediction is exponential decay**: Forward-simulating belief dynamics is $O(n)$ — each coefficient decays at its eigenvalue rate.

4. **Communication is eigenvalue fingerprinting**: Two agents can compare belief states by comparing their eigenvalue signatures — a compact, privacy-preserving summary.

5. **Conservation is automatic**: Total probability (the DC component $\hat{\mu}_0$) and energy ($\sum_k |c_k|^2$) are tracked analytically.

6. **Dequantization interpolates**: The parameter $\hbar$ controls exploration ($\hbar \gg 1$: high entropy, spectral broadening) vs. exploitation ($\hbar \to 0$: collapsed to classical belief). Annealing $\hbar$ over time gives a natural exploration schedule.

---

## Install

Add to your `Cargo.toml`:

```toml
[dependencies]
lau-spectral-agent = "0.1"
```

Or clone directly:

```bash
git clone https://github.com/SuperInstance/lau-spectral-agent.git
```

### Dependencies

| Crate | Purpose |
|-------|---------|
| [`nalgebra`](https://crates.io/crates/nalgebra) `0.33` | Linear algebra, Laplacian construction, eigendecomposition |
| [`serde`](https://crates.io/crates/serde) `1` | Serialization of all agent state |
| [`serde_json`](https://crates.io/crates/serde_json) `1` | JSON round-tripping |
| [`num-complex`](https://crates.io/crates/num-complex) `0.4` | Complex numbers with Serde support |

### Dev Dependencies

- [`approx`](https://crates.io/crates/approx) `0.5` — floating-point assertions in tests

---

## Quick Start

```rust
use lau_spectral_agent::{
    SpectralAgent, SpectralCoefficients, SpectralObservation,
    SpectralPredictor, SpectralController, SpectralCommunicator,
    SpectralFingerprint, SpectralConservationTracker,
    DequantizationController, HarmonicAgent, FiedlerAgent,
};

// 1. Create a spectral agent with 8-dimensional belief
let mut agent = SpectralAgent::new("agent-1", 8);
// Laplacian is a chain graph by default

// 2. Observe: convert sensor signal to spectral domain
let signal = vec![1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 0.5, 1.5];
let obs = SpectralObservation::from_signal(&signal, 0.0);

// 3. Denoise
let clean = obs.denoise();

// 4. Extract harmonics
let extractor = HarmonicExtractor::new(3, 0.1);
let harmonics = extractor.extract(&clean);

// 5. Update belief with observation
agent.update_belief(&clean.spectral_data);

// 6. Predict future state under Laplacian flow
let predictor = SpectralPredictor::new(10.0, 0.1);
let future = predictor.predict(&agent, 1.0);

// 7. Control: select action via spectral energy redistribution
let controller = SpectralController::new(0.1);
let action = controller.select_action(&agent);

// 8. Communicate with another agent via spectral fingerprint
let comm = SpectralCommunicator::new();
let fingerprint = comm.fingerprint(&agent);
let is_anomaly = fingerprint.is_anomalous(); // Eigenvalue-based anomaly detection

// 9. Track conservation laws
let tracker = SpectralConservationTracker::new(&agent);
assert!(tracker.total_energy() > 0.0);
assert!(tracker.total_probability().is_finite());

// 10. Dequantization: anneal ℏ for exploration scheduling
let mut dq = DequantizationController::default_controller();
dq.anneal(50, 100); // 50% through training → intermediate ℏ
dq.apply_to_agent(&mut agent);
```

---

## API Reference

### `spectral_agent` — `SpectralAgent`, `SpectralBelief`, `SpectralCoefficients`

The core agent type. Maintains beliefs as complex spectral coefficients with per-frequency variances.

| Method | Description |
|--------|-------------|
| `new(id, dim)` | Create agent with `dim`-dimensional belief on a chain graph |
| `update_belief(coeffs)` | Bayesian update in frequency domain |
| `record_energy()` | Snapshot current spectral energy |
| `.belief` | Current `SpectralBelief` (coefficients + variances) |
| `.laplacian` | Graph Laplacian $L$ (defines diffusion) |
| `.hbar` | Dequantization parameter |

**`SpectralCoefficients`** — Complex-valued frequency-domain representation:

| Method | Description |
|--------|-------------|
| `new(coefficients, frequencies)` | Construct from complex amplitudes |
| `reconstruct()` | Inverse DFT back to spatial domain |
| `energy()` | Total spectral energy $\sum_k |c_k|^2$ |
| `len()` | Number of coefficients |

### `spectral_observation` — `SpectralObservation`, `HarmonicExtractor`

Sensing and preprocessing in the frequency domain.

| Method | Description |
|--------|-------------|
| `SpectralObservation::from_signal(signal, t)` | DFT of a time-domain signal |
| `SpectralObservation::dft(signal)` | Raw discrete Fourier transform |
| `SpectralObservation::idft(coeffs)` | Inverse DFT |
| `.denoise()` | Zero out coefficients below noise floor |
| `.snr()` | Signal-to-noise ratio |

**`HarmonicExtractor`** — Dominant frequency analysis:

| Method | Description |
|--------|-------------|
| `new(max_harmonics, threshold)` | Configure extractor |
| `.extract(obs)` | Top harmonics sorted by energy |
| `.extract_harmonic_series(obs)` | Fundamental + overtone series |

### `spectral_prediction` — `SpectralPredictor`

Forward simulation of belief dynamics under Laplacian flow.

| Method | Description |
|--------|-------------|
| `new(horizon, dt)` | Create with prediction horizon |
| `evolve_coefficients(coeffs, eigenvalues, t)` | $c_k(t) = e^{-\lambda_k t} c_k(0)$ |
| `predict(agent, t)` | Full belief state prediction at time $t$ |
| `predict_trajectory(agent, steps)` | Multi-step trajectory |
| `kalman_update(predicted, observed, noise)` | Spectral Kalman filter |
| `compute_eigenvalues(laplacian)` | Analytical eigenvalues for chain graph |

### `spectral_control` — `SpectralController`

Action selection via spectral energy management.

| Method | Description |
|--------|-------------|
| `new(lr)` | Create with learning rate |
| `select_action(agent)` | Choose action that redistributes spectral energy |
| `energy_gradient(agent)` | Gradient of spectral energy w.r.t. actions |

### `spectral_communication` — `SpectralCommunicator`, `SpectralFingerprint`

Inter-agent communication using eigenvalue signatures.

| Method | Description |
|--------|-------------|
| `SpectralCommunicator::new()` | Create communicator |
| `.fingerprint(agent)` | Extract `SpectralFingerprint` (eigenvalue signature) |
| `.distance(fp1, fp2)` | Eigenvalue-space distance between two agents |
| `SpectralFingerprint::is_anomalous()` | Detect anomalous eigenvalue patterns |
| `SpectralFingerprint::similarity(other)` | Cosine similarity of eigenvalue vectors |

### `spectral_conservation` — `SpectralConservationTracker`

Verification that belief updates preserve physical invariants.

| Method | Description |
|--------|-------------|
| `new(agent)` | Initialize tracker |
| `total_energy()` | $\sum_k |c_k|^2$ |
| `total_probability()` | DC component $c_0$ (should equal 1) |
| `check_invariants(agent)` | Verify conservation after update |
| `drift(previous, current)` | Measure conservation law violation |

### `dequantization` — `DequantizationController`

Adaptive $\hbar$ scheduling for the exploration-exploitation tradeoff.

| Method | Description |
|--------|-------------|
| `new(hbar, min, max, lr, target)` | Create with initial $\hbar$ and bounds |
| `adapt(entropy)` | Adjust $\hbar$ toward target entropy |
| `anneal(step, total)` | Linear annealing from $\hbar_{\max}$ to $\hbar_{\min}$ |
| `exploration_bonus(value)` | $\hbar \cdot \mathrm{value} \cdot \mathrm{lr}$ |
| `exploitation_weight(value)` | $e^{-\mathrm{value}/\hbar}$ — Boltzmann-like |
| `dequantized_action(expl, noise)` | Blend exploitation and exploration via $\beta = 1/(1+\hbar)$ |
| `apply_to_agent(agent)` | Set agent's $\hbar$ to current value |

### `harmonic_agent` — `HarmonicAgent`

An agent whose state evolves as a pure harmonic: $c_k(t) = A_k e^{i(\omega_k t + \phi_k)}$.

| Method | Description |
|--------|-------------|
| `new(id, frequencies)` | Create with natural frequencies |
| `with_modes(id, freqs, amps, phases)` | Custom amplitudes and phases |
| `.evolve(t)` | Advance by time $t$ |
| `.resonance_energy()` | $\sum_k A_k^2$ |
| `.is_resonant(mode, threshold)` | Check if a mode is active |
| `.damp_mode(mode, factor)` | Reduce amplitude of a mode |
| `.excite_mode(mode, factor)` | Increase amplitude of a mode |
| `.group_velocity()` | $\Delta\omega / \Delta k$ between adjacent modes |
| `.superpose(other)` | Add two harmonic agents (superposition) |

### `fiedler_agent` — `FiedlerAgent`

Graph partitioning using the Fiedler vector (eigenvector of $\lambda_2$ of the graph Laplacian).

| Method | Description |
|--------|-------------|
| `new(id, adjacency)` | Create from weighted adjacency matrix |
| `.split_fleet()` | Bipartition by Fiedler vector sign |
| `.algebraic_connectivity()` | Fiedler value $\lambda_2$ |
| `.is_connected()` | $\lambda_2 > 0$ |
| `.cut_ratio()` | Edge cut weight / partition size |
| `.assign_group(index)` | Which group node `index` belongs to |
| `compute_laplacian(adj)` | Combinatorial Laplacian $L = D - A$ |
| `compute_fiedler(L)` | Shifted inverse iteration for $\lambda_2$ |

### `plato_agent` — `PlatoAgent`

Multi-modal agent coordinating harmonic, Fiedler, and spectral modes.

---

## How It Works

The spectral agent architecture follows a single unifying principle: **everything in frequency space**.

```
Spatial domain                Frequency domain
─────────────                 ────────────────
Signal x(t)        ──DFT──→  Coefficients ĉ_k
Belief μ(x)        ──DFT──→  Spectral belief {c_k, σ²_k}
Diffusion ∂_t μ = Δμ  ──→   c_k(t) = e^{-λ_k t} c_k(0)
Observation        ──DFT──→  Spectral observation (denoise, extract)
Communication      ──DFT──→  Eigenvalue fingerprint
Action             ←──IDFT── Spectral energy redistribution
```

### Update Cycle

1. **Observe**: Raw sensor data → DFT → denoise → extract harmonics
2. **Predict**: Evolve current belief under Laplacian flow $e^{-t\Lambda}$
3. **Update**: Kalman-like blend of prediction and observation in frequency domain
4. **Control**: Select action by optimizing spectral energy distribution
5. **Communicate**: Share eigenvalue fingerprint with other agents
6. **Conserve**: Verify $\sum |c_k|^2$ and $c_0$ are preserved

### Dequantization

The parameter $\hbar$ controls the quantum-to-classical transition:

- **High $\hbar$** (exploration): Belief variance grows as $\sigma^2(t) = \sigma^2(0)(1 + 2\lambda_k t \hbar)$, causing spectral broadening and uncertainty injection
- **Low $\hbar$** (exploitation): Variance is frozen, belief collapses to a peaked distribution
- **Annealing**: Linear schedule $\hbar(t) = \hbar_{\max} - \frac{t}{T}(\hbar_{\max} - \hbar_{\min})$

The dequantized action blends exploitation and exploration:

$$a = \beta \cdot a_{\mathrm{exploit}} + (1 - \beta) \cdot \eta, \qquad \beta = \frac{1}{1 + \hbar}$$

### Fiedler Agent for Fleet Coordination

The Fiedler vector $\mathbf{v}_2$ (eigenvector of $\lambda_2$, the second-smallest Laplacian eigenvalue) gives the **optimal bipartition** of the communication graph. Agents split into groups by sign of $\mathbf{v}_2[i]$, minimizing the cut ratio while maintaining connectivity.

### Harmonic Agent for Oscillatory Behavior

When the agent's environment has periodic structure, the belief state is a sum of harmonics. Each mode $k$ oscillates at its natural frequency $\omega_k$ with amplitude $A_k$ and phase $\phi_k$:

$$c_k(t) = A_k e^{i(\omega_k t + \phi_k)}$$

Energy conservation is exact: $\sum A_k^2$ is constant during free evolution.

---

## The Math

### Spectral Representation

A belief state $\mu \in \mathbb{R}^n$ is represented in the frequency domain as:

$$\hat{\mu}_k = \sum_{t=0}^{n-1} \mu(t) e^{-2\pi i kt/n}, \qquad k = 0, \ldots, n-1$$

### Laplacian Flow

The graph Laplacian $L = D - A$ has eigenvalues $0 = \lambda_0 \leq \lambda_1 \leq \cdots \leq \lambda_{n-1}$ (for a chain graph: $\lambda_k = 2(1 - \cos(\pi k/n))$). Belief evolution under diffusion:

$$\hat{\mu}_k(t) = e^{-\lambda_k t} \hat{\mu}_k(0)$$

Each spectral mode decays at its eigenvalue rate. Low-frequency modes (small $\lambda_k$) persist; high-frequency modes (large $\lambda_k$) are smoothed away.

### Spectral Kalman Filter

Prediction and observation are blended per-frequency:

$$c_k^{\mathrm{update}} = c_k^{\mathrm{pred}} + \frac{\sigma_k^{\mathrm{pred}}}{\sigma_k^{\mathrm{pred}} + \sigma_k^{\mathrm{obs}}} (c_k^{\mathrm{obs}} - c_k^{\mathrm{pred}})$$

$$\sigma_k^{\mathrm{update}} = \sigma_k^{\mathrm{pred}} - \frac{(\sigma_k^{\mathrm{pred}})^2}{\sigma_k^{\mathrm{pred}} + \sigma_k^{\mathrm{obs}}}$$

### Conservation Laws

- **Total probability**: $c_0 = \sum_t \mu(t)$ is preserved under Laplacian flow (since $\lambda_0 = 0$).
- **Spectral energy**: $E = \sum_k |c_k|^2$ is tracked and verified after each update.
- **Drift detection**: $|\Delta E| / E$ and $|\Delta c_0| / c_0$ are monitored as invariant violation metrics.

### Eigenvalue Fingerprinting

An agent's spectral fingerprint is the sorted vector of Laplacian eigenvalues weighted by coefficient magnitudes:

$$\mathbf{f} = (|c_0|, |c_1|, \ldots, |c_{n-1}|)$$

Two agents are "similar" when their fingerprints are close in cosine distance. An anomaly is detected when the fingerprint deviates significantly from the expected eigenvalue decay profile.

### Algebraic Connectivity (Fiedler)

For a graph with Laplacian $L$, the **Fiedler value** $\lambda_2$ (second-smallest eigenvalue) measures algebraic connectivity:

- $\lambda_2 = 0$ → graph is disconnected
- $\lambda_2 > 0$ → graph is connected (larger = more connected)

The **Fiedler vector** $\mathbf{v}_2$ provides the optimal spectral bipartition: nodes with $v_2[i] \geq 0$ form group A, and $v_2[i] < 0$ form group B.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
