//! # lau-spectral-agent
//!
//! Unified spectral agent — belief updates in frequency domain, conservation-aware, GPU-dispatchable.
//!
//! This crate implements an agent whose entire belief update cycle is spectral:
//! observe in frequency domain, predict via spectral evolution, control via spectral projection.

pub mod spectral_agent;
pub mod spectral_observation;
pub mod spectral_prediction;
pub mod spectral_control;
pub mod spectral_communication;
pub mod spectral_conservation;
pub mod dequantization;
pub mod harmonic_agent;
pub mod fiedler_agent;
pub mod plato_agent;

pub use spectral_agent::SpectralAgent;
pub use spectral_observation::{SpectralObservation, HarmonicExtractor};
pub use spectral_prediction::SpectralPredictor;
pub use spectral_control::SpectralController;
pub use spectral_communication::{SpectralCommunicator, SpectralFingerprint};
pub use spectral_conservation::SpectralConservationTracker;
pub use dequantization::DequantizationController;
pub use harmonic_agent::HarmonicAgent;
pub use fiedler_agent::FiedlerAgent;
pub use plato_agent::PlatoAgent;
