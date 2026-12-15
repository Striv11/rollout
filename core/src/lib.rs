//! Dependency-free reinforcement learning core for the rollout playground.
//!
//! Everything (RNG, environments, learners) is written from scratch so the
//! same code runs natively in tests and in the browser as WebAssembly.

pub mod dqn;
pub mod env;
pub mod nn;
pub mod qlearn;
pub mod rng;
pub mod snake;
