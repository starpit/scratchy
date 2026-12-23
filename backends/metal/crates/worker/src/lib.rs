// SPDX-License-Identifier: Apache-2.0
//! The Metal worker: the engine's `Worker` over the build's instantiations.
//!
//! - [`rungs`] is what one model on one chip is stepped at: each rung of a step's rows is an
//!   `Inference` the build names, and a sequence's rows run as steps of exactly a rung's rows.
//! - [`worker`] is the engine's half: [`GpuWorker`] takes what the scheduler scheduled, runs
//!   each request's rows on its rungs and answers with the tokens they sampled.
//! - [`factory`] is the load: the checkpoint's `config.json` and the chip are matched once
//!   against the build's instantiations, and the worker of the one they are is made.

#[cfg(test)]
mod counted;
mod factory;
mod rungs;
mod worker;

pub use factory::MetalWorkerFactory;
pub use rungs::{
    Answered, Chain, Chained, Fed, Flight, Over, Paged, Rows, Rung, Rungs, Sampled, Scores,
    Scoring, Shared, Sharing, Top, Width,
};
pub use worker::GpuWorker;
