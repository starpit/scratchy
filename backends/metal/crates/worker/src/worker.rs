// SPDX-License-Identifier: Apache-2.0
//! The engine's half of the worker: what the scheduler scheduled, run on a model's rungs.
//!
//! A request's rows run on the rungs whose sampled row takes its largest logit, but for the
//! row whose token it emits where it asks for more than that: that row is a step of its own
//! on the rungs that draw it, under penalties where it asks for them.
//!
//! A step that is one row of one request, which emits it, is handed to the device and not
//! waited for, as main's is: the engine takes the step back unresolved and schedules the next,
//! whose token is the one this samples, read on the device ([`Chained`]). So the device runs
//! one such step after another with no wait for the host between them. Any other step waits
//! for every step before it first.

use std::collections::VecDeque;
use std::sync::Arc;

use rand::{Rng as _, SeedableRng as _};
use scratchy_core_common::{LogprobsOutput, RequestId, fnv_seed, seed_to_uniform};
use scratchy_serving_engine::core_client::DrainDoor;
use scratchy_serving_engine::error::EngineError;
use scratchy_serving_engine::executor::{KnockCell, ModelRunnerOutput, OwedPiece, StepAnswers};
use scratchy_serving_scheduler::scheduler::output::SchedulerOutput;
use scratchy_serving_worker::error::{ExecutorError, ExecutorResult};
use scratchy_serving_worker::input_batch::{InputBatch, ReqSlice};
use scratchy_serving_worker::worker::{SequenceState, Worker};
use scratchy_target_metal_kernels::launch::{Failure, Widest};

use crate::rungs::{Chained, Draw, Rows, Rungs, Sampled, Scoring, Shared, Sharing, Top};

/// How a request has the row it emits sampled: which of the build's rungs run that row.
#[derive(Clone, Copy)]
enum Asks {
    /// Its largest logit.
    Largest,
    /// Drawn from its distribution.
    Drawn,
    /// Drawn, under penalties that read the request's history.
    Penalized,
}

/// The rungs a step handed to the device and not waited for runs on: those whose row takes
/// its largest logit, or those that draw it. A row drawn under penalties reads the tokens
/// before it on the host, so its step is never one.
#[derive(Clone, Copy)]
enum Chains {
    Largest,
    Drawn,
}

/// A step handed to the device whose token the host has not read: its request, and the
/// piece of the step's answer that token is.
struct Ahead<Flight> {
    flight: Flight,
    request: RequestId,
    piece: OwedPiece,
}

/// Read the token of the oldest step of `ahead`, once the device has finished it: the
/// request's next, and its step's answer, which fails where the device failed the step.
/// Whether there was one.
fn land<Ru: Chained, M: Widest>(
    rungs: &mut Ru,
    on: &Shared<Ru::Weights, Ru::Kept, M>,
    batch: &mut InputBatch,
    ahead: &mut VecDeque<Ahead<Ru::Flight>>,
) -> bool {
    let Some(oldest) = ahead.pop_front() else {
        return false;
    };
    match rungs.land(on, oldest.flight) {
        Ok(sampled) => {
            batch.resolve(oldest.request, sampled.id());
            oldest.piece.land([(0, sampled.id())]);
        }
        Err(failure) => oldest.piece.fail(failure),
    }
    true
}

/// Read the token of every step of `ahead`, waiting for each.
fn land_all<Ru: Chained, M: Widest>(
    rungs: &mut Ru,
    on: &Shared<Ru::Weights, Ru::Kept, M>,
    batch: &mut InputBatch,
    ahead: &mut VecDeque<Ahead<Ru::Flight>>,
) {
    while land(rungs, on, batch, ahead) {}
}

/// Read the token of each step of `ahead` the device has finished, oldest first, waiting
/// for none.
fn land_finished<Ru: Chained, M: Widest>(
    rungs: &mut Ru,
    on: &Shared<Ru::Weights, Ru::Kept, M>,
    batch: &mut InputBatch,
    ahead: &mut VecDeque<Ahead<Ru::Flight>>,
) {
    while (ahead.front()).is_some_and(|oldest| Ru::landed(on, &oldest.flight)) {
        land(rungs, on, batch, ahead);
    }
}

/// Wait for the device to finish the oldest step of `ahead`, no longer than the shortest
/// wait it has. Whether there was a step to wait for.
fn await_oldest<Ru: Chained, M: Widest>(
    on: &Shared<Ru::Weights, Ru::Kept, M>,
    ahead: &VecDeque<Ahead<Ru::Flight>>,
) -> bool {
    ahead.front().is_some_and(|oldest| {
        Ru::awaited(on, &oldest.flight);
        true
    })
}

/// Leave of `ahead` only the newest step, and only where it is `request`'s: the one a step
/// of `request` handed to the device now comes after.
fn keep_newest<Ru: Chained, M: Widest>(
    rungs: &mut Ru,
    on: &Shared<Ru::Weights, Ru::Kept, M>,
    batch: &mut InputBatch,
    ahead: &mut VecDeque<Ahead<Ru::Flight>>,
    request: RequestId,
) {
    if ahead.iter().any(|step| step.request != request) {
        land_all(rungs, on, batch, ahead);
    }
    while ahead.len() > 1 {
        land(rungs, on, batch, ahead);
    }
}

/// Hand the device a step of `rows`, one row of `request`, and keep it in `ahead`: after the
/// newest step there, whose token it reads on the device, or the first of a chain, whose
/// token is `rows`' own.
fn hand<Ru: Chained, M: Widest>(
    rungs: &mut Ru,
    on: &mut Shared<Ru::Weights, Ru::Kept, M>,
    ahead: &mut VecDeque<Ahead<Ru::Flight>>,
    rows: Rows<'_>,
    request: RequestId,
    piece: OwedPiece,
) -> Result<(), Failure> {
    let flight = match ahead.back() {
        Some(newest) => rungs.follow(on, &newest.flight, rows)?,
        None => rungs.start(on, rows)?,
    };
    ahead.push_back(Ahead {
        flight,
        request,
        piece,
    });
    Ok(())
}

/// What a request asks of the rows it emits, kept from its first step to its last: how each
/// is sampled, and how many of its most likely tokens are scored beside it, where the
/// request asks for logprobs.
struct Asked {
    request: RequestId,
    asks: Asks,
    draw: Draw,
    scored: Option<Top>,
}

/// Run `rows` but the last on `rungs`, and the last, the row its request emits, as a step of
/// its own on `emits`: the token that step sampled.
fn emit<R, Emits, M>(
    rungs: &mut R,
    emits: &mut Emits,
    on: &mut Shared<R::Weights, R::Kept, M>,
    rows: Rows<'_>,
) -> Result<Option<Sampled>, Failure>
where
    R: Rungs,
    Emits: Rungs<Weights = R::Weights, Kept = R::Kept>,
    M: Widest,
{
    let (before, last) = rows.last();
    let largest = rungs.run(on, before)?;
    Ok(emits.run(on, last)?.or(largest))
}

/// What the rungs of a worker step on: the one device, weights, pool, and buffer of regions,
/// which is as large as the largest region among them all.
pub type On<R, Drawn, Penalized, Largest, Draws, Penalizes> = Shared<
    <R as Rungs>::Weights,
    <R as Rungs>::Kept,
    Sharing<
        R,
        Sharing<Drawn, Sharing<Penalized, Sharing<Largest, Sharing<Draws, Sharing<Penalizes>>>>>,
    >,
>;

/// The worker of one model on one chip, generic over its rungs: each a `Rung<I: Inference>`
/// the build names. It holds the model once, and a step of the engine's is each scheduled
/// request's rows run on the rungs, one request after another: on `rungs`, and the row a
/// request emits on `drawn` or `penalized` where it asks to be drawn. Where it asks for
/// logprobs, that row runs on the one of `scored` that samples it so (its largest logit,
/// drawn, drawn under penalties), which scores it too.
pub struct GpuWorker<R: Chained, Drawn: Chained, Penalized, Largest, Draws, Penalizes> {
    on: On<R, Drawn, Penalized, Largest, Draws, Penalizes>,
    rungs: R,
    drawn: Drawn,
    penalized: Penalized,
    scored: (Largest, Draws, Penalizes),
    batch: InputBatch,
    /// The steps of `rungs`, and of `drawn`, handed to the device whose tokens the host has
    /// not read, oldest first: one request's, on one of the two, and no more than two. Room
    /// for them is held from the start.
    largest_ahead: VecDeque<Ahead<R::Flight>>,
    drawn_ahead: VecDeque<Ahead<Drawn::Flight>>,
    /// The answers of the steps the engine was handed back unresolved, each reused once
    /// nothing holds it.
    answers: StepAnswers,
    /// What the engine resolves a step it was handed back unresolved through. There is none
    /// until it gives one, and no step is handed back unresolved before.
    door: Option<DrainDoor>,
    /// What each request in flight asks: room for one a sequence of the pool is held from
    /// the start, so a step that meets a new request allocates nothing.
    asked: Vec<Asked>,
    /// The generator of each request in flight that states a seed, held the same way.
    seeded: Vec<(RequestId, rand::rngs::StdRng)>,
    /// The output the engine handed back, which answers the next step.
    spent: ModelRunnerOutput,
    /// The token each request of a step emitted, in the step's order.
    emitted: Vec<Option<u32>>,
    /// The scores of the token each request of a step emitted, in the step's order: none
    /// where the request asked for none.
    scores: Vec<Option<Vec<LogprobsOutput>>>,
}

impl<R, Drawn, Penalized, Largest, Draws, Penalizes>
    GpuWorker<R, Drawn, Penalized, Largest, Draws, Penalizes>
where
    R: Chained,
    Drawn: Chained<Weights = R::Weights, Kept = R::Kept>,
    Penalized: Rungs,
    Largest: Rungs,
    Draws: Rungs,
    Penalizes: Rungs,
{
    /// The worker of a model held on a device, serving blocks of `block` rows.
    pub fn new(
        on: On<R, Drawn, Penalized, Largest, Draws, Penalizes>,
        (rungs, drawn, penalized): (R, Drawn, Penalized),
        scored: (Largest, Draws, Penalizes),
        block: scratchy_core_common::KvBlockTokens,
    ) -> Self {
        Self {
            on,
            rungs,
            drawn,
            penalized,
            scored,
            batch: InputBatch::new(block),
            largest_ahead: VecDeque::with_capacity(2),
            drawn_ahead: VecDeque::with_capacity(2),
            answers: StepAnswers::default(),
            door: None,
            asked: Vec::with_capacity(R::SEQUENCES),
            seeded: Vec::with_capacity(R::SEQUENCES),
            spent: ModelRunnerOutput::empty(),
            emitted: Vec::new(),
            scores: Vec::new(),
        }
    }

    /// Keep what each request new to `scheduled` asks, and drop what those it finished did.
    fn ask(&mut self, scheduled: &SchedulerOutput) {
        let finished = |request: &RequestId| scheduled.finished_req_ids.contains(request);
        self.asked.retain(|asked| !finished(&asked.request));
        self.seeded.retain(|(request, _)| !finished(request));
        for new in &scheduled.scheduled_new_reqs {
            let Some(params) = &new.sampling_params else {
                continue;
            };
            let request = new.req_id;
            self.asked.retain(|asked| asked.request != request);
            self.seeded.retain(|(seeded, _)| *seeded != request);
            // A request whose rows take their largest logit, unscored, asks nothing. One whose
            // rows take their largest logit draws nothing of a generator.
            let scored = Top::of(params);
            let asks = match (params.is_greedy(), params.reads_history()) {
                (true, _) if scored.is_none() => continue,
                (true, _) => Asks::Largest,
                (false, false) => Asks::Drawn,
                (false, true) => Asks::Penalized,
            };
            self.asked.push(Asked {
                request,
                asks,
                draw: Draw::of(params),
                scored,
            });
            if params.is_greedy() {
                continue;
            }
            if let Some(seed) = params.seed {
                let generator = rand::rngs::StdRng::seed_from_u64(seed);
                self.seeded.push((request, generator));
            }
        }
    }

    /// Whether `scheduled` is a step handed to the device and not waited for: the request
    /// it is one row of, the rungs that row runs on where the request emits it, and what the
    /// engine resolves the step through.
    fn alone(&self, scheduled: &SchedulerOutput) -> Option<(RequestId, Chains, DrainDoor)> {
        let door = self.door.as_ref()?;
        let mut rows = scheduled.num_scheduled_tokens.iter();
        let (Some((request, 1)), None) = (rows.next(), rows.next()) else {
            return None;
        };
        let asked = self.asked.iter().find(|asked| asked.request == *request);
        // A step that scores its row is read before the next: its scores are the host's.
        let chains = match asked.map(|asked| (asked.asks, asked.scored)) {
            None | Some((Asks::Largest, None)) => Chains::Largest,
            Some((Asks::Drawn, None)) => Chains::Drawn,
            Some((Asks::Penalized, None) | (_, Some(_))) => return None,
        };
        Some((*request, chains, door.clone()))
    }

    /// Read the token of every step handed to the device, waiting for each.
    fn land_all(&mut self) {
        let (on, batch) = (&self.on, &mut self.batch);
        land_all(&mut self.rungs, on, batch, &mut self.largest_ahead);
        land_all(&mut self.drawn, on, batch, &mut self.drawn_ahead);
    }

    /// How `request`'s rows of this step have the one they sample sampled, and what the
    /// request asks of it. A row is drawn only where the request emits its token: its uniform
    /// is then its generator's next where it states a seed, and else a hash of the request
    /// and how many tokens it has generated, as on every backend. A chunk short of the
    /// request's history, and a request that asked nothing, take their largest logit, and
    /// leave a generator where it is. Beside them, how many of the row's most likely tokens
    /// are scored with the one it emits, where the request asks for logprobs.
    fn asked(&mut self, request: &ReqSlice) -> (Asks, Draw, Option<Top>) {
        let asked = (self.asked.iter()).find(|asked| asked.request == request.req_id);
        let Some(asked) = asked.filter(|_| request.emits_token) else {
            return (Asks::Largest, Draw::of(&Default::default()), None);
        };
        if let Asks::Largest = asked.asks {
            return (Asks::Largest, asked.draw, asked.scored);
        }
        let generator = (self.seeded.iter_mut()).find(|(seeded, _)| *seeded == request.req_id);
        let seed = match generator {
            Some((_, generator)) => generator.random::<u32>(),
            None => fnv_seed(
                request.req_id,
                self.batch.num_generated(request.req_id) as u32,
            ),
        };
        let draw = asked.draw.by(seed_to_uniform(seed));
        (asked.asks, draw, asked.scored)
    }
}

impl<R, Drawn, Penalized, Largest, Draws, Penalizes> Worker
    for GpuWorker<R, Drawn, Penalized, Largest, Draws, Penalizes>
where
    R: Chained + Send,
    Drawn: Chained<Weights = R::Weights, Kept = R::Kept> + Send,
    Penalized: Rungs<Weights = R::Weights, Kept = R::Kept> + Send,
    Largest: Scoring<Weights = R::Weights, Kept = R::Kept> + Send,
    Draws: Scoring<Weights = R::Weights, Kept = R::Kept> + Send,
    Penalizes: Scoring<Weights = R::Weights, Kept = R::Kept> + Send,
    R::Flight: Send,
    Drawn::Flight: Send,
    On<R, Drawn, Penalized, Largest, Draws, Penalizes>: Send,
{
    /// The factory made the device and loaded the model: a worker exists only loaded.
    fn init_device(&mut self) -> ExecutorResult<()> {
        Ok(())
    }

    fn load_model(&mut self) -> ExecutorResult<()> {
        Ok(())
    }

    /// The pool is held with the model, at its type's size: the engine's count is the pool's
    /// own ([`Self::kv_cache_num_blocks_override`]).
    fn initialize_cache(&mut self, _gpu_blocks: usize, _cpu_blocks: usize) -> ExecutorResult<()> {
        Ok(())
    }

    /// What the pool holds: the size of what the model keeps from step to step.
    fn determine_available_memory(&mut self) -> ExecutorResult<usize> {
        Ok(R::KEPT.get() as usize)
    }

    fn execute_model(&mut self, scheduled: &SchedulerOutput) -> ExecutorResult<ModelRunnerOutput> {
        self.ask(scheduled);
        self.batch.update_states(scheduled);
        (self.batch.open_step(scheduled))
            .map_err(|failed| ExecutorError::WorkerExecution(failed.to_string()))?;
        let mut output = std::mem::replace(&mut self.spent, ModelRunnerOutput::empty());
        self.emitted.clear();
        // A step handed to the device and not waited for comes after the newest step ahead,
        // where that one is its request's on its rungs. Every other step ahead is read first,
        // and so is every one where this step is no such step.
        let alone = self.alone(scheduled);
        let (on, batch) = (&self.on, &mut self.batch);
        match &alone {
            Some((request, Chains::Largest, _)) => {
                land_all(&mut self.drawn, on, batch, &mut self.drawn_ahead);
                keep_newest(
                    &mut self.rungs,
                    on,
                    batch,
                    &mut self.largest_ahead,
                    *request,
                );
            }
            Some((request, Chains::Drawn, _)) => {
                land_all(&mut self.rungs, on, batch, &mut self.largest_ahead);
                keep_newest(&mut self.drawn, on, batch, &mut self.drawn_ahead, *request);
            }
            None => self.land_all(),
        }
        if scheduled.total_num_scheduled_tokens == 0 {
            output.refill_ordered([], []);
            return Ok(output);
        }
        let prepared = self.batch.prepare_inputs(scheduled);
        if let (Some((_, chains, door)), [request]) = (alone, &prepared.req_inputs[..])
            && request.emits_token
        {
            let (_, draw, _) = self.asked(request);
            let (prompt, generated) = self.batch.history(request.req_id);
            let rows = Rows {
                tokens: &prepared.flat_token_ids[request.token_start..][..request.token_count],
                position: prepared.flat_positions[request.token_start],
                pages: &prepared.attn_meta.block_ids[0],
                draw,
                prompt,
                generated,
            };
            let step = self.answers.open();
            let (on, piece, id) = (&mut self.on, step.owe(), request.req_id);
            let handed = match chains {
                Chains::Largest => {
                    let ahead = &mut self.largest_ahead;
                    hand(&mut self.rungs, on, ahead, rows, id, piece)
                }
                Chains::Drawn => hand(&mut self.drawn, on, &mut self.drawn_ahead, rows, id, piece),
            };
            handed.map_err(|failure| ExecutorError::WorkerExecution(failure.to_string()))?;
            self.batch.commit_in_flight(id, request.token_count);
            output.rearm_landed([id], step.defer(door));
            self.batch.reclaim_buffers(prepared);
            return Ok(output);
        }
        // The step waits for the device: every step ahead is read before it runs.
        self.land_all();
        let requests = (prepared.req_inputs.iter()).zip(&prepared.attn_meta.block_ids);
        self.scores.clear();
        for (request, pages) in requests {
            let (asks, draw, scored) = self.asked(request);
            let (prompt, generated) = self.batch.history(request.req_id);
            let rows = Rows {
                tokens: &prepared.flat_token_ids[request.token_start..][..request.token_count],
                position: prepared.flat_positions[request.token_start],
                pages,
                draw,
                prompt,
                generated,
            };
            // Rows whose sampled one takes its largest logit, unscored, run whole. Where the
            // row a request emits is drawn or scored, the rows before it run so, and it is a
            // step of its own on the rungs that draw it, or that score it as they sample it.
            let (on, rungs) = (&mut self.on, &mut self.rungs);
            let (largest, draws, penalizes) = &mut self.scored;
            let ran = match (asks, scored) {
                (Asks::Largest, None) => rungs.run(on, rows),
                (Asks::Drawn, None) => emit(rungs, &mut self.drawn, on, rows),
                (Asks::Penalized, None) => emit(rungs, &mut self.penalized, on, rows),
                (Asks::Largest, Some(_)) => emit(rungs, largest, on, rows),
                (Asks::Drawn, Some(_)) => emit(rungs, draws, on, rows),
                (Asks::Penalized, Some(_)) => emit(rungs, penalizes, on, rows),
            };
            let sampled =
                ran.map_err(|failure| ExecutorError::WorkerExecution(failure.to_string()))?;
            let emitted = (sampled.filter(|_| request.emits_token)).map(|token| token.id());
            (self.batch).commit_step(
                request.req_id,
                emitted.as_slice(),
                request.token_count,
                false,
            );
            self.emitted.push(emitted);
            // The scores of the token it emitted, of the step that sampled it.
            let scores = scored.filter(|_| emitted.is_some()).map(|top| match asks {
                Asks::Largest => largest.scores(top),
                Asks::Drawn => draws.scores(top),
                Asks::Penalized => penalizes.scores(top),
            });
            self.scores.push(scores.map(|scores| vec![scores]));
        }
        output.refill_ordered(
            prepared.req_inputs.iter().map(|request| request.req_id),
            self.emitted.iter().copied(),
        );
        // A step some request of which asked for logprobs answers them, a request each: a
        // list of as many entries as the step has requests, which the engine keeps.
        if self.scores.iter().any(Option::is_some) {
            output.logprobs = Some(std::mem::take(&mut self.scores));
        }
        self.batch.reclaim_buffers(prepared);
        Ok(output)
    }

    fn recycle_output(&mut self, spent: ModelRunnerOutput) {
        self.spent = spent;
    }

    /// The engine resolves a step it was handed back unresolved through `door`: from here
    /// on a step of one row may be handed to the device and not waited for.
    fn set_drain_door(&mut self, door: DrainDoor) {
        self.door = Some(door);
    }

    /// Read the token of each step the device has finished, and say whether `cell`'s step
    /// is answered. With no step ahead it never will be: it fails.
    ///
    /// The engine asks again after a sleep it wakes from blind, so a step's token would be
    /// read up to that sleep after the device finished it. Where the step is still running,
    /// this waits on the device for it first, a millisecond at most: the token is read as
    /// the device finishes the step, and the engine is back to hand it more within one.
    fn drain_ready(&mut self, cell: &Arc<dyn KnockCell>) -> bool {
        let (on, batch) = (&self.on, &mut self.batch);
        if !cell.is_filled() && !await_oldest::<R, _>(on, &self.largest_ahead) {
            await_oldest::<Drawn, _>(on, &self.drawn_ahead);
        }
        land_finished(&mut self.rungs, on, batch, &mut self.largest_ahead);
        land_finished(&mut self.drawn, on, batch, &mut self.drawn_ahead);
        if !cell.is_filled() && self.largest_ahead.is_empty() && self.drawn_ahead.is_empty() {
            cell.fill_err(EngineError::Executor(
                "no step handed to the device answers this one".into(),
            ));
        }
        cell.is_filled()
    }

    /// A sequence holds as many rows as its pages do.
    fn kv_max_addressable_tokens(&self) -> Option<usize> {
        Some(R::SEQUENCE_ROWS)
    }

    /// The pool is held at its type's size: exactly its pages.
    fn kv_cache_num_blocks_override(&self) -> Option<usize> {
        Some(R::PAGES)
    }

    /// A block is a page of the pool: its share of what is kept.
    fn kv_block_bytes(&self, _block: scratchy_core_common::KvBlockTokens) -> Option<usize> {
        Some(R::KEPT.get() as usize / R::PAGES)
    }

    /// A paged KV and nothing beside it.
    fn sequence_state(&self) -> SequenceState {
        SequenceState::Kv
    }

    /// No stage of a step reads a grammar.
    fn set_grammar_vocab(
        &mut self,
        _vocab: Option<&scratchy_serving_engine::grammar_vocab::GrammarVocab>,
    ) {
    }

    /// Every step handed to the device is read, so each one's answer is given. What is held
    /// is released as the worker drops.
    fn shutdown(&mut self) {
        self.land_all();
    }

    fn rank(&self) -> usize {
        0
    }

    fn local_rank(&self) -> usize {
        0
    }

    fn is_driver_worker(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    //! The worker as the engine steps it, at the scope the build names
    //! (`--features scratchy-models/smollm2-135m`). It needs a Metal 4 GPU and the checkpoint
    //! in the local Hub cache (`scr model pull`).

    use std::sync::{Arc, Mutex, PoisonError};

    use scratchy_core_common::{Request, SamplingParams};
    use scratchy_core_config::{SchedulerConfig, SchedulerPolicy};
    use scratchy_serving_engine::core_client::{EngineCoreClient as _, InprocClient};
    use scratchy_serving_engine::engine_core::{EngineCoreConfig, StepOutcome};
    use scratchy_serving_engine::error::EngineResult;
    use scratchy_serving_engine::executor::Executor;
    use scratchy_serving_engine::grammar_vocab::GrammarVocab;
    use scratchy_serving_engine::spec_decode::SpecDecodeBackend;
    use scratchy_serving_scheduler::scheduler::SnapshotBudget;
    use scratchy_serving_worker::uniproc::UniProcExecutor;
    use scratchy_serving_worker::worker_factory::{
        Hub, VerifySeqs, WorkerCreateConfig, WorkerFactory as _,
    };

    use super::*;
    use crate::MetalWorkerFactory;
    use crate::counted::allocations;

    const REPO: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";
    /// The prompt's tokens: a rung's rows.
    const PROMPT: [u32; 8] = [26843, 563, 253, 1789, 282, 4649, 30, 198];
    /// The tokens the request generates, and the decode steps the first of them are left
    /// to fill what a step reuses.
    const GENERATED: u32 = 48;
    const WARMUP: usize = 4;

    /// The engine's executor over the worker, each call's allocations counted on the thread
    /// that steps it, in the order the engine made them: the rows a step ran and what running
    /// them allocated, and no rows beside what a read of the finished steps did.
    struct Counted {
        stepped: UniProcExecutor,
        calls: Arc<Mutex<Vec<(usize, u64)>>>,
    }

    impl Counted {
        fn called(&self, rows: usize, allocated: u64) {
            (self.calls.lock().unwrap_or_else(PoisonError::into_inner)).push((rows, allocated));
        }
    }

    impl Executor for Counted {
        fn execute_model(
            &mut self,
            scheduled: &SchedulerOutput,
        ) -> EngineResult<ModelRunnerOutput> {
            let (ran, allocated) = allocations(|| self.stepped.execute_model(scheduled));
            self.called(scheduled.total_num_scheduled_tokens, allocated);
            ran
        }

        fn drain_ready(&mut self, cell: &Arc<dyn KnockCell>) -> bool {
            let (ready, allocated) = allocations(|| self.stepped.drain_ready(cell));
            self.called(0, allocated);
            ready
        }

        fn recycle_output(&mut self, spent: ModelRunnerOutput) {
            self.stepped.recycle_output(spent);
        }

        fn spec_decode_backend(&mut self) -> Option<&mut dyn SpecDecodeBackend> {
            self.stepped.spec_decode_backend()
        }

        fn pipelines_speculative_steps(&self) -> bool {
            self.stepped.pipelines_speculative_steps()
        }

        fn kv_addressing(&self) -> scratchy_core_common::KvAddressing {
            self.stepped.kv_addressing()
        }

        fn hybrid_kv_stores(&self) -> scratchy_core_common::HybridKvStores {
            self.stepped.hybrid_kv_stores()
        }

        fn kv_backing(&self) -> scratchy_core_common::KvBacking {
            self.stepped.kv_backing()
        }

        fn snapshot_budget(&self) -> Option<SnapshotBudget> {
            self.stepped.snapshot_budget()
        }

        fn set_grammar_vocab(&mut self, vocab: Option<&GrammarVocab>) {
            self.stepped.set_grammar_vocab(vocab);
        }

        fn initialize_cache(&mut self, gpu_blocks: usize, cpu_blocks: usize) -> EngineResult<()> {
            self.stepped.initialize_cache(gpu_blocks, cpu_blocks)
        }

        fn determine_available_memory(&mut self) -> EngineResult<Vec<usize>> {
            self.stepped.determine_available_memory()
        }

        fn check_health(&self) -> EngineResult<()> {
            self.stepped.check_health()
        }

        fn sleep(&mut self, level: u32) -> EngineResult<()> {
            self.stepped.sleep(level)
        }

        fn wake_up(&mut self, tags: Option<&[String]>) -> EngineResult<()> {
            self.stepped.wake_up(tags)
        }

        fn is_sleeping(&self) -> bool {
            self.stepped.is_sleeping()
        }

        fn embed(&mut self, sequences: Vec<Vec<u32>>) -> EngineResult<Vec<Vec<f32>>> {
            self.stepped.embed(sequences)
        }

        fn shutdown(&mut self) {
            self.stepped.shutdown();
        }

        fn set_drain_door(&mut self, door: DrainDoor) {
            self.stepped.set_drain_door(door);
        }

        fn pin_driving_thread(&self) -> EngineResult<()> {
            self.stepped.pin_driving_thread()
        }
    }

    /// The checkpoint's directory in the local Hub cache.
    fn cached() -> std::path::PathBuf {
        let root = hf_hub_downloader::cache::default_root();
        let config = hf_hub_downloader::cache::cached_path(&root, REPO, "main", "config.json")
            .unwrap_or_else(|| panic!("{REPO}: not in the local Hub cache (`scr model pull`)"));
        config.parent().expect("a file's directory").to_path_buf()
    }

    /// The calls of the engine's executor, in order: the rows of each and its allocations.
    type Calls = Arc<Mutex<Vec<(usize, u64)>>>;

    /// The engine over the worker the factory makes of the cached checkpoint, as what serves
    /// a model builds it, its pipeline started: a sequence at a time, steps handed to the
    /// device without waiting.
    fn serving() -> (InprocClient, Calls) {
        let dir = cached();
        let block = (MetalWorkerFactory.required_block_size()).expect("Metal states its block");
        let asked = WorkerCreateConfig {
            model_path: dir.display().to_string(),
            dtype: "auto".to_string(),
            hub: Hub::default(),
            block_size: block,
            max_num_batched_tokens: 1024,
            max_num_seqs: None,
            enable_prefix_caching: true,
            gpu_memory_utilization: 0.9,
            pooling_strategy: "auto".to_string(),
            is_pooling: false,
            tp_rank: 0,
            tp_world_size: 1,
            pp_rank: 0,
            pp_size: 1,
            lora_adapter: None,
            kv_cache_dtype: "auto".to_string(),
            calculate_kv_scales: false,
            eos_token_ids: Vec::new(),
            max_model_len: None,
            draft: None,
            verify_seqs: VerifySeqs::Off,
            draft_model_dtype: None,
        };
        let (mut worker, ..) =
            (MetalWorkerFactory.create(asked)).expect("the build names the checkpoint");
        let pages = worker.kv_cache_num_blocks_override().expect("a held pool");
        let reach = (worker.kv_max_addressable_tokens()).expect("a sequence's rows");
        worker.initialize_cache(pages, 0).expect("the pool");

        let calls = Arc::new(Mutex::new(Vec::new()));
        let counted = Counted {
            stepped: UniProcExecutor::new_pre_initialized(worker),
            calls: calls.clone(),
        };
        let config = EngineCoreConfig {
            scheduler_config: SchedulerConfig {
                max_num_batched_tokens: 1024,
                max_num_seqs: 1,
                policy: SchedulerPolicy::Fcfs,
                enable_chunked_prefill: true,
                async_scheduling: Some(true),
                ..Default::default()
            },
            max_model_len: reach,
            num_gpu_blocks: pages,
            block_size: block,
            engine_index: 0,
            async_scheduling: true,
            use_spec_decode: false,
            proposer_config: None,
            eos_token_ids: Vec::new(),
            grammar_tokens: None,
            is_pooling: false,
            enable_prefix_caching: true,
            hybrid_kv: None,
        };
        let mut client = InprocClient::new(config, Box::new(counted));
        client.start_pipeline();
        (client, calls)
    }

    /// Run a request of `prompt` under `params` to its end: each token it emitted, and the
    /// scores it was answered beside that token.
    fn generate(
        client: &mut InprocClient,
        prompt: &[u32],
        params: SamplingParams,
    ) -> Vec<(u32, Option<LogprobsOutput>)> {
        let bound = (client.engine().token_window()).bound(prompt.len(), params.max_tokens, false);
        client.engine_mut().add_request(Request::new(
            RequestId::mint(),
            prompt.to_vec(),
            params,
            0.0,
            0,
            0,
            None,
            bound,
        ));
        let mut generated = Vec::new();
        while client.has_unfinished_requests() {
            match client.get_output().expect("a step") {
                StepOutcome::Progressed { outputs, .. } => {
                    for each in &outputs.outputs {
                        let mut scores = each.new_logprobs.iter().flatten().cloned();
                        for token in &each.new_token_ids {
                            generated.push((*token, scores.next()));
                        }
                    }
                }
                StepOutcome::Stalled | StepOutcome::Idle => panic!("the request stalled"),
            }
        }
        generated
    }

    /// A decode step of the worker allocates nothing, stepped as the engine steps it: one
    /// request's prompt, then each of its tokens a step of one row, scheduled while the step
    /// before it may still run and answered when the device has finished it. Counted is the
    /// worker's whole step on the thread that steps it — what it asks of the engine's batch,
    /// what it hands the device, and what it reads back.
    #[test]
    fn a_decode_step_allocates_nothing_as_the_engine_steps_it() {
        let (mut client, calls) = serving();
        let params = SamplingParams {
            max_tokens: Some(GENERATED),
            ..Default::default()
        };
        let generated = generate(&mut client, &PROMPT, params);
        drop(client);
        assert_eq!(generated.len(), GENERATED as usize);
        assert!(generated.iter().all(|(_, scores)| scores.is_none()));

        // The calls from the request's first steps of one row on: those fill what a step
        // reuses.
        let calls = calls.lock().unwrap_or_else(PoisonError::into_inner);
        let decodes = |calls: &[(usize, u64)]| calls.iter().filter(|(rows, _)| *rows == 1).count();
        let warm = (0..calls.len()).find(|&to| decodes(&calls[..to]) == WARMUP);
        let steady = &calls[warm.expect("decode steps past the first")..];
        assert_eq!(decodes(steady), GENERATED as usize - 1 - WARMUP);
        // Under debug assertions objc2 checks each message it sends against the method's
        // encoding, which it allocates to parse: that build's count is objc2's.
        assert!(
            cfg!(debug_assertions) || steady.iter().all(|&(_, allocated)| allocated == 0),
            "(rows, allocations) of each call: {steady:?}"
        );
    }

    /// A prompt of fewer rows than a rung is answered as main answers it. Main at
    /// `10100a03ac` on an M5, greedy, handed these twenty-eight tokens as a whole prompt,
    /// emits these seventeen (`metal_o2_logits`, `o2_smollm2_135m`, its third prompt): it
    /// runs the prompt as one step of its rung of 64, on that rung's kernels, which round
    /// apart from those of the narrower rungs. Here the prompt is that step too, the rows
    /// past its last no sequence's.
    #[test]
    fn a_prompt_of_fewer_rows_than_a_rung_is_answered_as_main_answers_it() {
        const MAINS_PROMPT: [u32; 28] = [
            36971, 281, 1296, 1890, 8545, 1701, 260, 6376, 5117, 4461, 981, 260, 1194, 564, 2382,
            418, 21822, 28, 284, 732, 1791, 13739, 43464, 24484, 4566, 281, 1062, 30,
        ];
        const MAINS_TOKENS: [u32; 17] = [
            2, 198, 1, 520, 9531, 198, 504, 6376, 4541, 4461, 981, 260, 1194, 975, 282, 13739,
            43464,
        ];
        let (mut client, _) = serving();
        let params = SamplingParams {
            max_tokens: Some(MAINS_TOKENS.len() as u32),
            temperature: 0.0,
            ..Default::default()
        };
        let generated = generate(&mut client, &MAINS_PROMPT, params);
        let tokens: Vec<u32> = generated.iter().map(|(token, _)| *token).collect();
        assert_eq!(tokens, MAINS_TOKENS);
    }

    /// A request that asks for logprobs is answered, beside each token it emits, that token's
    /// score and those of the row's most likely tokens, as many as it asks for: the same
    /// tokens an unscored request emits, each the likeliest of its row where the request
    /// takes its largest logit, and whichever it drew where it draws.
    #[test]
    fn a_request_that_asks_for_logprobs_is_answered_each_tokens_scores() {
        const TOP: usize = 5;
        let (mut client, _) = serving();
        let largest = SamplingParams {
            max_tokens: Some(GENERATED),
            temperature: 0.0,
            ..Default::default()
        };
        let plain = generate(&mut client, &PROMPT, largest.clone());
        let scored = generate(
            &mut client,
            &PROMPT,
            SamplingParams {
                logprobs: Some(TOP as i32),
                ..largest
            },
        );
        assert_eq!(scored.len(), GENERATED as usize);
        let tokens = |of: &[(u32, Option<LogprobsOutput>)]| -> Vec<u32> {
            of.iter().map(|(token, _)| *token).collect()
        };
        assert_eq!(tokens(&scored), tokens(&plain));
        for (token, scores) in &scored {
            let scores = scores.as_ref().expect("each token's scores");
            assert_eq!((scores.sampled.token_id, scores.sampled.rank), (*token, 1));
            assert!(scores.sampled.logprob <= 0.0);
            let top = &scores.top_logprobs;
            assert_eq!(top.len(), TOP);
            assert_eq!(top[0].token_id, *token);
            assert_eq!(top[0].logprob, scores.sampled.logprob);
            assert!(top.iter().map(|each| each.rank).eq(1..=TOP as u32));
            assert!(
                top.windows(2)
                    .all(|pair| pair[0].logprob >= pair[1].logprob)
            );
        }

        // A drawn token is scored at its own rank, and with no token beside it where the
        // request asks for none.
        let drawn = generate(
            &mut client,
            &PROMPT,
            SamplingParams {
                max_tokens: Some(GENERATED),
                temperature: 1.5,
                seed: Some(7),
                logprobs: Some(0),
                ..Default::default()
            },
        );
        assert_eq!(drawn.len(), GENERATED as usize);
        for (token, scores) in &drawn {
            let scores = scores.as_ref().expect("each token's scores");
            assert_eq!(scores.sampled.token_id, *token);
            assert!(scores.sampled.rank >= 1 && scores.sampled.logprob <= 0.0);
            assert!(scores.top_logprobs.is_empty());
        }
        assert!(drawn.iter().any(|(_, scores)| {
            scores
                .as_ref()
                .is_some_and(|scores| scores.sampled.rank > 1)
        }));
    }
}
