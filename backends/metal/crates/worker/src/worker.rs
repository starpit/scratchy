// SPDX-License-Identifier: Apache-2.0
//! The engine's half of the worker: what the scheduler scheduled, run on a model's rungs.

use scratchy_serving_engine::executor::ModelRunnerOutput;
use scratchy_serving_scheduler::scheduler::output::SchedulerOutput;
use scratchy_serving_worker::error::{ExecutorError, ExecutorResult};
use scratchy_serving_worker::input_batch::InputBatch;
use scratchy_serving_worker::worker::{SequenceState, Worker};

use crate::rungs::{Rows, Rungs, Shared};

/// The worker of one model on one chip, generic over its rungs: each a `Rung<I: Inference>`
/// the build names. It holds the model once, and a step of the engine's is each scheduled
/// request's rows run on the rungs, one request after another.
pub struct GpuWorker<R: Rungs> {
    on: Shared<R::Weights, R::Kept>,
    rungs: R,
    batch: InputBatch,
    /// The output the engine handed back, which answers the next step.
    spent: ModelRunnerOutput,
    /// The token each request of a step emitted, in the step's order.
    emitted: Vec<Option<u32>>,
}

impl<R: Rungs> GpuWorker<R> {
    /// The worker of a model held on a device, serving blocks of `block` rows.
    pub fn new(
        on: Shared<R::Weights, R::Kept>,
        rungs: R,
        block: scratchy_core_common::KvBlockTokens,
    ) -> Self {
        Self {
            on,
            rungs,
            batch: InputBatch::new(block),
            spent: ModelRunnerOutput::empty(),
            emitted: Vec::new(),
        }
    }
}

impl<R> Worker for GpuWorker<R>
where
    R: Rungs + Send,
    Shared<R::Weights, R::Kept>: Send,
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
        self.batch.update_states(scheduled);
        (self.batch.open_step(scheduled))
            .map_err(|failed| ExecutorError::WorkerExecution(failed.to_string()))?;
        let mut output = std::mem::replace(&mut self.spent, ModelRunnerOutput::empty());
        self.emitted.clear();
        if scheduled.total_num_scheduled_tokens == 0 {
            output.refill_ordered([], []);
            return Ok(output);
        }
        let prepared = self.batch.prepare_inputs(scheduled);
        let requests = (prepared.req_inputs.iter()).zip(&prepared.attn_meta.block_ids);
        for (request, pages) in requests {
            let rows = Rows {
                tokens: &prepared.flat_token_ids[request.token_start..][..request.token_count],
                position: prepared.flat_positions[request.token_start],
                pages,
            };
            let sampled = (self.rungs.run(&mut self.on, rows))
                .map_err(|failure| ExecutorError::WorkerExecution(failure.to_string()))?;
            // A chunk short of the request's history samples a row nothing reads.
            let emitted = (sampled.filter(|_| request.emits_token)).map(|token| token.id());
            (self.batch).commit_step(
                request.req_id,
                emitted.as_slice(),
                request.token_count,
                false,
            );
            self.emitted.push(emitted);
        }
        output.refill_ordered(
            prepared.req_inputs.iter().map(|request| request.req_id),
            self.emitted.iter().copied(),
        );
        self.batch.reclaim_buffers(prepared);
        Ok(output)
    }

    fn recycle_output(&mut self, spent: ModelRunnerOutput) {
        self.spent = spent;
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

    /// What is held is released as the worker drops.
    fn shutdown(&mut self) {}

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
