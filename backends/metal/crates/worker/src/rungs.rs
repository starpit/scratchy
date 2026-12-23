// SPDX-License-Identifier: Apache-2.0
//! The rungs of one model on one chip.
//!
//! A build names an instantiation at each rung of the rows a step runs. They are one
//! checkpoint's, so they read one buffer of weights, and what they keep from step to step is
//! one type (`Workload::Kept`), so they step one pool. [`Rungs`] is the list of them, widest
//! first: [`Over`] is a rung over the narrower ones, and the narrowest, a step of one row, is
//! a [`Rung`] alone. A count of rows up to the widest rung is one step, of the narrowest rung
//! that holds it, as Metal's workload covers it. A rung's point also says which of main's
//! rungs of a step's tokens it lies in (`TOKENS`), and its kernels are that one's: the
//! kernels main runs a step of as many rows on, over a grid cut to the rows it runs.
//! A step of more rows than the rows left runs rows beside them too, each written nowhere:
//! the rows before them, as many as the sequence holds, and past them rows that are no
//! sequence's. A row's logits are then main's, bit for bit.
//!
//! What a request asks of the row a step samples selects the rungs its rows run on: those
//! whose sampled row takes its largest logit, or those that draw it ([`Draw`]). A rung's point
//! says how many rows it draws and how much history their penalties read, so each writes
//! what its own kernels read of the request and nothing else.
//!
//! The narrowest rung may be a [`Chain`]: a step of one row whose token is the one the step
//! before it samples reads it on the device, where that step's kernels write it, so it is
//! handed to the device while that one still runs ([`Chained`]).

use anyhow::Context as _;
use scratchy_core_common::{LogprobsOutput, SamplingParams, TokenLogprob};
use scratchy_target_metal_kernels::launch::{
    Buffer, Bytes, Committed, Failure, Gpu, Pipeline, Reach, Regions, Widest,
};
use scratchy_target_metal_kernels::logprobs::TOP;
use scratchy_target_metal_kernels::sampling::{
    CANDIDATES, RECORD, RECORD_KEPT, RECORD_MIN_P, RECORD_TEMPERATURE, RECORD_TOP_K, RECORD_TOP_P,
    RECORD_UNIFORM,
};
use scratchy_target_metal_kernels::state::{
    Blocks, BlocksFacts, BlocksHeld, KvFacts, PositionsFacts, PositionsHeld, Sampling,
    SamplingFacts, SamplingHeld, SlotsFacts, SlotsHeld, TokensFacts, TokensHeld,
};
use scratchy_target_metal_kernels::{
    Device, Holds, Inference, Key, LIVE_COVER, Placed, Stored, Value, Workload, reached_cover,
};
use scratchy_target_metal_models::{Kernels, generate, scored};

/// What every rung of a model steps on: the device, the weights and what is kept from step to
/// step.
pub struct Shared<Weights, Kept, M> {
    pub gpu: Gpu,
    pub weights: Buffer<Weights>,
    pub kept: Kept,
    /// The one buffer every rung's region lies in.
    pub regions: Regions<M>,
}

/// The rungs that step one pool, one after another: their regions share one buffer, as
/// large as the largest region among them.
pub struct Sharing<First, Rest = ()>(std::marker::PhantomData<(First, Rest)>);

impl<First: Rungs> Widest for Sharing<First> {
    const REGION: Bytes = First::REGION;
}

impl<First: Rungs, Next, Rest> Widest for Sharing<First, Sharing<Next, Rest>>
where
    Sharing<Next, Rest>: Widest,
{
    const REGION: Bytes = First::REGION.or_more(<Sharing<Next, Rest> as Widest>::REGION);
}

/// What a request asks of a row drawn from its distribution, as the sampler's kernels read
/// each: its temperature, the cuts of its distribution, its penalties, and the uniform of
/// the step.
#[derive(Clone, Copy)]
pub struct Draw {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    repetition: f32,
    frequency: f32,
    presence: f32,
    uniform: f32,
}

impl Draw {
    /// What `params` asks, as main's host hands it to the sampler: a temperature of no less
    /// than 1e-7, and no top-k where it states none.
    pub(crate) fn of(params: &SamplingParams) -> Self {
        Self {
            temperature: params.temperature.max(1e-7) as f32,
            top_k: params.top_k.max(0) as u32,
            top_p: params.top_p as f32,
            min_p: params.min_p as f32,
            repetition: params.repetition_penalty as f32,
            frequency: params.frequency_penalty as f32,
            presence: params.presence_penalty as f32,
            uniform: 0.0,
        }
    }

    /// The same, drawn by `uniform`.
    pub(crate) fn by(self, uniform: f32) -> Self {
        Self { uniform, ..self }
    }

    /// Write a drawn row's record where the sampler reads it (`shaders/sampling.metal`'s
    /// `row_state`): the words that are the host's, of a vocabulary of `vocabulary` tokens.
    /// The most tokens the row's top-k keeps is the request's, or the most candidates the
    /// sampler draws among, and no more than there are.
    fn record(self, record: &mut [u32; RECORD as usize], vocabulary: u64) {
        let most = match self.top_k {
            0 => CANDIDATES,
            top_k => u64::from(top_k),
        };
        record[RECORD_TEMPERATURE] = self.temperature.to_bits();
        record[RECORD_TOP_K] = self.top_k;
        record[RECORD_TOP_P] = self.top_p.to_bits();
        record[RECORD_MIN_P] = self.min_p.to_bits();
        record[RECORD_UNIFORM] = self.uniform.to_bits();
        record[RECORD_KEPT] = most.min(vocabulary) as u32;
    }
}

/// A rung, as the rows of its step and the rows of its sequence the step reaches: the one a
/// count of rows is first run on.
#[derive(Clone, Copy)]
pub struct Width(usize, usize);

/// The slot of a row a step runs and writes nowhere: the kernels' write-skip, a row whose key
/// is the one the sequence's store holds (`shaders/rope.metal`, `shaders/attention.metal`).
const WRITE_SKIP: u32 = u32::MAX;

/// Rows of one sequence, for a step or several to run: their tokens, the first one's position
/// in the sequence, and the pool's pages the sequence holds, in its order. Beside them, what
/// a step that draws its sampled row reads of the request: what it asks, and the tokens its
/// penalties count, the prompt's and those generated.
#[derive(Clone, Copy)]
pub struct Rows<'s> {
    pub(crate) tokens: &'s [u32],
    pub(crate) position: u32,
    pub(crate) pages: &'s [usize],
    pub(crate) draw: Draw,
    pub(crate) prompt: &'s [u32],
    pub(crate) generated: &'s [u32],
}

impl<'s> Rows<'s> {
    /// All of them but the last, and the last.
    pub(crate) fn last(self) -> (Self, Self) {
        self.split_at(self.tokens.len().saturating_sub(1))
    }

    /// The rung of the first step that runs them, as Metal's workload covers their count
    /// (`LIVE_COVER`) and the rows of their sequence that step reaches, through its last
    /// (`reached_cover`), of the `every` a sequence may hold. A rung wider than them runs
    /// rows beside them too.
    fn first(&self, every: usize) -> Width {
        let count = self.tokens.len().min(LIVE_COVER.len() - 1);
        let step = LIVE_COVER[count] as usize;
        // Of the rows the step runs beside these, those before them are the sequence's.
        let before = (step - count.min(step)).min(self.position as usize);
        let reached = self.position as usize - before + step;
        let reached = reached_cover(step as u64, reached as u64, every as u64);
        Width(step, reached as usize)
    }

    /// Of the rows a step of `step` rows runs beside these, how many are the sequence's
    /// rows before them: as many as it holds. The rest are rows past these.
    fn held(&self, step: usize) -> usize {
        (step - self.tokens.len()).min(self.position as usize)
    }

    /// The tokens of the `rows` rows of the sequence before these, which it holds: the
    /// request's own, its prompt's and then those it generated.
    fn before(&self, rows: usize) -> impl Iterator<Item = u32> + '_ {
        let from = self.position as usize - rows;
        let all = self.prompt.iter().chain(self.generated);
        all.skip(from).take(rows).copied()
    }

    /// The first `rows` of them, and the rest.
    fn split_at(self, rows: usize) -> (Self, Self) {
        let (first, rest) = self.tokens.split_at(rows);
        let rest = Self {
            tokens: rest,
            position: self.position + rows as u32,
            ..self
        };
        (
            Self {
                tokens: first,
                ..self
            },
            rest,
        )
    }
}

/// The token a step sampled.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Sampled(u32);

impl Sampled {
    /// The token's id in the model's vocabulary.
    pub(crate) fn id(self) -> u32 {
        self.0
    }
}

/// A text inference over one paged sequence a step, which samples its last row: what a worker
/// steps. It is every `Inference` that takes a step's tokens, positions, slots, pages and
/// sampled rows as those kinds, keeps a paged KV, and returns tokens.
pub trait Paged: Inference {
    /// The rows a step runs: the first so many of those its point holds.
    const ROWS: usize;
    /// The rows of its sequence a step reaches: through the last it runs.
    const REACHED: usize;
    /// The size of an element of its activations.
    const ELEM: usize;

    /// Write a step's tokens where its kernels read them: `rows`' own. A step is exactly its
    /// point: where `rows` are fewer, it runs rows beside them too. Those are the rows of the
    /// sequence before them, as many as it holds, whose tokens are the request's own; and
    /// past `rows`, rows that are no sequence's, their tokens those of `rows` over again.
    fn tokens(held: &mut Self::Held, rows: Rows<'_>);

    /// Write what the host states of a step beside its tokens where its kernels read it:
    /// `rows`, and the last of them the row sampled. Every row the step runs beside them is
    /// written nowhere, its slot the kernels' write-skip (`shaders/rope.metal`,
    /// `shaders/attention.metal`): a row before them is run again, its key the stored one,
    /// and a row past them reads keys of a page the sequence does not hold, where its own
    /// pages end (`kv_stage` stages a row written nowhere from the store, into the staged
    /// keys of the page its table names: a page of the sequence's own would lose the keys
    /// the step just wrote there).
    ///
    /// It returns how far the step reaches into what is kept: through the last page it
    /// names. Those rows are placed before the step is handed to the device
    /// (`Inference::reach`).
    fn write(held: &mut Self::Held, rows: Rows<'_>) -> Reach;

    /// Hold a step's tokens where `From`'s kernels write the tokens it returns, in `from`:
    /// what a step of `From` samples, the next step of this reads where it was written. It
    /// builds only where what `From` returns is a step's tokens of this: a row each.
    fn feed<From: Fed>(held: &mut Self::Held, from: &Buffer<From::Answer>);

    /// The token the step sampled, as the inference returns it.
    fn sampled(answer: &Buffer<Self::Answer>) -> Sampled;
}

impl<I> Paged for I
where
    I: Inference,
    I::Woven: KvFacts + TokensFacts + PositionsFacts + SlotsFacts + BlocksFacts + SamplingFacts,
    I::Held: AsMut<TokensHeld<I::Woven>>
        + AsMut<PositionsHeld<I::Woven>>
        + AsMut<SlotsHeld<I::Woven>>
        + AsMut<BlocksHeld<I::Woven>>
        + AsMut<SamplingHeld<I::Woven>>,
    for<'r> I::Returned<'r>: Answered,
{
    const ROWS: usize = <I::Point as Workload>::LIVE as usize;
    const REACHED: usize = <I::Point as Workload>::REACHED as usize;
    const ELEM: usize = size_of::<<I::Woven as KvFacts>::Act>();

    /// A step's tokens reach the device from the host copied, 4 bytes a row: but for a step
    /// of a chain after its first, whose token is the device's already.
    fn tokens(held: &mut Self::Held, rows: Rows<'_>) {
        // The rows past those the step runs are read by no kernel it launches.
        let ids = &mut AsMut::<TokensHeld<I::Woven>>::as_mut(held).write_ids_ids()[..Self::ROWS];
        let already = rows.held(Self::ROWS);
        let (before, rest) = ids.split_at_mut(already);
        let (own, past) = rest.split_at_mut(rows.tokens.len());
        for (id, token) in before.iter_mut().zip(rows.before(already)) {
            *id = token;
        }
        own.copy_from_slice(rows.tokens);
        for (id, token) in past.iter_mut().zip(rows.tokens.iter().cycle()) {
            *id = *token;
        }
    }

    /// What else reaches the device from the host each step, copied: a position and a slot
    /// for each row (8 bytes a row), the pages of the step's rows (4 bytes a page), the
    /// rows used (4 bytes), and the sampled row and the count of them (8 bytes). At a point
    /// that draws its sampled row, also which row that is, its record and its penalties (80
    /// bytes), and at one whose penalties read a history, the prompt's ids and those
    /// generated (8 bytes a token of history the point holds).
    fn write(held: &mut Self::Held, rows: Rows<'_>) -> Reach {
        const {
            assert!(
                <I::Point as Workload>::SEQUENCES == 1,
                "the worker steps one sequence a step"
            );
            assert!(
                <I::Point as Workload>::DRAWN <= 1,
                "a step draws no row but the one it samples"
            );
            assert!(
                <I::Point as Workload>::TOKENS
                    <= <I::Point as Workload>::SEQUENCE_PAGES * <I::Point as Workload>::PAGE_ROWS,
                "a step's rows are no more than a sequence holds"
            );
        };
        let page_rows = <I::Point as Workload>::PAGE_ROWS as u32;
        let step = Self::ROWS as u32;
        let (already, own) = (rows.held(Self::ROWS), rows.tokens.len());
        let first = rows.position - already as u32;
        let at = (first..).take(Self::ROWS);
        let positions = AsMut::<PositionsHeld<I::Woven>>::as_mut(held).write_at_rows();
        for (row, at) in positions.iter_mut().zip(at.clone()) {
            *row = at;
        }
        let slots = AsMut::<SlotsHeld<I::Woven>>::as_mut(held).write_rows_mapping();
        slots.fill(WRITE_SKIP);
        for (slot, at) in slots[already..][..own].iter_mut().zip(at.skip(already)) {
            *slot = rows.pages[(at / page_rows) as usize] as u32 * page_rows + at % page_rows;
        }
        let blocks = AsMut::<BlocksHeld<I::Woven>>::as_mut(held);
        // The pages the step's launches cover are those its point reaches: a step that
        // names a page past them is at no rung of its own.
        let reached = &mut blocks.write_pages_table()[..<Blocks<I::Woven>>::LIVE as usize];
        let table = &mut reached[..(first + step).div_ceil(page_rows) as usize];
        let mut last = 0;
        for (entry, page) in table.iter_mut().zip(rows.pages) {
            *entry = *page as u32;
            last = last.max(*entry);
        }
        // Rows past the sequence's last page lie in a page it does not hold: the first of
        // the pool's it has none of, which is one of the pool's while its own are fewer
        // than a step's.
        let (_, past) = table.split_at_mut(rows.pages.len().min(table.len()));
        if !past.is_empty() {
            let mut apart = 0;
            while rows.pages.contains(&apart) {
                apart += 1;
            }
            past.fill(apart as u32);
            last = last.max(apart as u32);
        }
        blocks.write_used_rows()[0] = first + step;
        let sampling = AsMut::<SamplingHeld<I::Woven>>::as_mut(held);
        sampling.write_rows_indices()[0] = (already + own) as u32 - 1;
        sampling.write_count_rows()[0] = 1;
        // What the drawn row's kernels read of the request: the row is the one sampled, the
        // first. A point that draws none holds no entry of these, so nothing is written.
        let vocabulary = <Sampling<I::Woven>>::VOCABULARY;
        sampling.write_which_indices().fill(0);
        let (records, _) = sampling.write_row_state().as_chunks_mut();
        for record in records {
            rows.draw.record(record, vocabulary);
        }
        sampling.write_repetition_rows().fill(rows.draw.repetition);
        sampling.write_frequency_rows().fill(rows.draw.frequency);
        sampling.write_presence_rows().fill(rows.draw.presence);
        // A history ends in ids one past the vocabulary's last, which count for no token.
        let pad = std::iter::repeat(vocabulary as i32);
        let prompt = rows.prompt.iter().map(|id| *id as i32).chain(pad.clone());
        for (held, id) in sampling.write_prompt_ids().iter_mut().zip(prompt) {
            *held = id;
        }
        let generated = rows.generated.iter().map(|id| *id as i32).chain(pad);
        for (held, id) in sampling.write_generated_ids().iter_mut().zip(generated) {
            *held = id;
        }
        Reach::new((u64::from(last) + 1) * u64::from(page_rows))
    }

    fn feed<From: Fed>(held: &mut Self::Held, from: &Buffer<From::Answer>) {
        *AsMut::<TokensHeld<I::Woven>>::as_mut(held) = TokensHeld::fed::<From::Returns>(from);
    }

    fn sampled(answer: &Buffer<Self::Answer>) -> Sampled {
        I::returned(answer).sampled()
    }
}

/// A text inference whose step returns its tokens alone, the one value of what it returns:
/// what the next step's tokens are held at, so that one reads them where this one's kernels
/// wrote them.
pub trait Fed: Paged<Returns: Placed<In = <Self as Inference>::Answer, Elem = u32>> {}

impl<I> Fed for I where I: Paged<Returns: Placed<In = <I as Inference>::Answer, Elem = u32>> {}

/// What the engine is answered of a step, from what the step returned: the token its sampled
/// row emitted. Each output a text inference ends in answers it from the value it returns
/// under that name.
pub trait Answered {
    fn sampled(&self) -> Sampled;
}

impl<Logits, S, D> Answered for generate::Returned<'_, Logits, S, D>
where
    Logits: Placed,
    S: SamplingFacts,
    D: Device,
    generate::Tokens<Logits, S, D>: Value<Elem = u32>,
{
    fn sampled(&self) -> Sampled {
        Sampled(self.tokens[0])
    }
}

impl<Logits, S, D> Answered for scored::Returned<'_, Logits, S, D>
where
    Logits: Placed,
    S: SamplingFacts,
    D: Device,
    scored::Tokens<Logits, S, D>: Value<Elem = u32>,
{
    fn sampled(&self) -> Sampled {
        Sampled(self.tokens[0])
    }
}

/// How many of a row's most likely tokens a request asks scored beside the one the row emits:
/// the request's `logprobs`, and no more than the kernels score (`logprobs::TOP`, which a
/// request that asks more is answered, as main answers it).
#[derive(Clone, Copy)]
pub struct Top(usize);

impl Top {
    /// What `params` asks, where it asks for logprobs.
    pub(crate) fn of(params: &SamplingParams) -> Option<Self> {
        let asked = usize::try_from(params.logprobs?).unwrap_or(0);
        Some(Self(asked.min(TOP as usize)))
    }
}

/// What a request that asks for logprobs is answered of a step, from what the step returned:
/// the score of the token its sampled row emitted, and those of the row's `top` most likely
/// tokens, the likeliest first. An output answers it that returns, for each slot of the row
/// (the emitted token's, then its most likely tokens'), the log-probability, the token and
/// its rank.
pub trait Scores {
    fn scores(&self, top: Top) -> LogprobsOutput;
}

impl<Logits, S, D> Scores for scored::Returned<'_, Logits, S, D>
where
    Logits: Placed,
    S: SamplingFacts,
    D: Device,
    scored::TopLogprobs<Logits, S, D>: Value<Elem = f32>,
    scored::TopTokens<Logits, S, D>: Value<Elem = u32>,
    scored::TopRanks<Logits, S, D>: Value<Elem = u32>,
{
    fn scores(&self, top: Top) -> LogprobsOutput {
        let slot = |at: usize| TokenLogprob {
            token_id: self.top_tokens[at],
            logprob: self.top_logprobs[at],
            rank: self.top_ranks[at],
        };
        LogprobsOutput {
            sampled: slot(0),
            top_logprobs: (1..=top.0).map(slot).collect(),
        }
    }
}

/// One rung: an inference at its point, held. What a step of it returns, the buffers of a
/// step's values, and the pipeline of each launch of a step that runs, in order. Its region
/// is the model's one ([`Shared`]).
pub struct Rung<I: Inference> {
    answer: Buffer<I::Answer>,
    held: I::Held,
    pipelines: Vec<Pipeline>,
}

/// The pipeline of each launch of a step of `I` that runs, in order. Each kernel's is built
/// once, from what the build baked for it: `built` is those built so far, which the rungs of
/// a model share.
fn pipelines<I: Paged>(
    gpu: &Gpu,
    built: &mut Vec<(Key, Pipeline)>,
) -> Result<Vec<Pipeline>, Failure> {
    let mut pipelines = Vec::new();
    for (body, libraries) in I::LAUNCHES.iter().zip(I::built::<Kernels>()) {
        for ((runs, key), library) in body.iter().zip(libraries) {
            if !runs {
                continue;
            }
            let pipeline = match built.iter().find(|(seen, _)| seen == key) {
                Some((_, pipeline)) => pipeline.clone(),
                None => {
                    let pipeline = gpu.built(*library, key)?;
                    built.push((*key, pipeline.clone()));
                    pipeline
                }
            };
            pipelines.push(pipeline);
        }
    }
    Ok(pipelines)
}

impl<I: Paged> Rung<I> {
    /// Hold the rung on `gpu`, its pipelines among those `built` so far.
    fn hold_on(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure> {
        Ok(Self {
            answer: Buffer::<I::Answer>::hold::<I>(gpu)?,
            held: I::hold(gpu)?,
            pipelines: pipelines::<I>(gpu, built)?,
        })
    }

    /// One step of exactly the rung's rows, the last of which are `rows`, and the token it
    /// sampled at the last of them.
    fn step<M: Widest>(
        &mut self,
        on: &mut Shared<I::Weights, I::Kept, M>,
        rows: Rows<'_>,
    ) -> Result<Sampled, Failure> {
        I::tokens(&mut self.held, rows);
        let through = I::write(&mut self.held, rows);
        let Shared {
            gpu,
            weights,
            kept,
            regions,
        } = on;
        I::reach(gpu, kept, through)?;
        let mut region = regions.of::<I>(gpu)?;
        let (pipelines, answer, held) = (&self.pipelines, &mut self.answer, &self.held);
        gpu.step(|launcher| {
            I::step(
                launcher,
                pipelines,
                &mut region,
                answer,
                weights,
                kept,
                held,
            )
        })?;
        Ok(I::sampled(&self.answer))
    }
}

/// One of a chain's two sets: what a step returns, the buffers of a step's values, and the
/// step last handed to the device on them.
struct Set<I: Inference> {
    answer: Buffer<I::Answer>,
    held: I::Held,
    last: Committed,
}

/// The narrowest rung, held twice: a step of one row on one set reads its token where a step
/// on the other writes the one it samples. So the step after one still running is handed to
/// the device without the host reading that one's token, and the device runs one after the
/// other with nothing between them.
///
/// It is held only at a point whose step is one row of one sequence: what a step returns is
/// then exactly the next one's tokens, and at any other point this does not build
/// (`TokensHeld::fed`).
pub struct Chain<I: Inference> {
    sets: [Set<I>; 2],
    pipelines: Vec<Pipeline>,
}

/// A step of a chain handed to the device: the set it runs on, and the step. Landing it
/// ([`Chained::land`]) is the one way to its token, and spends it.
pub struct Flight<I> {
    step: Committed,
    set: usize,
    of: std::marker::PhantomData<fn() -> I>,
}

impl<I: Fed> Chain<I> {
    /// Hold the chain on `gpu`, its pipelines among those `built` so far: two sets, each
    /// one's tokens held where the other's kernels write the token they sample.
    fn hold_on(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure> {
        let set = || -> Result<Set<I>, Failure> {
            Ok(Set {
                answer: Buffer::<I::Answer>::hold::<I>(gpu)?,
                held: I::hold(gpu)?,
                last: Committed::NONE,
            })
        };
        let [mut first, mut second] = [set()?, set()?];
        I::feed::<I>(&mut first.held, &second.answer);
        I::feed::<I>(&mut second.held, &first.answer);
        Ok(Self {
            sets: [first, second],
            pipelines: pipelines::<I>(gpu, built)?,
        })
    }

    /// Hand the device a step on the set `at`, whose values are written. The device runs the
    /// steps it is handed one after another, so the two sets' steps share the one region:
    /// what a step leaves the next to read is what it returns, which is the set's own.
    fn commit<M: Widest>(
        &mut self,
        on: &mut Shared<I::Weights, I::Kept, M>,
        at: usize,
    ) -> Result<Flight<I>, Failure> {
        let Shared {
            gpu,
            weights,
            kept,
            regions,
        } = on;
        let mut region = regions.of::<I>(gpu)?;
        let set = &mut self.sets[at];
        let (pipelines, answer, held) = (&self.pipelines, &mut set.answer, &set.held);
        set.last = gpu.commit(|launcher| {
            I::step(
                launcher,
                pipelines,
                &mut region,
                answer,
                weights,
                kept,
                held,
            )
        })?;
        Ok(Flight {
            step: set.last,
            set: at,
            of: std::marker::PhantomData,
        })
    }
}

/// Rungs whose narrowest is a [`Chain`]: a step of one row is handed to the device and not
/// waited for, and the step after it reads its token on the device.
pub trait Chained: Rungs {
    /// A step of one row the device was handed.
    type Flight;

    /// Hand the device a step of `rows`, exactly one, whose token is the host's. The token
    /// is written where the chain's other set writes the ones it samples, so the device has
    /// finished every step of the chain before it is.
    fn start<M: Widest>(
        &mut self,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        rows: Rows<'_>,
    ) -> Result<Self::Flight, Failure>;

    /// Hand the device the step after `after`, of `rows`, exactly one: its token is the one
    /// `after` samples, read where `after` writes it, and `rows`' own is not read.
    fn follow<M: Widest>(
        &mut self,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        after: &Self::Flight,
        rows: Rows<'_>,
    ) -> Result<Self::Flight, Failure>;

    /// Whether the device has finished the step, without waiting for it.
    fn landed<M: Widest>(on: &Shared<Self::Weights, Self::Kept, M>, flight: &Self::Flight) -> bool;

    /// Whether the device has finished the step, waiting for it no longer than the shortest
    /// wait the device has.
    fn awaited<M: Widest>(on: &Shared<Self::Weights, Self::Kept, M>, flight: &Self::Flight)
    -> bool;

    /// The token the step sampled, once the device has finished it.
    fn land<M: Widest>(
        &mut self,
        on: &Shared<Self::Weights, Self::Kept, M>,
        flight: Self::Flight,
    ) -> Result<Sampled, Failure>;
}

impl<I: Fed> Chained for Chain<I> {
    type Flight = Flight<I>;

    fn start<M: Widest>(
        &mut self,
        on: &mut Shared<I::Weights, I::Kept, M>,
        rows: Rows<'_>,
    ) -> Result<Flight<I>, Failure> {
        for set in &self.sets {
            on.gpu.finish(set.last)?;
        }
        let [first, _] = &mut self.sets;
        I::tokens(&mut first.held, rows);
        let through = I::write(&mut first.held, rows);
        I::reach(&mut on.gpu, &mut on.kept, through)?;
        self.commit(on, 0)
    }

    fn follow<M: Widest>(
        &mut self,
        on: &mut Shared<I::Weights, I::Kept, M>,
        after: &Flight<I>,
        rows: Rows<'_>,
    ) -> Result<Flight<I>, Failure> {
        // The set `after` does not run on: its tokens are where `after` writes its own.
        let at = 1 - after.set;
        on.gpu.finish(self.sets[at].last)?;
        let through = I::write(&mut self.sets[at].held, rows);
        I::reach(&mut on.gpu, &mut on.kept, through)?;
        self.commit(on, at)
    }

    fn landed<M: Widest>(on: &Shared<I::Weights, I::Kept, M>, flight: &Flight<I>) -> bool {
        on.gpu.finished(flight.step)
    }

    fn awaited<M: Widest>(on: &Shared<I::Weights, I::Kept, M>, flight: &Flight<I>) -> bool {
        on.gpu.awaited(flight.step)
    }

    fn land<M: Widest>(
        &mut self,
        on: &Shared<I::Weights, I::Kept, M>,
        flight: Flight<I>,
    ) -> Result<Sampled, Failure> {
        on.gpu.finish(flight.step)?;
        Ok(I::sampled(&self.sets[flight.set].answer))
    }
}

/// The rungs of one model on one chip, widest first.
pub trait Rungs: Sized {
    /// The weights every rung reads.
    type Weights;
    /// What every rung keeps from step to step.
    type Kept;

    /// The rows of the widest rung's step, and the rows of its sequence that step reaches.
    const WIDEST: usize;
    const REACHES: usize;
    /// The size of the largest region among the rungs'.
    const REGION: Bytes;
    /// The size of what is kept: the pool's.
    const KEPT: Bytes;
    /// The sequences the pool holds, its pages, the rows of a page, and the rows a sequence
    /// may hold.
    const SEQUENCES: usize;
    const PAGES: usize;
    const PAGE_ROWS: usize;
    const SEQUENCE_ROWS: usize;
    /// The size of an element of the activations.
    const ELEM: usize;

    /// Whether a `config.json` read at run time is this model's.
    fn is(config: &serde_json::Value) -> bool;

    /// Hold the weights on `gpu` and load the checkpoint's files into them.
    fn load<Files: Stored>(gpu: &Gpu, files: &[Files]) -> anyhow::Result<Buffer<Self::Weights>>;

    /// Hold what is kept from step to step on `gpu`, the rows held before any step placed.
    fn keep(gpu: &mut Gpu) -> Result<Self::Kept, Failure>;

    /// Hold every rung on `gpu`.
    fn hold(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure>;

    /// One step of the rung `width`, whose last rows are `rows`, and the token it sampled at
    /// the last of them.
    fn step_of<M: Widest>(
        &mut self,
        width: Width,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        rows: Rows<'_>,
    ) -> Result<Sampled, Failure>;

    /// Run `rows` as steps, each of a rung's rows, as Metal's workload covers their count:
    /// one step of the narrowest rung that holds them, after a step of the widest for each
    /// of its rows they are past it. The token the last step sampled, at the last of
    /// `rows`: none where `rows` is none.
    fn run<M: Widest>(
        &mut self,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        mut rows: Rows<'_>,
    ) -> Result<Option<Sampled>, Failure> {
        let mut sampled = None;
        while !rows.tokens.is_empty() {
            let width = rows.first(Self::SEQUENCE_ROWS);
            let (step, rest) = rows.split_at(width.0.min(rows.tokens.len()));
            sampled = Some(self.step_of(width, on, step)?);
            rows = rest;
        }
        Ok(sampled)
    }
}

/// The narrowest rung: a step of one row.
impl<I: Paged> Rungs for Rung<I> {
    type Weights = I::Weights;
    type Kept = I::Kept;

    const WIDEST: usize = I::ROWS;
    const REACHES: usize = I::REACHED;
    const REGION: Bytes = <I as Holds<I::Region>>::BYTES;
    const KEPT: Bytes = I::KEPT;
    const SEQUENCES: usize = <I::Point as Workload>::SEQUENCES as usize;
    const PAGES: usize =
        (<I::Point as Workload>::SEQUENCES * <I::Point as Workload>::SEQUENCE_PAGES) as usize;
    const PAGE_ROWS: usize = <I::Point as Workload>::PAGE_ROWS as usize;
    const SEQUENCE_ROWS: usize =
        (<I::Point as Workload>::SEQUENCE_PAGES * <I::Point as Workload>::PAGE_ROWS) as usize;
    const ELEM: usize = I::ELEM;

    fn is(config: &serde_json::Value) -> bool {
        I::is(config)
    }

    fn load<Files: Stored>(gpu: &Gpu, files: &[Files]) -> anyhow::Result<Buffer<Self::Weights>> {
        let mut weights = Buffer::<I::Weights>::stored::<I>(gpu).context("holding the weights")?;
        I::load(files, &mut weights).context("the checkpoint is not the model's")?;
        Ok(weights)
    }

    fn keep(gpu: &mut Gpu) -> Result<Self::Kept, Failure> {
        I::keep(gpu)
    }

    fn hold(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure> {
        Self::hold_on(gpu, built)
    }

    fn step_of<M: Widest>(
        &mut self,
        _: Width,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        rows: Rows<'_>,
    ) -> Result<Sampled, Failure> {
        const { assert!(I::ROWS == 1, "the narrowest rung is a step of one row") };
        self.step(on, rows)
    }
}

/// Rungs whose step scores the row it samples: what the row a request emits runs on where
/// the request asks for logprobs.
///
/// ```
/// use scratchy_target_metal_models::chat_scored::ChatScored;
/// use scratchy_target_metal_models::scratchy_models::llama::Smollm2_135m;
/// use scratchy_target_metal_models::scratchy_quantizations::Dense;
/// use scratchy_target_metal_models::scratchy_target_metal_kernels::{AppleGpu, Step};
/// use scratchy_target_metal_worker::{Rung, Scoring};
///
/// fn scores<R: Scoring>() {}
/// scores::<Rung<ChatScored<Smollm2_135m, Dense, Step<1, 1, 1, 128, 2048, 0, 0>, AppleGpu<17, false>>>>();
/// ```
///
/// A request that asks for scores is not run on an inference whose output returns none:
/// `Chat` ends in `Generate`, which returns its tokens alone.
///
/// ```compile_fail,E0277
/// use scratchy_target_metal_models::chat::Chat;
/// use scratchy_target_metal_models::scratchy_models::llama::Smollm2_135m;
/// use scratchy_target_metal_models::scratchy_quantizations::Dense;
/// use scratchy_target_metal_models::scratchy_target_metal_kernels::{AppleGpu, Step};
/// use scratchy_target_metal_worker::{Rung, Scoring};
///
/// fn scores<R: Scoring>() {}
/// scores::<Rung<Chat<Smollm2_135m, Dense, Step<1, 1, 1, 128, 2048, 0, 0>, AppleGpu<17, false>>>>();
/// ```
pub trait Scoring: Rungs {
    /// What a request that asks for `top` logprobs is answered of the last step.
    fn scores(&self, top: Top) -> LogprobsOutput;
}

impl<I: Paged> Scoring for Rung<I>
where
    for<'r> I::Returned<'r>: Scores,
{
    fn scores(&self, top: Top) -> LogprobsOutput {
        I::returned(&self.answer).scores(top)
    }
}

/// A chain is the narrowest rung: a step of one row.
impl<I: Fed> Rungs for Chain<I> {
    type Weights = I::Weights;
    type Kept = I::Kept;

    const WIDEST: usize = I::ROWS;
    const REACHES: usize = <Rung<I> as Rungs>::REACHES;
    const REGION: Bytes = <Rung<I> as Rungs>::REGION;
    const KEPT: Bytes = I::KEPT;
    const SEQUENCES: usize = <Rung<I> as Rungs>::SEQUENCES;
    const PAGES: usize = <Rung<I> as Rungs>::PAGES;
    const PAGE_ROWS: usize = <Rung<I> as Rungs>::PAGE_ROWS;
    const SEQUENCE_ROWS: usize = <Rung<I> as Rungs>::SEQUENCE_ROWS;
    const ELEM: usize = I::ELEM;

    fn is(config: &serde_json::Value) -> bool {
        I::is(config)
    }

    fn load<Files: Stored>(gpu: &Gpu, files: &[Files]) -> anyhow::Result<Buffer<Self::Weights>> {
        <Rung<I> as Rungs>::load(gpu, files)
    }

    fn keep(gpu: &mut Gpu) -> Result<Self::Kept, Failure> {
        I::keep(gpu)
    }

    fn hold(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure> {
        Self::hold_on(gpu, built)
    }

    /// The step is handed to the device and waited for.
    fn step_of<M: Widest>(
        &mut self,
        _: Width,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        rows: Rows<'_>,
    ) -> Result<Sampled, Failure> {
        const { assert!(I::ROWS == 1, "the narrowest rung is a step of one row") };
        let flight = self.start(on, rows)?;
        self.land(on, flight)
    }
}

/// The rungs of a model with the rung at `I` among them, where `OWN` says its point is one
/// of its own, and else those below alone: a rung of the rows a step reaches that is no
/// fewer than a sequence may hold is the rung at those.
pub type Among<const OWN: bool, I, Below> = <Own<OWN> as Either<I, Below>>::Is;

/// Whether a point is one of its own.
pub struct Own<const OWN: bool>;

/// The rungs with the rung at `I` over `Below`, or `Below` alone.
pub trait Either<I, Below> {
    type Is;
}

impl<I: Inference, Below> Either<I, Below> for Own<true> {
    type Is = Over<I, Below>;
}

impl<I, Below> Either<I, Below> for Own<false> {
    type Is = Below;
}

/// A rung over the narrower ones of the same model: it runs the steps of its own rows and
/// reach, and they run the others.
pub struct Over<I: Inference, Below> {
    rung: Rung<I>,
    below: Below,
}

impl<I, Below> Rungs for Over<I, Below>
where
    I: Paged,
    Below: Rungs<Weights = I::Weights, Kept = I::Kept>,
{
    type Weights = I::Weights;
    type Kept = I::Kept;

    const WIDEST: usize = I::ROWS;
    const REACHES: usize = I::REACHED;
    const REGION: Bytes = <Rung<I> as Rungs>::REGION.or_more(Below::REGION);
    const KEPT: Bytes = Below::KEPT;
    const SEQUENCES: usize = Below::SEQUENCES;
    const PAGES: usize = Below::PAGES;
    const PAGE_ROWS: usize = Below::PAGE_ROWS;
    const SEQUENCE_ROWS: usize = Below::SEQUENCE_ROWS;
    const ELEM: usize = Below::ELEM;

    fn is(config: &serde_json::Value) -> bool {
        Below::is(config)
    }

    fn load<Files: Stored>(gpu: &Gpu, files: &[Files]) -> anyhow::Result<Buffer<Self::Weights>> {
        Below::load(gpu, files)
    }

    fn keep(gpu: &mut Gpu) -> Result<Self::Kept, Failure> {
        Below::keep(gpu)
    }

    fn hold(gpu: &Gpu, built: &mut Vec<(Key, Pipeline)>) -> Result<Self, Failure> {
        let below = Below::hold(gpu, built)?;
        let rung = Rung::hold_on(gpu, built)?;
        Ok(Self { rung, below })
    }

    fn step_of<M: Widest>(
        &mut self,
        width: Width,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        rows: Rows<'_>,
    ) -> Result<Sampled, Failure> {
        const {
            assert!(
                I::ROWS > Below::WIDEST
                    || (I::ROWS == Below::WIDEST && I::REACHED > Below::REACHES),
                "a rung is wider than those below it, or as wide and reaches further"
            )
        };
        match (width.0, width.1) == (I::ROWS, I::REACHED) {
            true => self.rung.step(on, rows),
            false => self.below.step_of(width, on, rows),
        }
    }
}

/// A rung over a chain is chained as the chain is: a step of one row is the narrowest's.
impl<I, Below> Chained for Over<I, Below>
where
    I: Paged,
    Below: Chained<Weights = I::Weights, Kept = I::Kept>,
{
    type Flight = Below::Flight;

    fn start<M: Widest>(
        &mut self,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        rows: Rows<'_>,
    ) -> Result<Self::Flight, Failure> {
        self.below.start(on, rows)
    }

    fn follow<M: Widest>(
        &mut self,
        on: &mut Shared<Self::Weights, Self::Kept, M>,
        after: &Self::Flight,
        rows: Rows<'_>,
    ) -> Result<Self::Flight, Failure> {
        self.below.follow(on, after, rows)
    }

    fn landed<M: Widest>(on: &Shared<Self::Weights, Self::Kept, M>, flight: &Self::Flight) -> bool {
        Below::landed(on, flight)
    }

    fn awaited<M: Widest>(
        on: &Shared<Self::Weights, Self::Kept, M>,
        flight: &Self::Flight,
    ) -> bool {
        Below::awaited(on, flight)
    }

    fn land<M: Widest>(
        &mut self,
        on: &Shared<Self::Weights, Self::Kept, M>,
        flight: Self::Flight,
    ) -> Result<Sampled, Failure> {
        self.below.land(on, flight)
    }
}

#[cfg(test)]
mod tests {
    //! A chain's steps on the device, at the scope the build names
    //! (`--features scratchy-models/smollm2-135m`). They need a Metal 4 GPU and the checkpoint
    //! in the local Hub cache (`scr model pull`).

    use scratchy_target_metal_models::chat::Chat;

    use scratchy_target_metal_kernels::LIVE_RUNGS;

    use super::*;
    use crate::counted::allocations;

    const REPO: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";
    /// The token the steps start from, and one no step is handed by the device.
    const FIRST: u32 = 26843;
    const OTHER: u32 = 1;
    const STEPS: u32 = 8;

    /// The checkpoint's directory in the local Hub cache.
    fn cached() -> std::path::PathBuf {
        let root = hf_hub_downloader::cache::default_root();
        let config = hf_hub_downloader::cache::cached_path(&root, REPO, "main", "config.json")
            .unwrap_or_else(|| panic!("{REPO}: not in the local Hub cache (`scr model pull`)"));
        config.parent().expect("a file's directory").to_path_buf()
    }

    /// One row at `position` of a sequence on the pool's first page, sampled by its largest
    /// logit.
    fn row<'s>(token: &'s [u32], position: u32, pages: &'s [usize]) -> Rows<'s> {
        Rows {
            tokens: token,
            position,
            pages,
            draw: Draw::of(&Default::default()),
            prompt: &[],
            generated: &[],
        }
    }

    /// The tokens `STEPS` steps sample from `FIRST`, each waited for: the step at each
    /// position after the first is handed `token(sampled)` of the one before it, and each
    /// one's row is drawn as `draw` asks, where its point draws it.
    fn waited<I: Fed, M: Widest>(
        chain: &mut Chain<I>,
        on: &mut Shared<I::Weights, I::Kept, M>,
        draw: Draw,
        token: impl Fn(u32) -> u32,
    ) -> Vec<u32> {
        let (mut sampled, mut next) = (Vec::new(), FIRST);
        for position in 0..STEPS {
            let handed = [next];
            let rows = Rows {
                draw,
                ..row(&handed, position, &[0])
            };
            let ran = chain.run(on, rows);
            let id = ran.expect("a step").expect("its token").id();
            sampled.push(id);
            next = token(id);
        }
        sampled
    }

    fn a_chain_samples_what_waited_steps_do<I: Fed>(mut gpu: Gpu, files: &[crate::factory::Shard]) {
        let weights = <Chain<I> as Rungs>::load(&gpu, files).expect("the weights");
        let kept = I::keep(&mut gpu).expect("the pool");
        let mut chain = Chain::<I>::hold(&gpu, &mut Vec::new()).expect("the chain");
        let regions = Regions::<Sharing<Chain<I>>>::hold(&gpu).expect("the regions");
        gpu.wire(&weights);
        let mut on = Shared {
            gpu,
            weights,
            kept,
            regions,
        };

        // Each step waited for, its token the one before it sampled, written by the host.
        let asks = Draw::of(&Default::default());
        let each = waited(&mut chain, &mut on, asks, |sampled| sampled);
        // A step handed `OTHER` where its token goes samples otherwise: what a step is
        // handed is what it reads.
        let other = waited(&mut chain, &mut on, asks, |_| OTHER);
        assert_ne!(other[1..], each[1..]);

        // The same steps, each handed to the device while the one before it may still run.
        // Its row states `OTHER`, which it does not read: its token is the one the step
        // before it wrote, where that step wrote it.
        let mut ahead = (chain.start(&mut on, row(&[FIRST], 0, &[0]))).expect("the first step");
        let mut chained = [0; STEPS as usize];
        let (ahead, allocated) = allocations(|| {
            for position in 1..STEPS {
                let next = chain.follow(&mut on, &ahead, row(&[OTHER], position, &[0]));
                chained[position as usize - 1] = chain.land(&on, ahead).expect("its token").id();
                ahead = next.expect("the step after it");
            }
            ahead
        });
        chained[STEPS as usize - 1] = chain.land(&on, ahead).expect("the last token").id();
        assert_eq!(chained[..], each[..]);
        // Handing the device a step and reading the token of the one before it allocate
        // nothing in a build that serves. Under debug assertions objc2 checks each message it
        // sends against the method's encoding, which it allocates to parse: that build's
        // count is objc2's.
        assert!(
            cfg!(debug_assertions) || allocated == 0,
            "{allocated} allocations in {} steps",
            STEPS - 1
        );
    }

    /// A row is drawn as its request asks, by the record the worker writes of it: among its
    /// one largest it is its largest, wherever its uniform falls, and among all of its
    /// distribution where its uniform falls is which it is.
    fn a_row_is_drawn_as_its_request_asks<I, Drawn>(mut gpu: Gpu, files: &[crate::factory::Shard])
    where
        I: Fed,
        Drawn: Fed<Weights = I::Weights, Kept = I::Kept>,
    {
        let weights = <Chain<I> as Rungs>::load(&gpu, files).expect("the weights");
        let kept = I::keep(&mut gpu).expect("the pool");
        let mut built = Vec::new();
        let mut largest = Chain::<I>::hold(&gpu, &mut built).expect("the chain");
        let mut drawing = Chain::<Drawn>::hold(&gpu, &mut built).expect("the chain that draws");
        let regions =
            (Regions::<Sharing<Chain<I>, Sharing<Chain<Drawn>>>>::hold(&gpu)).expect("the regions");
        gpu.wire(&weights);
        let mut on = Shared {
            gpu,
            weights,
            kept,
            regions,
        };

        let all = SamplingParams::default();
        let one = SamplingParams {
            top_k: 1,
            ..SamplingParams::default()
        };
        let each = waited(&mut largest, &mut on, Draw::of(&all), |sampled| sampled);
        for uniform in [0.1, 0.9] {
            let asks = Draw::of(&one).by(uniform);
            let drawn = waited(&mut drawing, &mut on, asks, |sampled| sampled);
            assert_eq!(drawn, each, "among its one largest, at {uniform}");
        }
        let [low, high] = [0.1, 0.9].map(|uniform| {
            let asks = Draw::of(&all).by(uniform);
            waited(&mut drawing, &mut on, asks, |sampled| sampled)
        });
        assert_ne!(low, high, "among all of its distribution");
    }

    #[test]
    fn a_step_reads_its_token_where_the_step_before_wrote_it() {
        let dir = cached();
        let config = std::fs::read(dir.join("config.json")).expect("the config");
        let config: serde_json::Value = serde_json::from_slice(&config).expect("JSON");
        let gpu = Gpu::system().expect("a Metal 4 GPU");
        macro_rules! at {
            ($c:ty, $q:ty, $d:ty; ($narrowest:ty, $own:expr) $(, ($wider:ty, $owns:expr))*; $drawn:ty; $penalized:ty) => {{
                type I = Chat<$c, $q, $narrowest, $d>;
                if gpu.is::<$d>() && <I as Inference>::is(&config) {
                    let files = crate::factory::files(&dir).expect("the checkpoint's files");
                    return a_chain_samples_what_waited_steps_do::<I>(gpu, &files);
                }
            }};
        }
        scratchy_target_metal_models::instances!(ladders at);
        panic!("the build names no instantiation of {REPO} on this chip");
    }

    #[test]
    fn a_request_that_asks_for_its_one_largest_is_drawn_it() {
        let dir = cached();
        let config = std::fs::read(dir.join("config.json")).expect("the config");
        let config: serde_json::Value = serde_json::from_slice(&config).expect("JSON");
        let gpu = Gpu::system().expect("a Metal 4 GPU");
        macro_rules! at {
            ($c:ty, $q:ty, $d:ty; ($narrowest:ty, $own:expr) $(, ($wider:ty, $owns:expr))*; $drawn:ty; $penalized:ty) => {{
                type I = Chat<$c, $q, $narrowest, $d>;
                type Drawn = Chat<$c, $q, $drawn, $d>;
                if gpu.is::<$d>() && <I as Inference>::is(&config) {
                    let files = crate::factory::files(&dir).expect("the checkpoint's files");
                    return a_row_is_drawn_as_its_request_asks::<I, Drawn>(gpu, &files);
                }
            }};
        }
        scratchy_target_metal_models::instances!(ladders at);
        panic!("the build names no instantiation of {REPO} on this chip");
    }
    /// The rung `count` rows at `position` of a sequence are first run on.
    fn first(count: usize, position: u32) -> usize {
        let tokens = vec![OTHER; count];
        let rows = Rows {
            tokens: &tokens,
            position,
            pages: &[],
            draw: Draw::of(&SamplingParams::default()),
            prompt: &[],
            generated: &[],
        };
        rows.first(usize::MAX).0
    }

    /// The rows of its sequence that step is at, of the `every` a sequence may hold.
    fn reached(count: usize, position: u32, every: usize) -> usize {
        let tokens = vec![OTHER; count];
        let rows = Rows {
            tokens: &tokens,
            position,
            pages: &[],
            draw: Draw::of(&SamplingParams::default()),
            prompt: &[],
            generated: &[],
        };
        rows.first(every).1
    }

    /// A step is at the narrowest rung of the rows it reaches that holds them: through the
    /// last row it runs, which is past the last of its own where its rung is wider than
    /// they and the sequence holds too few before them. Past the last rung, and at a step
    /// of too few rows to have one, it is at every row a sequence may hold.
    #[test]
    fn a_step_is_at_the_rung_of_the_rows_it_reaches() {
        let every = 131_072;
        // Forty-three rows at a sequence's start: 64 rows run, 64 reached.
        assert_eq!(reached(43, 0, every), 64);
        assert_eq!(reached(43, 32, every), 1024);
        // Eleven rows after 6,000: 16 run, five of them held before, through row 6,011.
        assert_eq!(reached(11, 6000, every), 16_384);
        assert_eq!(reached(11, 1000, every), 1024);
        assert_eq!(reached(11, 1020, every), 16_384);
        assert_eq!(reached(11, 20_000, every), every);
        // Six hundred rows after six hundred: 1,024 run, through row 1,200.
        assert_eq!(reached(600, 600, every), 16_384);
        assert_eq!(reached(600, 0, every), 1024);
        // A step of fewer than 16 rows has no rung of it.
        assert_eq!(reached(5, 32, every), every);
        assert_eq!(reached(1, 0, every), every);
        // A rung no fewer than a sequence may hold is those.
        assert_eq!(reached(11, 6000, 8192), 8192);
        assert_eq!(reached(43, 32, 512), 512);
    }

    /// Rows that are no rung's count run on the rung Metal's workload covers them with,
    /// wherever they are in their sequence.
    #[test]
    fn rows_run_first_on_the_rung_the_workload_covers_them_with() {
        // Five rows: one step of the rung of 8, after thirty-two rows or after two.
        assert_eq!(first(5, 32), 8);
        assert_eq!(first(5, 2), 8);
        // A rung's own count is that rung.
        assert_eq!(first(8, 0), 8);
        assert_eq!(first(64, 0), 64);
        // Sixty-three rows: the rung of 64, at a sequence's start too. Nine: the rung of 16.
        // Sixty-five: the rung of 128, one step on the kernels main runs 65 rows on.
        assert_eq!(first(63, 0), 64);
        assert_eq!(first(9, 0), 16);
        assert_eq!(first(65, 0), 128);
        // More rows than the widest rung's run on it first.
        let widest = *LIVE_RUNGS.last().expect("a rung");
        assert_eq!(first(widest as usize + 5, 0), widest as usize);
    }
}
