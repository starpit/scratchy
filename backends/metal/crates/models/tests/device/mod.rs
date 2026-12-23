// SPDX-License-Identifier: Apache-2.0
//! The device at one checkpoint, for the tests that run steps of `Chat = llama o Generate` on
//! it: `device!` states the checkpoint and the Hub repository its file is cached from, and
//! gives the test the point of the workload, the checkpoint's file, the pipelines of a step,
//! and `Device`, which holds one sequence and launches a step of it.

macro_rules! device {
    ($checkpoint:ty, $repo:literal) => {
        type C = $checkpoint;
        type D = ::scratchy_target_metal_kernels::AppleGpu<17, false>;
        /// A step of `ROWS` rows of one sequence of 128 pages.
        type W<const ROWS: u64> = ::scratchy_target_metal_kernels::Step<ROWS, 1, 128>;
        type At<const ROWS: u64> = ::scratchy_target_metal_models::chat::Chat<
            C,
            ::scratchy_quantizations::Dense,
            W<ROWS>,
            D,
        >;
        type Weave<const ROWS: u64> = ::scratchy_target_metal_models::chat::Woven<C, W<ROWS>>;
        type Region<const ROWS: u64> = ::scratchy_target_metal_models::llama::Region<
            C,
            ::scratchy_quantizations::Dense,
            Weave<ROWS>,
            D,
        >;
        type Weights =
            ::scratchy_target_metal_models::llama::Weights<C, ::scratchy_quantizations::Dense, D>;
        type Logits<const ROWS: u64> = ::scratchy_target_metal_models::llama::Logits<
            C,
            ::scratchy_quantizations::Dense,
            Weave<ROWS>,
            D,
        >;
        type Tokens<const ROWS: u64> =
            ::scratchy_target_metal_models::generate::Tokens<Logits<ROWS>, Weave<ROWS>, D>;

        const REPO: &str = $repo;

        /// A file of the checkpoint's repository, from the local Hub cache.
        fn cached(file: &str) -> ::std::path::PathBuf {
            let root = ::hf_hub_downloader::cache::default_root();
            ::hf_hub_downloader::cache::cached_path(&root, REPO, "main", file).unwrap_or_else(
                || panic!("{REPO}: not in the local Hub cache (`scr model pull {REPO}`)"),
            )
        }

        /// The checkpoint's one file.
        fn checkpoint() -> Vec<u8> {
            let path = cached("model.safetensors");
            ::std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        }

        /// The pipeline of each launch of the step that runs, in order: each distinct kernel
        /// is baked and built once, and its launches share it.
        fn pipelines<const ROWS: u64>(
            gpu: &::scratchy_target_metal_kernels::launch::Gpu,
        ) -> Vec<::scratchy_target_metal_kernels::launch::Pipeline> {
            use ::scratchy_target_metal_kernels::Key;
            use ::scratchy_target_metal_kernels::launch::Pipeline;
            let scratch = ::std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
            let mut built: Vec<(Key, Pipeline)> = Vec::new();
            let running = (At::<ROWS>::LAUNCHES.iter())
                .flat_map(|body| body.iter())
                .filter(|(runs, _)| *runs);
            running
                .map(
                    |(_, key)| match built.iter().find(|(seen, _)| seen == key) {
                        Some((_, pipeline)) => pipeline.clone(),
                        None => {
                            let metallib =
                                ::scratchy_target_metal_kernels::bake::bake(key, scratch)
                                    .expect("the kernel's metallib");
                            let pipeline = gpu.pipeline(&metallib, key).expect("its pipeline");
                            built.push((*key, pipeline.clone()));
                            pipeline
                        }
                    },
                )
                .collect()
        }

        /// The device, holding one sequence at the point of `ROWS` rows a step: its weights,
        /// its region, its kinds and the pipelines of a step.
        struct Device<const ROWS: u64> {
            gpu: ::scratchy_target_metal_kernels::launch::Gpu,
            weights: ::scratchy_target_metal_kernels::launch::Buffer<Weights>,
            region: ::scratchy_target_metal_kernels::launch::Buffer<Region<ROWS>>,
            held: ::scratchy_target_metal_models::chat::Held<C, W<ROWS>>,
            pipelines: Vec<::scratchy_target_metal_kernels::launch::Pipeline>,
        }

        impl<const ROWS: u64> Device<ROWS> {
            fn new(file: &[u8]) -> Self {
                use ::scratchy_target_metal_kernels::launch::{Buffer, Gpu};
                let gpu = Gpu::system().expect("a Metal 4 GPU");
                let mut weights =
                    Buffer::<Weights>::hold::<At<ROWS>>(&gpu).expect("the weights' buffer");
                assert_eq!(Weights::load(&[file], &mut weights), Ok(()));
                let region = Buffer::<Region<ROWS>>::hold::<At<ROWS>>(&gpu).expect("the region");
                let held = ::scratchy_target_metal_models::chat::Held::<C, W<ROWS>>::hold(&gpu)
                    .expect("the kinds' buffers");
                let pipelines = pipelines::<ROWS>(&gpu);
                gpu.wire(&region);
                Self {
                    gpu,
                    weights,
                    region,
                    held,
                    pipelines,
                }
            }

            /// One step, exactly its point: `tokens`, a row each, from `position` of the
            /// sequence, which holds the rows before them and keeps row `r` at its place of
            /// page `r / PAGE_ROWS`, the pool's page of that number; the last row is sampled,
            /// and its token is what is returned.
            fn launch(&mut self, tokens: &[u32], position: u32) -> u32 {
                let page_rows =
                    <W<ROWS> as ::scratchy_target_metal_kernels::Workload>::PAGE_ROWS as u32;
                let rows = ROWS as u32;
                let held = &mut self.held;
                held.tokens.write_ids_ids().copy_from_slice(tokens);
                for row in 0..rows {
                    let at = position + row;
                    held.positions.write_at_rows()[row as usize] = at;
                    held.slots.write_rows_mapping()[row as usize] = at;
                    held.blocks.write_pages_table()[(at / page_rows) as usize] = at / page_rows;
                }
                held.blocks.write_used_rows()[0] = position + rows;
                held.sampling.write_rows_indices()[0] = rows - 1;
                held.sampling.write_count_rows()[0] = 1;
                let (pipelines, region, weights, held) =
                    (&self.pipelines, &mut self.region, &self.weights, &self.held);
                (self.gpu)
                    .step(|on| {
                        ::scratchy_target_metal_models::chat::chat::<
                            C,
                            ::scratchy_quantizations::Dense,
                            W<ROWS>,
                            D,
                        >(on, pipelines, region, weights, held)
                    })
                    .expect("a step");
                self.region.read::<Tokens<ROWS>>()[0]
            }
        }
    };
}
