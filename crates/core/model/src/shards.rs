// SPDX-License-Identifier: Apache-2.0
//! A checkpoint's weight files, mapped: the tensors their headers state, as the source a
//! generated loader reads.
//!
//! Opening one reads the headers alone. A tensor's bytes are first touched where a loader
//! places them.

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use scratchy_inference::kernel::Format;
use scratchy_inference::state::Bytes;
use scratchy_inference::weights::{Mapped, Source, Tensor};

use crate::error::{ModelError, ModelResult};
use crate::weight::{SafeTensorsIndex, unindexed_shards_in};

/// Where a tensor's bytes are: which of the checkpoint's files, and where in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stored {
    file: usize,
    begin: usize,
    end: usize,
}

/// One tensor a header states.
struct Entry {
    name: String,
    format: Format,
    shape: Vec<u64>,
    stored: Stored,
}

/// A checkpoint's weight files, each mapped, and every tensor their headers state.
pub struct Shards {
    files: Vec<Mmap>,
    tensors: Vec<Entry>,
}

/// The element a header's dtype is, where a value can hold it. A tensor of any other is no
/// forward's weight.
fn format(dtype: Dtype) -> Option<Format> {
    match dtype {
        Dtype::F16 => Some(Format::F16),
        Dtype::BF16 => Some(Format::Bf16),
        Dtype::F32 => Some(Format::F32),
        Dtype::U32 => Some(Format::U32),
        Dtype::I32 => Some(Format::I32),
        Dtype::I8 => Some(Format::I8),
        Dtype::U8 => Some(Format::U8),
        _ => None,
    }
}

impl Shards {
    /// Map the weight files of the checkpoint in `dir` and read their headers: the files its
    /// index names, else its one `model.safetensors`, else its numbered shards.
    pub fn open(dir: &Path) -> ModelResult<Self> {
        let index = dir.join("model.safetensors.index.json");
        let single = "model.safetensors";
        let names = if index.exists() {
            SafeTensorsIndex::from_file(&index)?.shard_files()
        } else if dir.join(single).exists() {
            vec![single.to_string()]
        } else {
            unindexed_shards_in(dir)
        };
        if names.is_empty() {
            return Err(ModelError::WeightNotFound(dir.display().to_string()));
        }
        let mut shards = Self {
            files: Vec::with_capacity(names.len()),
            tensors: Vec::new(),
        };
        for name in &names {
            let path = dir.join(name);
            // SAFETY: the mapping is read-only and private to this process; a checkpoint's
            // files are not rewritten while it is served.
            let map = unsafe { Mmap::map(&File::open(&path)?) }?;
            let header = SafeTensors::deserialize(&map)
                .map_err(|error| ModelError::SafeTensors(format!("{}: {error}", path.display())))?;
            let file = shards.files.len();
            for (name, view) in header.tensors() {
                let Some(format) = format(view.dtype()) else {
                    continue;
                };
                let data = view.data();
                let begin = data.as_ptr() as usize - map.as_ptr() as usize;
                shards.tensors.push(Entry {
                    name,
                    format,
                    shape: view.shape().iter().map(|&extent| extent as u64).collect(),
                    stored: Stored {
                        file,
                        begin,
                        end: begin + data.len(),
                    },
                });
            }
            shards.files.push(map);
        }
        Ok(shards)
    }
}

impl Mapped for Shards {
    fn bytes(&self, stored: &Stored) -> &[u8] {
        &self.files[stored.file][stored.begin..stored.end]
    }
}

impl Source for Shards {
    type From = Stored;

    fn tensors<E>(
        &self,
        mut each: impl FnMut(&Tensor<'_>, &Stored) -> Result<(), E>,
    ) -> Result<(), E> {
        for entry in &self.tensors {
            let tensor = Tensor {
                name: &entry.name,
                format: entry.format,
                shape: &entry.shape,
                bytes: Bytes::new((entry.stored.end - entry.stored.begin) as u64),
            };
            each(&tensor, &entry.stored)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use safetensors::tensor::TensorView;

    use super::*;

    /// A checkpoint's one file is mapped, and its header's tensors are the source's: each
    /// with its element, extents and bytes, and a tensor of an element no value holds left
    /// out.
    #[test]
    fn a_files_tensors_are_the_sources() {
        let dir = tempfile::tempdir().expect("a directory");
        let gain: Vec<u8> = (0..12).collect();
        let ids = [0u8; 16];
        let tensors = HashMap::from([
            (
                "model.norm.weight",
                TensorView::new(Dtype::BF16, vec![2, 3], &gain).expect("a view"),
            ),
            (
                "model.position_ids",
                TensorView::new(Dtype::I64, vec![2], &ids).expect("a view"),
            ),
        ]);
        let file = safetensors::serialize(&tensors, None).expect("the file's bytes");
        std::fs::write(dir.path().join("model.safetensors"), file).expect("the file");

        let shards = Shards::open(dir.path()).expect("the checkpoint");
        let mut seen = Vec::new();
        let read: Result<(), ()> = shards.tensors(|tensor, stored| {
            seen.push((
                tensor.name.to_string(),
                tensor.format,
                tensor.shape.to_vec(),
                tensor.bytes,
                shards.bytes(stored).to_vec(),
            ));
            Ok(())
        });
        assert_eq!(read, Ok(()));
        assert_eq!(
            seen,
            [(
                "model.norm.weight".to_string(),
                Format::Bf16,
                vec![2, 3],
                Bytes::new(12),
                gain,
            )]
        );
    }

    /// A directory with no weight file is no checkpoint.
    #[test]
    fn a_directory_without_weights_is_not_found() {
        let dir = tempfile::tempdir().expect("a directory");
        assert!(matches!(
            Shards::open(dir.path()),
            Err(ModelError::WeightNotFound(_))
        ));
    }
}
