// SPDX-License-Identifier: Apache-2.0
//! What the kernels that read a weight stored as MLX-affine codes share: a code's width and a
//! scale's group from the weight's extents, how a chip holds the codes, and which of them a
//! projection's rows take.

/// The inputs one scale covers: none where the weight states no scale.
pub(crate) const fn group(inputs: u64, scales: u64) -> u64 {
    match scales {
        0 => 0,
        scales => inputs / scales,
    }
}

/// The bits of one code, from the words a row of `inputs` codes packs into.
pub(crate) const fn bits(inputs: u64, words: u64) -> u64 {
    match inputs {
        0 => 0,
        inputs => words * 32 / inputs,
    }
}

/// Whether a chip holds a weight's codes of `bits` signed, each less half its range: its
/// `SIGNED_CODES` has a bit a width. A chip with the matrix unit holds 4-bit codes so, as the
/// unit's int8 by int4 product reads them, and every kernel that reads them from a register
/// flips them back.
pub(crate) const fn signed(held: u64, bits: u64) -> bool {
    held >> bits & 1 == 1
}

/// Whether the quad kernel's inputs are these: a row of 64 or 128 codes of a power-of-two
/// width.
pub(crate) const fn quad(inputs: u64, bits: u64) -> bool {
    (inputs == 64 || inputs == 128) && bits.is_power_of_two()
}

/// The outputs the one-row kernel computes whole: two of its threadgroups' four.
pub(crate) const FAST_OUTPUTS: u64 = 8;
/// The inputs a lane of it loads a block, at its widest over the code widths.
pub(crate) const LANE_INPUTS: u64 = 16;

/// Whether the one-row kernel computes a row of `inputs` codes of `bits` by `outputs`.
pub(crate) const fn fast(inputs: u64, outputs: u64, bits: u64) -> bool {
    outputs.is_multiple_of(FAST_OUTPUTS)
        && inputs.is_multiple_of(LANE_INPUTS)
        && !quad(inputs, bits)
}

/// The most outputs of a narrow projection, and the most rows it is one at.
const NARROW_OUTPUTS: u64 = 64;
const NARROW_ROWS: u64 = 64;

/// Whether a projection of 4-bit codes is narrow at `rows` rows, on a chip with the matrix
/// unit: its few outputs give a kernel of row tiles a handful of threadgroups, so the one-row
/// kernel runs a threadgroup row a row, re-reading weights that stay in cache.
pub(crate) const fn narrow(rows: u64, inputs: u64, outputs: u64, bits: u64) -> bool {
    rows >= 2
        && rows <= NARROW_ROWS
        && outputs <= NARROW_OUTPUTS
        && bits == 4
        && fast(inputs, outputs, bits)
}

/// The most rows one threadgroup of the wide kernel dots a decoded group with.
pub(crate) const WIDE_VECTORS: u64 = 5;

/// The rows a threadgroup of the wide kernel takes of a step's `rows`: the step's rows spread
/// evenly over the fewest threadgroups of at most [`WIDE_VECTORS`].
pub(crate) const fn vectors(rows: u64) -> u64 {
    match rows {
        0 => 0,
        rows => rows.div_ceil(rows.div_ceil(WIDE_VECTORS)),
    }
}

/// The rows from which a matmul of `inputs` by `outputs` runs as tiles of rows, on a chip the
/// wide kernel runs on: under them each row tile re-reads less of the weight than a matmul's
/// tile pads (MLX's `get_qmv_batch_limit` at generation 15 and later, which main bakes for
/// every chip the wide kernel runs on).
pub(crate) const fn matmul_rows(inputs: u64, outputs: u64) -> u64 {
    if inputs <= 2048 && outputs <= 2048 {
        18
    } else if inputs <= 4096 && outputs <= 4096 {
        12
    } else {
        10
    }
}

/// The rows the matrix unit's small tile takes, and the outputs one of its threadgroups
/// computes.
const SMALL_TILE_ROWS_MIN: u64 = 4;
pub(crate) const SMALL_TILE_ROWS_MAX: u64 = 16;
pub(crate) const SMALL_TILE_OUTPUTS: u64 = 16;

/// Whether the matrix unit's small tile takes a projection's `rows`, on a chip with the unit:
/// one that holds the 4-bit codes signed, as the unit reads them, at a step of 4 to 16 rows
/// whose own matvec would read the weight more than once. The wide kernel reads it once a threadgroup of
/// rows, every other once a row; under 4 rows the unit's padded tile costs what the re-reads
/// do, and past 16 a second tile of rows re-reads the weight. A narrow projection keeps its
/// one-row kernel.
pub(crate) const fn small_tile(held: u64, rows: u64, inputs: u64, outputs: u64, bits: u64) -> bool {
    let reads = if quad(inputs, bits) || rows >= matmul_rows(inputs, outputs) {
        rows
    } else {
        rows.div_ceil(vectors(rows))
    };
    bits == 4
        && signed(held, bits)
        && rows >= SMALL_TILE_ROWS_MIN
        && rows <= SMALL_TILE_ROWS_MAX
        && outputs.is_multiple_of(SMALL_TILE_OUTPUTS)
        && !narrow(rows, inputs, outputs, bits)
        && reads > 1
}

/// The rows one threadgroup of the int8 matmul multiplies: whole tiles of them are a step's.
pub(crate) const INT8_TILE_ROWS: u64 = 32;
/// The inputs it quantizes together, each chunk of a row at its own scale.
pub(crate) const INT8_CHUNK: u64 = 64;

/// The outputs one threadgroup of the int8 matmul computes: 128 where they divide a weight's
/// `outputs`, else 64, a simdgroup every 32.
pub(crate) const fn int8_tile(outputs: u64) -> u64 {
    if outputs.is_multiple_of(128) { 128 } else { 64 }
}

/// Whether the matrix unit multiplies a projection's `rows`, on a chip with the unit: a tile of
/// rows or more, of a weight whose inputs are whole chunks under a scale every 64 or 128. Fewer
/// rows pad its tile past what the unit saves.
pub(crate) const fn unit_matmul(rows: u64, inputs: u64, group: u64) -> bool {
    rows >= INT8_TILE_ROWS && inputs.is_multiple_of(INT8_CHUNK) && (group == 64 || group == 128)
}

/// Whether the matrix unit's int8 matmul takes a projection's `rows`, on a chip with the unit:
/// whole tiles of the rows the unit multiplies, of a weight of 4-bit codes the chip holds
/// signed, whose outputs are whole tiles. A narrow projection keeps its one-row kernel.
pub(crate) const fn int8_matmul(
    held: u64,
    rows: u64,
    inputs: u64,
    outputs: u64,
    bits: u64,
    group: u64,
) -> bool {
    bits == 4
        && signed(held, bits)
        && unit_matmul(rows, inputs, group)
        && rows.is_multiple_of(INT8_TILE_ROWS)
        && outputs.is_multiple_of(64)
        && !narrow(rows, inputs, outputs, bits)
}

/// The rows and the outputs one threadgroup of the simdgroup matmul computes.
pub(crate) const MATMUL_TILE: u64 = 32;
/// The threadgroups a matmul of few tiles is split along its inputs to fill.
const SPLIT_THREADGROUPS: u64 = 512;

/// The tiles of `tile` outputs a matmul's last threadgroups leave short: one, or none.
pub(crate) const fn short_tiles(outputs: u64, tile: u64) -> u64 {
    match outputs.is_multiple_of(tile) {
        true => 0,
        false => 1,
    }
}

/// The rows and the outputs one threadgroup of the matrix unit's matmul over codes computes,
/// and the inputs it decodes a step.
pub(crate) const UNIT_TILE: u64 = 64;
/// The simdgroups of one of its threadgroups that multiply.
const UNIT_SIMDGROUPS: u64 = 4;
/// From where a fifth simdgroup that decodes the next step's weight tile while the four
/// multiply is measured faster (main's `NaxDequant`, on a base M5): more rows than two tiles,
/// six tiles of outputs and sixteen steps of inputs. Under them the threadgroups it crowds
/// off a core cost more than the overlap saves.
const PRODUCER_ROWS: u64 = 2 * UNIT_TILE + 1;
const PRODUCER_OUTPUT_TILES: u64 = 6;
const PRODUCER_INPUT_STEPS: u64 = 16;

/// The simdgroups of a threadgroup with one that decodes ahead.
pub(crate) const UNIT_AHEAD: u64 = UNIT_SIMDGROUPS + 1;

/// The simdgroups of a threadgroup of the matrix unit's matmul over codes: the four that
/// multiply, and a fifth that decodes ahead where it is the faster.
pub(crate) const fn unit_simdgroups(rows: u64, inputs: u64, outputs: u64) -> u64 {
    let ahead = rows >= PRODUCER_ROWS
        && outputs.div_ceil(UNIT_TILE) >= PRODUCER_OUTPUT_TILES
        && inputs / UNIT_TILE >= PRODUCER_INPUT_STEPS;
    match ahead {
        true => UNIT_AHEAD,
        false => UNIT_SIMDGROUPS,
    }
}

/// The stretches of its inputs a matmul of `rows` by `outputs` is computed in, each by its own
/// threadgroups and summed after (MLX's `qmm_splitk`): as many as bring its tiles to
/// [`SPLIT_THREADGROUPS`], each whole groups of the weight's scales. Codes of 4 bits alone are
/// split.
pub(crate) const fn split(rows: u64, inputs: u64, outputs: u64, group: u64, bits: u64) -> u64 {
    let tiles = outputs.div_ceil(MATMUL_TILE) * rows.div_ceil(MATMUL_TILE);
    if bits != 4 || tiles == 0 || group == 0 || inputs < group {
        return 1;
    }
    let mut split = SPLIT_THREADGROUPS / tiles;
    if split > inputs / group {
        split = inputs / group;
    }
    while split > 1 && !inputs.is_multiple_of(split * group) {
        split -= 1;
    }
    match split {
        0 => 1,
        split => split,
    }
}

/// The threadgroup memory a quantizing norm's row may take.
const NORM_ROW_BYTES: u64 = 32_768;

/// Whether a threadgroup of `threads` that norms a row of `cols` holds it in threadgroup memory
/// beside the partial sums of its squares: two bytes a value, four a thread.
pub(crate) const fn norm_holds_row(cols: u64, threads: u64) -> bool {
    2 * cols + 4 * threads <= NORM_ROW_BYTES
}
