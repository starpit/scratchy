// SPDX-License-Identifier: Apache-2.0
//! The kernels of `shaders/quantized_qmv.metal`: a matmul of one row whose weight is stored as
//! MLX-affine codes, `w = scale * code + offset`, with a scale and an offset a group of inputs.
//! Each reads the weight as its checkpoint stores it: the codes' words, the scales and the
//! offsets, a row an output.

/// The outputs one threadgroup computes: two simdgroups of two rows.
const TILE_OUTPUTS: u64 = 4;
/// The inputs a lane loads a block, at its widest over the code widths.
const LANE_INPUTS: u64 = 16;
/// The outputs the block of the gated kernel's shader asserts whole.
const GATED_BLOCK_OUTPUTS: u64 = 8;

/// The inputs one scale covers: none where the weight states no scale.
const fn group(inputs: u64, scales: u64) -> u64 {
    match scales {
        0 => 0,
        scales => inputs / scales,
    }
}

/// The bits of one code, from the words a row of `inputs` codes packs into.
const fn bits(inputs: u64, words: u64) -> u64 {
    match inputs {
        0 => 0,
        inputs => words * 32 / inputs,
    }
}

/// Whether the quad kernel's inputs are these: a row of 64 or 128 codes of a power-of-two
/// width.
const fn quad(inputs: u64, bits: u64) -> bool {
    (inputs == 64 || inputs == 128) && bits.is_power_of_two()
}

// One row: each threadgroup computes four outputs, a lane dotting its sixteen inputs of every
// block of the row.
scratchy_inference_macros::kernel! {
    affine_qmv_fast in "quantized_qmv",
    symbols: {
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)))
            = (f16 | bf16, f16, f16, u32, 32 | 64 | 128, 4)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)))
            = (f16 | bf16, bf16, bf16, u32, 32 | 64 | 128, 4)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)))
            = (f16, f16, f16, u32, 64, 2 | 3 | 8)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
        (elem(x), elem(w.scale), elem(w.offset), elem(w.codes),
            group(cols(x), cols(w.scale)), bits(cols(x), cols(w.codes)))
            = (bf16, bf16, bf16, u32, 64, 2 | 3 | 8)
            => "affine_qmv_fast_{0}_s_{1}_gs_{4}_b_{5}_batch_0",
    },
    stored: { w: weight },
    claims: { y = gemm(x, w) },
    shape: { y = [rows(x), cols(w)] of elem(x) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(w),
    },
    bind: {
        w = read w.codes,
        scales = read w.scale,
        biases = read w.offset,
        x = read x,
        y = write y,
    },
    requires: rows(x) == 1
        && cols(w) % (2 * TILE_OUTPUTS) == 0
        && cols(x) % LANE_INPUTS == 0
        && !quad(cols(x), bits(cols(x), cols(w.codes))),
    grid: [1, div_ceil(cols(w), TILE_OUTPUTS), 1] of [32, 2, 1],
}

// One row of a gated MLP: both projections of a block of four outputs, then the activation of
// the gate's times the up's.
scratchy_inference_macros::kernel! {
    affine_qmv_gated_fast in "quantized_qmv",
    symbols: {
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 32, 4 | 8, 32, 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 64, 2 | 3 | 4 | 8, 64, 2 | 3 | 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, f16, f16, u32, f16, f16, u32, 128, 4 | 8, 128, 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 32, 4 | 8, 32, 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 64, 2 | 3 | 4 | 8, 64, 2 | 3 | 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
        (elem(x), elem(gate.scale), elem(gate.offset), elem(gate.codes),
            elem(up.scale), elem(up.offset), elem(up.codes),
            group(cols(x), cols(gate.scale)), bits(cols(x), cols(gate.codes)),
            group(cols(x), cols(up.scale)), bits(cols(x), cols(up.codes)))
            = (f16 | bf16, bf16, bf16, u32, bf16, bf16, u32, 128, 4 | 8, 128, 4 | 8)
            => "affine_qmv_gated_fast_{0}_s_{1}_gs_{7}_b_{8}",
    },
    stored: { gate: weight, up: weight },
    claims: { y = mul(silu(gemm(x, gate)), gemm(x, up)) },
    shape: { y = [rows(x), cols(gate)] of elem(x) },
    const: {
        IN_VEC_SIZE: int = cols(x),
        OUT_VEC_SIZE: int = cols(gate),
        GATED_ACT: int = 0,
    },
    bind: {
        gate_w = read gate.codes,
        gate_scales = read gate.scale,
        gate_biases = read gate.offset,
        x = read x,
        y = write y,
        up_w = read up.codes,
        up_scales = read up.scale,
        up_biases = read up.offset,
    },
    requires: rows(x) == 1
        && cols(gate) % GATED_BLOCK_OUTPUTS == 0
        && cols(x) % LANE_INPUTS == 0
        && bits(cols(x), cols(gate.codes)) == bits(cols(x), cols(up.codes))
        && group(cols(x), cols(gate.scale)) == group(cols(x), cols(up.scale)),
    grid: [1, div_ceil(cols(gate), TILE_OUTPUTS), 1] of [32, 4, 1],
}
