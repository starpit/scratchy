# The llama forward, in torch-idiom Python. Parsed by scratchy
# (compiler/frontend/src/parse_python.rs), never executed by the
# compiler. Executed under torch only by the CI oracle, where the SAME
# text is the reference implementation and the spec at once.
import torch
import torch.nn.functional as F


@forward
def llama(input_ids: Tokens, positions: Positions, kv: Kv, slots: Slots, blocks: Blocks):
    rotary = rope_table(rope_theta, head_dim, rope_scaling)
    hidden_states = embed(input_ids, embed_tokens)
    for layer in range(num_hidden_layers):
        normed = rmsnorm(hidden_states, input_layernorm[layer], eps=rms_norm_eps)
        q = rope(gemm(normed, self_attn.q_proj[layer]), positions, rotary)
        k = rope(gemm(normed, self_attn.k_proj[layer]), positions, rotary)
        v = gemm(normed, self_attn.v_proj[layer])
        kv[layer] = append(kv[layer], k, v, slots)
        attn = attention(q, kv[layer], blocks)
        hidden_states = add(gemm(attn, self_attn.o_proj[layer]), hidden_states)
        normed2 = rmsnorm(hidden_states, post_attention_layernorm[layer], eps=rms_norm_eps)
        gate = silu(gemm(normed2, mlp.gate_proj[layer]))
        up = gemm(normed2, mlp.up_proj[layer])
        hidden_states = add(gemm(gate * up, mlp.down_proj[layer]), hidden_states)
    logits = gemm(rmsnorm(hidden_states, norm, eps=rms_norm_eps), lm_head)
    return logits, kv
