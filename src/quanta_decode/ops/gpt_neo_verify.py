"""Batch native FP4 projections while preserving each GPT-Neo query's KV prefix."""
import torch
from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoForCausalLM, GPTNeoSelfAttention

from quanta_decode.ops.native_fp4 import NativeFP4Linear, pack_activations


def supports_prefix_verification(model):
    if type(model) is not GPTNeoForCausalLM or model.training:
        return False
    for block in model.transformer.h:
        attention = block.attn.attention
        if type(attention) is not GPTNeoSelfAttention:
            return False
        projections = (attention.q_proj, attention.k_proj, attention.v_proj,
                       attention.out_proj, block.mlp.c_fc, block.mlp.c_proj)
        if not all(type(layer) is NativeFP4Linear and layer.per_row and not layer.adaptive_precision
                   for layer in projections):
            return False
    return True


def _one_row_at_a_time(layer, x):
    return torch.cat([layer(row) for row in x.split(1, dim=1)], dim=1)


def prefix_scores(model, ids, cache, vocab):
    """Score unpadded, single-request decode positions and advance their cache."""
    body = model.transformer
    outputs = []
    # Native scaled_mm physically pads each single-row reference to 16 rows.
    # Stay in that physical shape for every grouped projection.
    for tokens in ids.split(16, dim=1):
        start = cache.get_seq_length()
        positions = torch.arange(start, start + tokens.size(1), device=tokens.device)
        hidden = body.wte(tokens) + body.wpe(positions[None])
        for block in body.h:
            attn = block.attn.attention
            x = _one_row_at_a_time(block.ln_1, hidden)
            packed = pack_activations(x.reshape(-1, x.shape[-1]), per_row=True)
            heads = []
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
                y = proj.rowwise_product(*packed, x.dtype)
                if proj.bias is not None:
                    y = y + proj.bias
                heads.append(attn._split_heads(y.reshape(*x.shape[:-1], proj.out_features),
                                               attn.num_heads, attn.head_dim))
            q, k, v = heads
            keys, values = cache.update(k.contiguous(), v.contiguous(), attn.layer_id,
                                        {"cache_position": positions})
            contexts = []
            for j in range(tokens.size(1)):
                end = start + j + 1
                # _attn also implements GPT-Neo's alternating local attention mask.
                context, _ = attn._attn(q[:, :, j:j+1].contiguous(), keys[:, :, :end].contiguous(),
                                        values[:, :, :end].contiguous())
                contexts.append(attn._merge_heads(context, attn.num_heads, attn.head_dim))
            hidden = hidden + attn.out_proj(torch.cat(contexts, dim=1))
            x = block.mlp.c_fc(_one_row_at_a_time(block.ln_2, hidden))
            hidden = hidden + block.mlp.c_proj(_one_row_at_a_time(block.mlp.act, x))
        for row in hidden.split(1, dim=1):
            outputs.append(model.lm_head(body.ln_f(row))[..., :vocab])
    return torch.cat(outputs, dim=1)
