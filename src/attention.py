"""HoliScene object-aware attention and per-branch LoRA selection.

Adapted from OminiControl by Tan et al. (Apache-2.0) for pair-specific
coordinate routing in HoliScene.
"""

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb
from peft.tuners.tuners_utils import BaseTunerLayer

from .position import rotate_heads


@contextmanager
def select_adapter(modules, name):
    """Apply the selected adapter for one branch and restore the old scales."""
    saved = []
    try:
        for module in modules:
            if not isinstance(module, BaseTunerLayer):
                continue
            for adapter in module.active_adapters:
                if adapter in module.scaling:
                    saved.append((module, adapter, module.scaling[adapter]))
                    module.scaling[adapter] = 1 if adapter == name else 0
        yield
    finally:
        for module, adapter, scale in reversed(saved):
            module.scaling[adapter] = scale


class Routing:
    """Branches are text, target, target context, then references by object."""

    def __init__(self, lengths, counts, membership):
        self.owners = [obj for obj, count in enumerate(counts) for _ in range(count)]
        if len(lengths) != 3 + len(self.owners):
            raise ValueError("Expected one context followed by all reference views.")
        if membership.shape != (len(counts), lengths[1]):
            raise ValueError(
                "Expected one membership vector per object on the target grid."
            )

        # Background tokens may attend to any object. Overlap tokens may
        # communicate with all objects whose cuboids cover those tokens.
        active = membership > 0
        blocked = active.any(dim=0) & ~active
        bias = torch.zeros_like(membership).masked_fill_(blocked, -torch.inf)
        self.masks = {}
        text, target, context = lengths[:3]
        all_refs = []
        for idx, owner in enumerate(self.owners, start=3):
            ref = lengths[idx]
            # A reference sees text, target, context and its own view only.
            reverse = bias.new_zeros(1, 1, ref, text + target + context + ref)
            reverse[..., text : text + target] = bias[owner]
            self.masks[idx] = reverse
            all_refs.append(bias[owner, :, None].expand(target, ref))

        prefix = bias.new_zeros(target, text + target + context)
        self.masks[1] = torch.cat([prefix, *all_refs], dim=-1)[None, None]

    def visible(self, index, branches):
        if index < 3:
            return branches
        return [*branches[:3], branches[index]]


def _pairwise_target(query, object_queries, keys, values, routing):
    # Use a separate target coordinate system per object. Normalize scores
    # jointly so all references compete in the same softmax.
    scale = 1.0 / math.sqrt(query.shape[-1])
    queries = [query] * 3 + [object_queries[i] for i in routing.owners]
    scores = torch.cat(
        [torch.matmul(q, k.transpose(-2, -1)) * scale for q, k in zip(queries, keys)],
        dim=-1,
    )
    probs = torch.softmax(scores + routing.masks[1], dim=-1)
    return torch.matmul(probs, torch.cat(values, dim=2)).to(query.dtype)


def attention(
    attn, states, adapters, positions, routing, *, coordinates=None, objects=None
):
    """Run dual-stream attention with 3D coordinates, or joint FLUX attention."""
    dual = coordinates is not None
    batch = states[0].shape[0]

    def heads(x):
        return x.view(batch, -1, attn.heads, x.shape[-1] // attn.heads).transpose(1, 2)

    queries, keys, values = [], [], []
    for i, state in enumerate(states):
        if dual and i == 0:
            query = attn.norm_added_q(heads(attn.add_q_proj(state)))
            key = attn.norm_added_k(heads(attn.add_k_proj(state)))
            value = heads(attn.add_v_proj(state))
        else:
            with select_adapter((attn.to_q, attn.to_k, attn.to_v), adapters[i]):
                query = attn.norm_q(heads(attn.to_q(state)))
                key = attn.norm_k(heads(attn.to_k(state)))
                value = heads(attn.to_v(state))
        queries.append(apply_rotary_emb(query, positions[i]))
        keys.append(apply_rotary_emb(key, positions[i]))
        values.append(value)

    if dual:
        target = queries[1]
        for i, coord in enumerate(coordinates, start=1):
            queries[i] = rotate_heads(queries[i], coord)
            keys[i] = rotate_heads(keys[i], coord)
        object_queries = [rotate_heads(target, coord) for coord in objects]

    outputs = []
    for i, query in enumerate(queries):
        if dual and i == 1:
            result = _pairwise_target(query, object_queries, keys, values, routing)
        else:
            result = F.scaled_dot_product_attention(
                query,
                torch.cat(routing.visible(i, keys), dim=2),
                torch.cat(routing.visible(i, values), dim=2),
                attn_mask=routing.masks.get(i),
            ).to(query.dtype)
        result = result.transpose(1, 2).reshape(batch, query.shape[2], -1)
        if dual and i == 0:
            result = attn.to_add_out(result)
        elif getattr(attn, "to_out", None) is not None:
            with select_adapter((attn.to_out[0],), adapters[i]):
                result = attn.to_out[0](result)
        outputs.append(result)
    return outputs
