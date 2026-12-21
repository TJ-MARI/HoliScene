# Portions adapted from Diffusers, licensed under Apache-2.0.
# Copyright 2025 Black Forest Labs and The HuggingFace Team. All rights reserved.
"""Generate one HoliScene image with a FLUX.1-dev pipeline and a LoRA.

Branch operations adapted from OminiControl by Tan et al. and FLUX sampling
adapted from Hugging Face Diffusers (Apache-2.0). Modified for HoliScene.
"""

from dataclasses import dataclass

import numpy as np
import torch
from diffusers.pipelines.flux.pipeline_flux import (
    FluxPipelineOutput,
    calculate_shift,
    retrieve_timesteps,
)
from PIL import Image

from .attention import Routing, attention, select_adapter
from .position import FluxPosEmbed3D, coordinate_embedding


@dataclass
class PoseControlledCondition:
    """A context or reference image and its aligned cuboid coordinates."""

    condition: Image.Image | torch.Tensor
    adapter_setting: str
    condition_3d_map: Image.Image | torch.Tensor
    position_delta: tuple[int, int] | np.ndarray

    def encode(self, pipe):
        pixels = pipe.image_processor.preprocess(self.condition)
        pixels = pixels.to(device=pipe._execution_device, dtype=pipe.dtype)
        latent = pipe.vae.encode(pixels).latent_dist.sample()
        latent = (
            latent - pipe.vae.config.shift_factor
        ) * pipe.vae.config.scaling_factor
        tokens = pipe._pack_latents(latent, *latent.shape)
        batch, _, height, width = latent.shape
        ids = pipe._prepare_latent_image_ids(
            batch, height // 2, width // 2, pixels.device, pixels.dtype
        )
        ids[:, 1] += self.position_delta[0]
        ids[:, 2] += self.position_delta[1]
        return tokens, ids


def _dual_block(
    block, states, tembs, adapters, positions, routing, coordinates, objects
):
    params = [block.norm1_context(states[0], emb=tembs[0])]
    for i, state in enumerate(states[1:], start=1):
        with select_adapter((block.norm1.linear,), adapters[i]):
            params.append(block.norm1(state, emb=tembs[i]))

    updates = attention(
        block.attn,
        [p[0] for p in params],
        adapters,
        positions,
        routing,
        coordinates=coordinates,
        objects=objects,
    )
    outputs = []
    for i, (state, update) in enumerate(zip(states, updates)):
        _, gate, shift, scale, mlp_gate = params[i]
        state = (state + update * gate[:, None]).to(state.dtype)
        norm = block.norm2_context if i == 0 else block.norm2
        features = norm(state) * (1 + scale[:, None]) + shift[:, None]
        if i == 0:
            state = block.ff_context(features) * mlp_gate[:, None] + state
        else:
            with select_adapter((block.ff.net[2],), adapters[i]):
                state = state + block.ff(features) * mlp_gate[:, None]
        outputs.append(state)
    return outputs


def _single_block(block, states, tembs, adapters, positions, routing):
    normalized, gates, features = [], [], []
    for i, state in enumerate(states):
        with select_adapter((block.norm.linear, block.proj_mlp), adapters[i]):
            x, gate = block.norm(state, emb=tembs[i])
            normalized.append(x)
            gates.append(gate)
            features.append(block.act_mlp(block.proj_mlp(x)))
    updates = attention(block.attn, normalized, adapters, positions, routing)
    outputs = []
    for i, state in enumerate(states):
        with select_adapter((block.proj_out,), adapters[i]):
            x = torch.cat((updates[i], features[i]), dim=2)
            outputs.append(gates[i][:, None] * block.proj_out(x) + state)
    return outputs


def _predict(
    model,
    text,
    images,
    pooled,
    times,
    guidance,
    adapters,
    positions,
    routing,
    coordinates,
    objects,
):
    states = [model.context_embedder(text)]
    for i, image in enumerate(images, start=1):
        with select_adapter((model.x_embedder,), adapters[i]):
            states.append(model.x_embedder(image))

    dtype = states[1].dtype
    tembs = [
        model.time_text_embed(t.to(dtype) * 1000, g.to(dtype) * 1000, pooled)
        for t, g in zip(times, guidance)
    ]
    for block in model.transformer_blocks:
        states = _dual_block(
            block, states, tembs, adapters, positions, routing, coordinates, objects
        )
    for block in model.single_transformer_blocks:
        states = _single_block(block, states, tembs, adapters, positions, routing)
    return model.proj_out(model.norm_out(states[1], tembs[1]))


@torch.no_grad()
def MultiObjPosecontrolledgenerate(
    pipeline,
    *,
    prompt: str,
    conditions: list[PoseControlledCondition],
    generator: torch.Generator,
    ref_counts_by_obj: list[int],
    pairwise_target_condition_images_by_obj: torch.Tensor,
    pairwise_multi_owner_token_weights_by_obj: torch.Tensor,
    target_condition_image=None,
    model_pos_embed=None,
    condition_scale: int = 32,
    height: int = 512,
    width: int = 512,
    num_inference_steps: int = 28,
    guidance_scale: float = 3.5,
) -> FluxPipelineOutput:
    """Sample a scene. Supply the target context first, then grouped references."""
    if not ref_counts_by_obj or min(ref_counts_by_obj) < 1:
        raise ValueError("Each subject needs at least one reference.")
    if len(conditions) != 1 + sum(ref_counts_by_obj):
        raise ValueError("Provide the target context and one condition per reference.")
    if pairwise_target_condition_images_by_obj.shape != (
        len(ref_counts_by_obj),
        3,
        height,
        width,
    ):
        raise ValueError(
            "Supply a three-channel target coordinate map for each subject."
        )
    if num_inference_steps < 1:
        raise ValueError("The number of inference steps must be positive.")

    pipe = pipeline
    device = pipe._execution_device
    pipe.check_inputs(prompt, None, height, width, max_sequence_length=512)
    pipe._guidance_scale = guidance_scale
    pipe._joint_attention_kwargs = None
    text, pooled, text_ids = pipe.encode_prompt(prompt=prompt, device=device)
    model = pipe.transformer
    latents, image_ids = pipe.prepare_latents(
        1, model.config.in_channels // 4, height, width, text.dtype, device, generator
    )

    if model_pos_embed is None:
        model_pos_embed = FluxPosEmbed3D(theta=10000, axes_dim=[42, 42, 44])

    def encode_map(image):
        return coordinate_embedding(
            image, model_pos_embed, condition_scale, device, text.dtype
        )

    if target_condition_image is None:
        target_condition_image = conditions[0].condition_3d_map
    coordinates = [encode_map(target_condition_image)]
    tokens, ids = [], [text_ids, image_ids]
    adapters = [None, None]
    for condition in conditions:
        features, position_ids = condition.encode(pipe)
        tokens.append(features)
        ids.append(position_ids)
        adapters.append(condition.adapter_setting)
        coordinates.append(encode_map(condition.condition_3d_map))

    objects = [encode_map(image) for image in pairwise_target_condition_images_by_obj]
    positions = [model.pos_embed(index) for index in ids]
    routing = Routing(
        [index.shape[0] for index in ids],
        ref_counts_by_obj,
        pairwise_multi_owner_token_weights_by_obj.to(device=device, dtype=text.dtype),
    )

    config = pipe.scheduler.config
    shift = calculate_shift(
        latents.shape[1],
        config.base_image_seq_len,
        config.max_image_seq_len,
        config.base_shift,
        config.max_shift,
    )
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    timesteps, _ = retrieve_timesteps(
        pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=shift
    )
    pipe._num_timesteps = len(timesteps)

    # Context and reference branches stay at zero noise throughout sampling.
    zero = torch.zeros(1, device=device)
    guidance = [torch.tensor([guidance_scale], device=device)] * 2
    guidance.extend([torch.ones(1, device=device)] * len(conditions))
    for t in pipe.progress_bar(timesteps):
        time = t.expand(1).to(latents.dtype) / 1000
        noise = _predict(
            model,
            text,
            [latents, *tokens],
            pooled,
            [time, time] + [zero] * len(conditions),
            guidance,
            adapters,
            positions,
            routing,
            coordinates,
            objects,
        )
        latents = pipe.scheduler.step(noise, t, latents)[0]

    latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
    latents = latents / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    decoded = pipe.vae.decode(latents, return_dict=False)[0]
    images = pipe.image_processor.postprocess(decoded, output_type="pil")
    pipe.maybe_free_model_hooks()
    return FluxPipelineOutput(images=images)
