"""Encode a cuboid coordinate map for the 24 attention heads of FLUX.1-dev."""

import torch
from diffusers.models.transformers.transformer_flux import (
    FluxPosEmbed as FluxPosEmbed3D,
)
from torchvision.transforms.functional import to_tensor

__all__ = ["FluxPosEmbed3D", "coordinate_embedding", "rotate_heads"]


def _pack_quadrants(grid):
    """Gather each token's four children in row-major order."""
    h, w, c = grid.shape
    return (
        grid.reshape(h // 2, 2, w // 2, 2, c)
        .permute(0, 2, 1, 3, 4)
        .reshape(h // 2, w // 2, c * 4)
    )


def coordinate_embedding(image, embed, scale, device, dtype):
    """Sample one center, four quadrants and sixteen subquadrants per token."""
    if not isinstance(image, torch.Tensor):
        image = to_tensor(image)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("A coordinate map must have shape [3, height, width].")
    coords = image.to(device=device, dtype=dtype).permute(1, 2, 0)
    levels = []
    for level, stride in enumerate((16, 8, 4)):
        offset = (stride - 1) // 2
        grid = coords[offset::stride, offset::stride]
        for _ in range(level):
            grid = _pack_quadrants(grid)
        ids = grid.reshape(-1, grid.shape[-1]) * scale
        levels.append([embed(triple) for triple in ids.split(3, dim=-1)])

    # Each quadrant gets six heads, ordered from coarse to fine.
    center, quadrants, children = levels
    heads = []
    for i in range(4):
        heads.extend((center[0], quadrants[i], *children[4 * i : 4 * i + 4]))
    return tuple(torch.cat(parts, dim=-1) for parts in zip(*heads))


def rotate_heads(x, frequencies):
    """Apply a different 3D rotary embedding to each head."""
    _, heads, length, dim = x.shape
    cos, sin = (
        part.view(length, heads, dim).transpose(0, 1).unsqueeze(0)
        for part in frequencies
    )
    real, imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    rotated = torch.stack((-imag, real), dim=-1).flatten(3)
    return (x.float() * cos + rotated.float() * sin).to(x.dtype)
