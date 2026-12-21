"""Read one scene with paired reference views and full, per-object pose maps."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


SIZE = 512
STRIDE = 16


def _image(root, name):
    if not isinstance(name, str) or not name:
        raise ValueError("Each image needs a relative filename.")
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Keep input images inside the scene directory.")
    with Image.open(path) as image:
        if image.size != (SIZE, SIZE) or image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"{name} must be a 512 x 512 RGB or RGBA image.")
        if image.mode == "RGBA":
            pixels = np.array(image)
            pixels[pixels[:, :, 3] == 0, :3] = 0
            return Image.fromarray(pixels[:, :, :3])
        return image.copy()


def _tokens(mask):
    n = SIZE // STRIDE
    return mask.reshape(n, STRIDE, n, STRIDE).any(axis=(1, 3)).ravel()


def read_scene(path):
    """Load a scene without access to the original target photograph."""
    path = Path(path).resolve()
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("A scene must be a JSON object.")
    objects = spec["objects"]
    order = spec["back_to_front"]
    if not isinstance(objects, list) or not objects:
        raise ValueError("Supply one or more objects.")
    if (
        not isinstance(order, list)
        or any(type(i) is not int for i in order)
        or sorted(order) != list(range(len(objects)))
    ):
        raise ValueError("back_to_front must list each zero-based object index once.")
    if not isinstance(spec["prompt"], str) or not spec["prompt"].strip():
        raise ValueError("Supply a scene description.")
    views, counts, targets = [], [], []
    for index, obj in enumerate(objects):
        images = obj["views"]
        if not isinstance(images, list) or not 1 <= len(images) <= 4:
            raise ValueError(f"Object {index} needs one to four views.")
        for view in images:
            rgb = _image(path.parent, view["image"])
            pose = _image(path.parent, view["pose"])
            if not np.any(np.asarray(pose) > 1) or not rgb.getbbox():
                raise ValueError(f"Empty view for object {index}.")
            views.append((rgb, pose))
        counts.append(len(images))
        targets.append(np.asarray(_image(path.parent, obj["target"])))

    maps = np.stack(targets)
    masks = (maps > 1).any(axis=-1)
    owner = np.full((SIZE, SIZE), -1, dtype=np.int32)
    canvas = np.zeros_like(maps[0])
    for i in order:
        owner[masks[i]] = i
        canvas[masks[i]] = maps[i][masks[i]]
    visible = np.stack([_tokens(owner == i) for i in range(len(objects))])
    if not visible.any(axis=1).all():
        raise ValueError("An object has an empty or fully hidden target.")
    full = np.stack([_tokens(mask) for mask in masks])
    # Tokens covering overlapping cuboids carry each contributing object's pose.
    weights = np.where(full.sum(axis=0) > 1, full, visible)
    return dict(
        prompt=spec["prompt"],
        views=views,
        counts=counts,
        target=Image.fromarray(canvas),
        maps=torch.from_numpy(maps).permute(0, 3, 1, 2).contiguous().float() / 255,
        weights=torch.from_numpy(weights).float(),
    )
