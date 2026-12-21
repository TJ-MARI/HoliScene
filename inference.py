"""HoliScene inference for a prepared scene and a local FLUX.1-dev model."""

import argparse
from pathlib import Path

import torch

from src.inputs import read_scene


def load_pipeline(base, adapter, device):
    """Use an existing Diffusers checkpoint. This loader never downloads files."""
    from diffusers import FluxPipeline

    base = Path(base).expanduser()
    adapter = Path(adapter).expanduser()
    if not (base / "model_index.json").is_file():
        raise FileNotFoundError(
            "Expected a local FLUX.1-dev directory with model_index.json."
        )
    if adapter.suffix != ".safetensors" or not adapter.is_file():
        raise FileNotFoundError("Supply the local HoliScene .safetensors file.")
    if not torch.cuda.is_available():
        raise RuntimeError("HoliScene requires a CUDA device with bfloat16 support.")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bfloat16.")
    pipe = FluxPipeline.from_pretrained(
        str(base),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
    ).to(device)
    pipe.load_lora_weights(
        str(adapter.parent),
        weight_name=adapter.name,
        adapter_name="default",
        local_files_only=True,
        use_safetensors=True,
    )
    return pipe


def render(pipe, path, seed=42, *, steps=28, guidance=3.5):
    """Generate one 512 x 512 RGB image. Each source view needs a paired pose."""
    from src.pipeline import MultiObjPosecontrolledgenerate, PoseControlledCondition

    scene = read_scene(path) if not isinstance(path, dict) else path
    target = scene["target"]
    conditions = [PoseControlledCondition(target, "default", target, (0, 0))]
    for rgb, pose in scene["views"]:
        conditions.append(PoseControlledCondition(rgb, "default", pose, (0, -32)))

    # The VAE posterior and diffusion noise use separate random streams.
    torch.manual_seed(seed)
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    result = MultiObjPosecontrolledgenerate(
        pipe,
        prompt=scene["prompt"],
        conditions=conditions,
        generator=generator,
        ref_counts_by_obj=scene["counts"],
        pairwise_target_condition_images_by_obj=scene["maps"],
        pairwise_multi_owner_token_weights_by_obj=scene["weights"],
        num_inference_steps=steps,
        guidance_scale=guidance,
    )
    return result.images[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Scene JSON file")
    parser.add_argument("--base", type=Path, help="Local FLUX.1-dev directory")
    parser.add_argument("--adapter", type=Path, help="HoliScene safetensors")
    parser.add_argument("--output", type=Path, default=Path("output.png"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate input only, without loading weights",
    )
    args = parser.parse_args()
    try:
        scene = read_scene(args.input)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"Invalid scene ({error})")
    if args.check:
        print(
            f"Valid scene with {len(scene['counts'])} objects and {len(scene['views'])} views"
        )
        return
    if not args.base or not args.adapter:
        parser.error("Supply --base and --adapter to generate an image.")
    if args.steps < 1:
        parser.error("Choose a positive step count.")
    if not 0 <= args.seed < 2**63:
        parser.error("Choose a seed between 0 and 2**63 - 1.")
    if not 0 <= args.guidance < float("inf"):
        parser.error("Choose a finite, nonnegative guidance scale.")
    if args.output.suffix.lower() != ".png":
        parser.error("Choose a .png output path.")
    if args.output.exists():
        parser.error("Output already exists. Choose a new filename.")
    pipe = load_pipeline(args.base, args.adapter, args.device)
    image = render(pipe, scene, args.seed, steps=args.steps, guidance=args.guidance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        image.save(handle, format="PNG")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
