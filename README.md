# HoliScene

HoliScene generates a 512 × 512 scene from a text prompt, object references and a target pose for each object. It preserves the appearance of similar objects, places them in different poses and handles overlap within a single image.

**[Oak chair and nightstand](examples/oak/case.json)**  

| References | Target poses | Generated image |
| --- | --- | --- |
| <img src="examples/oak/object0_view0.png" alt="Subject 1" width="120"><br><img src="examples/oak/object1_view0.png" alt="Subject 2" width="120"> | <img src="examples/oak/object0_target.png" alt="Target pose 1" width="120"><br><img src="examples/oak/object1_target.png" alt="Target pose 2" width="120"> | <img src="examples/oak/expected.png" alt="Generated scene 1" width="250"> |

## Release checklist

- [x] Inference code and a [runnable example](examples/oak/case.json) included in this repository
- [ ] Pretrained HoliScene LoRA weights on Hugging Face
- [ ] HoliScene dataset on Hugging Face
- [ ] Training code in a future release

## Quick start

Run the commands below from the directory containing `inference.py`. The bundled example works without the full HoliScene dataset. You can check its inputs before downloading either model.

### 1. Install the dependencies

Use Linux and Python 3.12. For generation, use a CUDA GPU with native BF16 support. We ran the example on one NVIDIA L40S with 48 GB of memory and PyTorch 2.9.0 built for CUDA 12.8. Memory use grows with the total number of reference views.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Check the example

```bash
python inference.py --check --input examples/oak/case.json
```

The expected message is `Valid scene with 2 objects and 2 views`. This step reads the scene description and the six input PNGs. It runs on CPU without model weights.

### 3. Prepare the local weights

| Argument | What to provide |
| --- | --- |
| `--base` | A complete [FLUX.1 [dev]](https://huggingface.co/black-forest-labs/FLUX.1-dev) Diffusers directory, obtained under its own terms. It contains `model_index.json`, both text encoders and tokenizers, the scheduler, transformer and VAE. |
| `--adapter` | The separate HoliScene LoRA file, `holiscene.safetensors`. |

The script loads both models locally. Keep the base model's directory structure and safetensors files intact. To verify an adapter download, run `sha256sum -c SHA256SUMS` in the directory containing both files from the model repository.

### 4. Generate the scene

Set `BASE` and `ADAPTER` to your local paths.

```bash
BASE=/path/to/FLUX.1-dev
ADAPTER=/path/to/holiscene.safetensors
python inference.py --base "$BASE" --adapter "$ADAPTER" \
  --input examples/oak/case.json --seed 42 --output oak.png
```

Compare the new PNG with [the reference result](examples/oak/expected.png). The white nightstand should overlap the oak chair. Changing the hardware, software or random seed can affect fine details. The script creates the output directory if necessary and protects existing files. Choose a fresh filename for each run.

| Option | Default | Use |
| --- | --- | --- |
| `--seed` | `42` | Change the sampled scene while keeping the same inputs. |
| `--steps` | `28` | Set the number of denoising steps. |
| `--guidance` | `3.5` | Set the guidance scale. |
| `--device` | `cuda:0` | Select one visible CUDA GPU. |
| `--output` | `output.png` | Choose a new PNG path. |

## Use your own objects

Copy [the example folder](examples/oak/) and edit `case.json`. Keep all image paths relative to that JSON file and inside its folder.

| Field | Contents |
| --- | --- |
| `prompt` | A description of the setting, objects and their spatial relationships. |
| `objects` | An ordered list of subjects. Each has a `target` and `views`. |
| `target` | A complete projected cuboid in the desired pose, including any parts covered by other subjects. |
| `views` | One to four reference views per subject. Each pairs an `image` with its same-view cuboid `pose`. |
| `back_to_front` | Each zero-based object index exactly once, from farthest to nearest. Later entries are drawn in front. |

In the bundled example, `[0, 1]` puts the nightstand in front of the chair where their projections overlap. Each object must retain some visible target pixels after compositing. If a target is empty or fully hidden, check the ordering and projections before running generation.

Use 512 × 512 RGB or RGBA PNGs. Transparent pixels are cleared. The three color channels of a pose map encode local cuboid coordinates. Preserve these colors and use a black background. A binary mask lacks the coordinates required for pose control. If you change a reference viewpoint, update its pose map as well.

### Use a HoliScene dataset record

1. Select an object with a nonempty `cuboid_xywh` and a matching `asset`. Use its `cuboid` as the target.
2. Pair `rgb.png` and `cuboid.png` from the same reference view as `image` and `pose`. Repeat for each selected object.
3. Keep the selected objects in the record's far-to-near order. Use consecutive indices for `back_to_front` and a prompt describing the selected objects.
4. Put the controls, references and your `case.json` in a common folder. Run `--check` on this file first. The original scene photograph is optional and is never read by the inference script.

## Credits and terms

The inference code adapts [OminiControl](https://github.com/Yuanshi9815/OminiControl) and [Diffusers](https://github.com/huggingface/diffusers). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code attribution. The code license covers neither the example assets nor the model weights. The model is subject to the [FLUX.1 [dev] Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md) and the terms accompanying the HoliScene adapter. The example output is AI-generated.

The furniture examples use rendered and cropped reference views and pose controls derived from [3D-FUTURE](https://tianchi.aliyun.com/specials/promotion/Dataset), provided by Taobao (China) Software Co., Ltd. Please credit [Fu et al., *3D-FUTURE: 3D Furniture Shape with TextURE*, IJCV 2021](https://doi.org/10.1007/s11263-021-01534-z).

**Scientific research only.** Before using these materials, read and comply with the [3D-FUTURE agreement](3D-FUTURE.txt) ([official text](https://terms.alicdn.com/legal-agreement/terms/suit_bu1_taobao/suit_bu1_taobao202004171629_62372.html)). The terms prohibit commercial use, providing services to third parties and distributing the original dataset. When sharing permitted derivatives, credit the source, keep the agreement and copyright notices, and require recipients to comply with the same terms.
