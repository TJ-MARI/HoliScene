# HoliScene

[Project page](https://tj-mari.github.io/HoliScene-mainpage/) · [Model weights](https://huggingface.co/onegood/HoliScene) · [Dataset](https://huggingface.co/datasets/onegood/HoliScene-Data) · [Quick start](#quick-start)

HoliScene generates a 512 × 512 image from a text prompt, reference views and a target 3D pose for each object. You can place several objects in one scene, control which appears in front and keep visually similar objects distinct.

**[Oak chair and nightstand](examples/oak/case.json)**  

| References | Target poses | Generated image |
| --- | --- | --- |
| <img src="examples/oak/object0_view0.png" alt="Subject 1" width="120"><br><img src="examples/oak/object1_view0.png" alt="Subject 2" width="120"> | <img src="examples/oak/object0_target.png" alt="Target pose 1" width="120"><br><img src="examples/oak/object1_target.png" alt="Target pose 2" width="120"> | <img src="examples/oak/expected.png" alt="Generated scene 1" width="250"> |

Each reference image is paired with the target pose beside it. In the result, the white nightstand sits in front of the oak chair where the two objects overlap.

## Release checklist

- [x] [Interactive project page](https://tj-mari.github.io/HoliScene-mainpage/)
- [x] Inference code and [runnable example](examples/oak/case.json) in this repository
- [x] [HoliScene LoRA weights](https://huggingface.co/onegood/HoliScene) on Hugging Face
- [x] [HoliScene dataset](https://huggingface.co/datasets/onegood/HoliScene-Data) on Hugging Face
- [ ] Training code in a future release

**The bundled example works without the dataset.** You can check its inputs on CPU before downloading weights.

For each HoliScene download, sign in to Hugging Face, open the relevant link above and accept the research terms. Access is granted automatically. The base model has a separate access request.

## Quick start

### 1. Set up the environment

Use Linux and Python 3.12. Image generation requires a CUDA GPU with native BF16 support. We ran this example on one NVIDIA L40S with 48 GB of memory and PyTorch 2.9.0 for CUDA 12.8. GPU memory use increases with the number of reference views.

```bash
git clone https://github.com/TJ-MARI/HoliScene.git
cd HoliScene
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Check the example on CPU

```bash
python inference.py --check --input examples/oak/case.json
```

You should see `Valid scene with 2 objects and 2 views`. This checks the scene description and six input images without loading either model.

### 3. Prepare the weights

| Input | What to use |
| --- | --- |
| `--base` | The [FLUX.1 [dev]](https://huggingface.co/black-forest-labs/FLUX.1-dev) Diffusers directory with `model_index.json`, the scheduler, both text encoders and tokenizers, the transformer and VAE. |
| `--adapter` | The [HoliScene LoRA](https://huggingface.co/onegood/HoliScene) file `holiscene.safetensors`. |

Read the terms for both models and obtain access to each repository separately. If you have the files locally, skip the downloads and adjust the two paths in step 4. Otherwise, use the Hugging Face CLI installed with the dependencies.

```bash
hf auth login
hf download black-forest-labs/FLUX.1-dev \
  --include "model_index.json" "scheduler/*" "text_encoder/*" "text_encoder_2/*" \
            "tokenizer/*" "tokenizer_2/*" "transformer/*" "vae/*" "LICENSE.md" \
  --local-dir ../HoliScene-models/FLUX.1-dev
hf download onegood/HoliScene --local-dir ../HoliScene-models/HoliScene
(cd ../HoliScene-models/HoliScene && sha256sum -c SHA256SUMS)
```

The last command should print `holiscene.safetensors: OK`. If a download fails with HTTP 401, 403 or 404, check that the signed-in account can open that repository.

### 4. Generate the scene

Run from the directory containing `inference.py`. Inference loads the weights from local files.

```bash
BASE=../HoliScene-models/FLUX.1-dev
ADAPTER=../HoliScene-models/HoliScene/holiscene.safetensors
python inference.py --base "$BASE" --adapter "$ADAPTER" \
  --input examples/oak/case.json --seed 42 --output oak.png
```

Compare `oak.png` with the [reference result](examples/oak/expected.png). Small details may vary with the hardware and software environment. Use a fresh output path for each run to avoid overwriting an existing image.

| Option | Default | Use |
| --- | --- | --- |
| `--seed` | `42` | Change the sampled scene while keeping the inputs fixed. |
| `--steps` | `28` | Set the number of denoising steps. |
| `--guidance` | `3.5` | Set the guidance scale. |
| `--device` | `cuda:0` | Select a visible CUDA GPU. |
| `--output` | `output.png` | Choose a new PNG path. |

## Use your own objects

Copy [the example folder](examples/oak/) and edit `case.json`. Keep every image path relative to the JSON file and inside its directory.

| Field | Contents |
| --- | --- |
| `prompt` | A description of the setting, objects and their spatial relationships. |
| `objects` | An ordered list of subjects. Each has a `target` and `views`. |
| `target` | The complete projected cuboid for the desired pose, including parts covered by other subjects. |
| `views` | One to four reference views per subject. Each pairs an `image` with the cuboid `pose` from the same viewpoint. |
| `back_to_front` | Each zero-based object index exactly once, from farthest to nearest. Later entries appear in front. |

In the example, `[0, 1]` places the nightstand in front of the chair. If the check reports an empty or fully hidden target, inspect the target maps and their order. Each subject needs some visible target pixels after compositing.

Use 512 × 512 RGB or RGBA PNGs. Fully transparent pixels are cleared. The three color channels of a pose map encode local cuboid coordinates. Keep the original colors and a black background. A binary mask lacks these coordinates. When changing a reference viewpoint, update its pose map as well.

### Use a HoliScene dataset record

The [dataset](https://huggingface.co/datasets/onegood/HoliScene-Data) includes layout annotations, rendered reference views and pose-augmented images. The layout index inventories available annotations, including layouts without a usable reference pair. Only pose variants include scene images. The original scene photographs are omitted.

To fetch just the example and its terms after signing in and accepting the dataset agreement, run the following from the inference directory.

```bash
hf download onegood/HoliScene-Data --repo-type dataset --include "example/*" "3D-FUTURE.txt" "README.md" --local-dir ../HoliScene-data
```

For the full download, run `sha256sum --check SHA256SUMS` in the dataset root. Use `scenes.csv` and `assets.csv` to locate each record and view. Extract the required `.tar.xz` and `.tar` archives into the same directory, or read either format with Python's `tarfile.open(path, "r:*")`.

1. Start with the self-contained `example/` folder in the dataset. Open its JSON file under `records/` and select objects that have both an `asset` and a nonempty `cuboid_xywh`. Use each object's `cuboid` as its target.
2. Find the asset under `references/`. Pair `rgb.png` and `cuboid.png` from the same view as `image` and `pose`.
3. Keep the selected objects in their far-to-near order. Number them consecutively from zero for `back_to_front`. Write a prompt describing the objects you selected.
4. Follow [the example JSON](examples/oak/case.json) to create a `case.json` alongside the input directories. Run `python inference.py --check --input path/to/case.json` before generating an image.

## Credits and terms

**Code.** The inference code adapts [OminiControl](https://github.com/Yuanshi9815/OminiControl) and [Diffusers](https://github.com/huggingface/diffusers). See the [Apache 2.0 license](LICENSE) and [attribution notice](NOTICE). The example assets and weights have separate terms.

**Weights.** Obtain the base model from [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.1-dev) under its [FLUX.1 [dev] Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md). The [HoliScene adapter](https://huggingface.co/onegood/HoliScene) is provided for non-commercial scientific research. Read the accompanying `LICENSE.md`, `NOTICE` and `3D-FUTURE.txt`. The example output is AI-generated.

The furniture examples use rendered and cropped reference views and pose controls derived from [3D-FUTURE](https://tianchi.aliyun.com/specials/promotion/Dataset), provided by Taobao (China) Software Co., Ltd. Please credit [Fu et al., *3D-FUTURE: 3D Furniture Shape with TextURE*, IJCV 2021](https://doi.org/10.1007/s11263-021-01534-z).

**Scientific research only.** Before using these materials, read and comply with the [3D-FUTURE agreement](3D-FUTURE.txt) ([official text](https://terms.alicdn.com/legal-agreement/terms/suit_bu1_taobao/suit_bu1_taobao202004171629_62372.html)). The terms prohibit commercial use, providing services to third parties and distributing the original dataset. When sharing permitted derivatives, credit the source, keep the agreement and copyright notices, and require recipients to comply with the same terms.
