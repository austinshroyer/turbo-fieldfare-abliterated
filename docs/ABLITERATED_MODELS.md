# Running an abliterated Gemma 4 26B-A4B

This fork adds a way to run TurboFieldfare with an **abliterated** (refusal-removed) Gemma 4
26B-A4B checkpoint, still on an 8 GB Apple Silicon Mac. It doesn't change how
TurboFieldfare runs or how it stores models. It adds this guide and two helper scripts in
[`Scripts/abliterated/`](../Scripts/abliterated/).

No model weights are stored in this repository. You convert a public abliterated checkpoint
yourself, upload it to your own Hugging Face repo, and point your checkout at it.

> **Status:** the conversion, upload and retargeting steps have been run successfully on an
> 8 GB M1 Mac. The final build, install and inference with a retargeted checkpoint are
> still being verified. Please open an issue with your results.

## How it works

Upstream TurboFieldfare installs exactly one pinned checkpoint,
`mlx-community/gemma-4-26b-a4b-it-4bit`. Reading the source (upstream commit `f24e598`) shows
what a different checkpoint needs:

| Upstream behaviour | What it means for another checkpoint |
|---|---|
| The source is pinned by three constants (repo ID, commit, SHA-256 of `model.safetensors.index.json`) in `SupportedModelSource.swift` and `AppModelInstallDescriptor.swift` | These are the only code changes needed, and `retarget_turbofieldfare.sh` makes them. |
| The repacker accepts only **MLX-quantized** weights: `U32`-packed tensors with BF16 `.scales`/`.biases`, MLX tensor names (`language_model.model…`, `.experts.switch_glu.`) | A plain BF16 Hugging Face checkpoint must be converted with `mlx-vlm` first. |
| Stock quantization: 4-bit affine, group size 64, with the 30 `router.proj` layers at 8-bit | `mlx-vlm`'s built-in Gemma 4 rule produces exactly this. |
| Byte ranges are read from each file's safetensors header | Different file counts and names are fine. |
| Install hashes are recorded at install time, not compared with the stock model | An abliterated checkpoint passes the final verification. |
| The installer downloads only from Hugging Face over HTTP range requests | The converted model must be on Hugging Face (a private repo is fine). |
| Credentials come only from the `HF_TOKEN` environment variable | Export it before installing from a private repo. |

## Requirements

- An Apple Silicon Mac. M1 runs text only; image input needs an M2 or newer.
- **macOS 26** and **Swift 6.2+**. The Command Line Tools for Xcode 26 are enough.
- Python 3 with `pip install -U mlx-vlm huggingface_hub`
- A Hugging Face account with a **write** token
- **About 70 GB free disk space during conversion**: ~52 GB download, ~15 GB output, plus room for swap. The final install then needs about 16 GB.

Paste commands one at a time. In zsh, a pasted line starting with `#` is not treated as a
comment by default.

## 1. Download an abliterated checkpoint

The commands below use
[`huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated`](https://huggingface.co/huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated)
(Apache-2.0, BF16, ~51.6 GB). Any full, merged Gemma 4 26B-A4B instruction-tuned checkpoint
with the stock architecture should work the same way.

```bash
hf auth login
```
```bash
caffeinate -i hf download huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated
```

## 2. Convert to MLX 4-bit

```bash
mkdir -p ~/models
```
```bash
caffeinate -i mlx_vlm.convert --hf-path huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated -q --q-bits 4 --q-group-size 64 --mlx-path ~/models/gemma4-26b-abliterated-mlx 2>&1 | tee ~/models/convert.log
```

When it finishes, the folder should contain `model-00001…00003-of-00003.safetensors`
(~15 GB in total), `model.safetensors.index.json`, `config.json`, and the tokenizer and
processor files. If `model.safetensors.index.json` is missing, the conversion stopped
early, most often because the disk was full.

Check the quantization. It should print `4 64 affine 30`:

```bash
python3 -c "import json;q=json.load(open('$HOME/models/gemma4-26b-abliterated-mlx/config.json'))['quantization'];print(q.get('bits'),q.get('group_size'),q.get('mode'),sum(1 for k,v in q.items() if isinstance(v,dict) and k.endswith('router.proj') and v.get('bits')==8))"
```

Then free the download cache. Your saved login token is kept.

```bash
rm -rf ~/.cache/huggingface/hub
```

## 3. Upload to your own Hugging Face repo

Replace `USERNAME` with the name `hf auth whoami` prints:

```bash
hf upload USERNAME/gemma-4-26b-a4b-it-abliterated-mlx-4bit ~/models/gemma4-26b-abliterated-mlx . --private
```

If the upload might be interrupted, this resumable version is safer. Re-running it picks
up where it stopped:

```bash
python3 -c "import os;from huggingface_hub import HfApi;HfApi().upload_large_folder(repo_id='USERNAME/gemma-4-26b-a4b-it-abliterated-mlx-4bit',folder_path=os.path.expanduser('~/models/gemma4-26b-abliterated-mlx'),repo_type='model',private=True)"
```

Check that every file arrived at full size. This also prints the commit hash you'll need
in step 4:

```bash
python3 Scripts/abliterated/verify_upload.py ~/models/gemma4-26b-abliterated-mlx USERNAME/gemma-4-26b-a4b-it-abliterated-mlx-4bit
```

## 4. Retarget your checkout

From the repository root:

```bash
Scripts/abliterated/retarget_turbofieldfare.sh "$PWD" USERNAME/gemma-4-26b-a4b-it-abliterated-mlx-4bit COMMIT_HASH ~/models/gemma4-26b-abliterated-mlx
```

Success looks like this:

```
base=(4, 64, 'affine')  router_8bit_overrides=30  other_overrides=0
index sha256: <64 hex characters>
Retargeted. Changes:
 .../Core/Installation/AppModelInstallDescriptor.swift | 12 ++++++------
 .../Core/Remote/SupportedModelSource.swift            |  8 ++++----
```

The script refuses to run twice, and refuses a model whose quantization doesn't match the
stock recipe. Don't commit the two changed Swift files: they point at your own repo.

## 5. Build, install, verify, run

```bash
swift build -c release
```
```bash
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
```
```bash
swift run -c release TurboFieldfareRepack --output scratch/gemma4.gturbo --overwrite
```
```bash
swift run -c release TurboFieldfareRepack --verify-install --input-gturbo scratch/gemma4.gturbo
```
```bash
.build/release/TurboFieldfareMac
```

In the app, choose **Use Existing Model…**, select `scratch/gemma4.gturbo`, then
**Load Model**. Add `--resume` to the install command if it's interrupted. `HF_TOKEN` only
lasts for the current Terminal window. After the install is verified, you can delete
`~/models/gemma4-26b-abliterated-mlx`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `huggingface-cli: command not found` | Newer `huggingface_hub` versions use `hf` instead. |
| `zsh: number expected` | A pasted `# comment` line. Paste commands only. |
| The uploaded repo is ~5 GB instead of ~15 GB | The conversion stopped after the first file because the disk was full. Free ~70 GB and convert again. |
| `du` on `~/.cache/huggingface/hub/models--…` shows only ~140 KB | Newer `hf` keeps the files in a shared `hub/blobs` folder. Use `du -sh ~/.cache/huggingface/hub`. |
| `hf upload-large-folder` not found | Use the Python `upload_large_folder` command above. |
| `Apple Swift version 6.1` | Install Swift 6.2+: run `softwareupdate --list`, or reinstall the Command Line Tools on macOS 26. |
| `echo ${#HF_TOKEN}` prints a number far from ~37 | The token file may not hold a plain token. Test it with `HfApi(token=os.environ['HF_TOKEN']).model_info(...)`. If that fails, create a **Read** token and run `read -s HF_TOKEN && export HF_TOKEN`. |
| The install rejects a tensor name or dtype | The checkpoint differs from stock. Compare its `model.safetensors.index.json` tensor names with the stock repo, and see `Sources/TurboFieldfareRepack/Core/Planning/RepackPlanner.swift`. |

## Caveats

- Upstream reports 5.1–6.3 tok/s on an 8 GB M2 MacBook Air. Expect somewhat less on an M1.
- Abliterated models will comply with harmful requests. Don't expose one to other users
  without your own safeguards. The upstream server guidance about staying on loopback
  still applies.
- This approach depends on upstream internals. If upstream changes the pinned constants or
  the `.gturbo` format, the retarget script stops with an error instead of making partial
  edits.

## Credits

- [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) by Andrey Mikhaylov (Apache-2.0)
- [Gemma 4](https://ai.google.dev/gemma) by Google DeepMind (Apache-2.0)
- [Huihui-gemma-4-26B-A4B-it-abliterated](https://huggingface.co/huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated) by huihui-ai (Apache-2.0)
- [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) for the MLX conversion
