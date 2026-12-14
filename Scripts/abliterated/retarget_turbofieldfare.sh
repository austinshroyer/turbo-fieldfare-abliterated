#!/usr/bin/env bash
# Retarget a TurboFieldfare checkout to a different MLX 4-bit Gemma 4 26B-A4B repo.
#
# See docs/ABLITERATED_MODELS.md for the full walkthrough.
#
# Usage (from the repository root):
#   Scripts/abliterated/retarget_turbofieldfare.sh "$PWD" <hf-repo-id> <commit-sha> <local-mlx-model-dir>
#
# Example:
#   Scripts/abliterated/retarget_turbofieldfare.sh "$PWD" \
#       yourname/gemma-4-26b-a4b-it-abliterated-mlx-4bit \
#       3f2c...e9 ~/models/gemma4-26b-abliterated-mlx
#
# <commit-sha> is the full 40-char commit of your uploaded Hugging Face repo.
# <local-mlx-model-dir> is the folder mlx_vlm.convert wrote; its
# model.safetensors.index.json must be byte-identical to the uploaded one.
set -euo pipefail

if [ "$#" -ne 4 ]; then
  sed -n '2,15p' "$0"; exit 2
fi

TF_DIR="$1"; NEW_REPO="$2"; NEW_REV="$3"; MODEL_DIR="$4"

OLD_REPO="mlx-community/gemma-4-26b-a4b-it-4bit"
OLD_REV="0d77464eeb233a2da68ebf9d7dc4edaac7db956d"
OLD_SHA="bf198c9f5ea6462addca1966e5dd669c407537a876e82cf06db9084c5c850b13"

F1="$TF_DIR/Sources/TurboFieldfareRepack/Core/Remote/SupportedModelSource.swift"
F2="$TF_DIR/Sources/TurboFieldfareApp/Core/Installation/AppModelInstallDescriptor.swift"
INDEX="$MODEL_DIR/model.safetensors.index.json"
CONFIG="$MODEL_DIR/config.json"

for f in "$F1" "$F2" "$INDEX" "$CONFIG"; do
  [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
[[ "$NEW_REV" =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be a full 40-char hex sha" >&2; exit 1; }

# Sanity-check the converted model's quantization matches the stock recipe:
# 4-bit affine, group 64, with exactly 30 router.proj overrides at 8-bit.
python3 - "$CONFIG" <<'PY'
import json, sys
q = json.load(open(sys.argv[1])).get("quantization") or sys.exit("config.json has no quantization block")
base = (q.get("bits"), q.get("group_size"), q.get("mode", "affine"))
ov = {k: v for k, v in q.items() if isinstance(v, dict)}
routers = [k for k, v in ov.items() if k.endswith("router.proj") and v.get("bits") == 8 and v.get("group_size") == 64]
other = sorted(set(ov) - set(routers))
print(f"base={base}  router_8bit_overrides={len(routers)}  other_overrides={len(other)}")
if base != (4, 64, "affine") or len(routers) != 30 or other:
    sys.exit("quantization does not match the stock mlx-community recipe; re-run mlx_vlm.convert with -q --q-bits 4 --q-group-size 64")
PY

# shasum ships with macOS; sha256sum on Linux.
if command -v shasum >/dev/null; then NEW_SHA=$(shasum -a 256 "$INDEX" | cut -d' ' -f1)
else NEW_SHA=$(sha256sum "$INDEX" | cut -d' ' -f1); fi
echo "index sha256: $NEW_SHA"

for f in "$F1" "$F2"; do
  for old in "$OLD_REPO" "$OLD_REV" "$OLD_SHA"; do
    grep -qF "$old" "$f" || { echo "expected constant not found in $f: $old (already retargeted, or upstream changed)" >&2; exit 1; }
  done
  perl -pi -e "s|\Q$OLD_REPO\E|$NEW_REPO|g; s|\Q$OLD_REV\E|$NEW_REV|g; s|\Q$OLD_SHA\E|$NEW_SHA|g" "$f"
done
perl -pi -e 's|displayName = "Gemma 4 26B-A4B IT 4-bit"|displayName = "Gemma 4 26B-A4B IT 4-bit (abliterated)"|' "$F1"

echo "Retargeted. Changes:"
git -C "$TF_DIR" --no-pager diff --stat
