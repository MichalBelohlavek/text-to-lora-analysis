#!/usr/bin/env bash
# One venv for upstream + analysis. Upstream pins win -- install order matters.
# NOT run automatically. The flash-attn wheel must match GPU/CUDA AND the resolved torch:
# text-to-lora pulls torch 2.4.0 via vllm==0.5.4 (upstream uv.lock), so the torch2.3
# wheel from the upstream README would be an ABI mismatch -- matched automatically below.
set -euo pipefail
cd "$(dirname "$0")/.."

uv venv --python 3.10
uv pip install -e text-to-lora
# fishfarm is installed NON-editable on purpose. Editable would register a MetaPathFinder
# that setuptools APPENDS to sys.meta_path -- i.e. after PathFinder -- while text-to-lora's own
# editable install puts `text-to-lora/src` directly on sys.path. `src/fishfarm/` is the fishfarm
# PROJECT root (no __init__.py), so PathFinder resolves `import fishfarm` to that namespace
# directory and shadows the real package one level down. The symptom is a bare
# `AttributeError: module 'fishfarm' has no attribute 'Message'` from upstream's vllm_eval,
# which is what gate 1 hit.
uv pip install text-to-lora/src/fishfarm

# Fresh resolution diverges from upstream's uv.lock on two points (2026-08 reality):
# outlines needs pyairports, whose real release is gone from PyPI (only a stub 0.0.1
# resolves, shipping no module) -- install the upstream-locked wheel by direct URL.
# And pyairports needs pkg_resources, removed from setuptools>=82 -- pin the locked one.
uv pip install \
  "pyairports @ https://files.pythonhosted.org/packages/6e/75/b424aebc9f2fc5db319d5df5fff62fa19254c8ef974c254588d48c480df2/pyairports-2.1.1-py3-none-any.whl" \
  "setuptools==80.3.1"

# flash-attn only runs on Ampere+ (SM80+): install the wheel there, skip below (the
# forced flash_attention_2 in upstream is overridden via attn_implementation in
# configs/default.yaml, consumed by t2l_analysis.loading).
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
if [ -n "$SM" ] && [ "$SM" -ge 80 ]; then
  TORCH_V=$(uv run python -c "import torch; print(torch.__version__.split('+')[0])")
  case "$TORCH_V" in
    2.3*) FA_TORCH=torch2.3 ;;
    2.4*) FA_TORCH=torch2.4 ;;
    *)
      echo "no prebuilt flash-attn 2.6.3 wheel for torch $TORCH_V -- pick one at" >&2
      echo "https://github.com/Dao-AILab/flash-attention/releases/tag/v2.6.3 or use attn_implementation: eager" >&2
      exit 1
      ;;
  esac
  uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123${FA_TORCH}cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
else
  echo "GPU compute capability ${SM:-none} < 80 -- skipping flash-attn wheel (attn_implementation: eager in configs/default.yaml covers it)"
fi

uv pip install -e ".[dev]"
