"""Gate 2: generation parity. Validates the T2LGenerator workhorse.

Same description through (a) upstream scripts/generate_lora.py path and (b) our
T2LGenerator. Compare the full adapter state dicts: max abs diff < 1e-5 across every
(layer, module) slot. Also assert the task-code dim equals args latent_size // 2
(64 mistral / 256 gemma) -- the read-from-checkpoint rule, never hardcoded.

Arm (a) really is upstream's script, run in a subprocess through runpy. The only thing the
wrapper changes is the attention implementation, via the same t2l_analysis.loading override
every load in this repo goes through -- without it the script would demand flash-attn on
hardware that has none. The base model contributes shapes and module names to adapter
generation, never a kernel, so the override cannot move the numbers under comparison.

Runs on CPU, so it is the one gate the dev box can execute -- once the license-gated base
model is in the HF cache. Both arms load the base model (~5 GB bf16 for gemma) plus the gte
encoder, one after the other, never together.
"""

import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file

MAX_ABS_DIFF = 1e-5
DESCRIPTION = ("Answer the multiple-choice science question by selecting the letter of the "
               "correct choice.")

UPSTREAM_WRAPPER = """
import runpy, sys
from hyper_llm_modulator import hyper_modulator as hm
from t2l_analysis.loading import attn_override, pin_module_order

# Same pin the loader applies in-process: peft hands upstream a SET of target modules and
# upstream indexes the trained layer-type embedding by its iteration order, which Python
# randomises per process. Unpinned, these two arms would disagree about half the time for a
# reason that has nothing to do with the wrapper under test.
_orig_init = hm.HyperModulator.__init__


def _init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    pin_module_order(self, {order!r})


hm.HyperModulator.__init__ = _init
sys.argv = ["scripts/generate_lora.py", {ckpt!r}, {desc!r}]
with attn_override({impl!r}):
    runpy.run_path("scripts/generate_lora.py", run_name="__main__")
"""


def _run_upstream_generate(cfg) -> dict:
    import os

    import yaml

    env = dict(os.environ)
    if cfg.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    args = yaml.safe_load((cfg.profile.t2l_checkpoint / "args.yaml").read_text())
    script = UPSTREAM_WRAPPER.format(ckpt=str(cfg.profile.t2l_checkpoint), desc=DESCRIPTION,
                                     impl=cfg.attn_implementation,
                                     order=list(cfg.module_order or args["target_modules"]))
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(cfg.vendor), env=env,
                          capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        pytest.fail(f"upstream generate_lora.py failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
    saved = [line for line in proc.stdout.splitlines() if line.startswith("Saved lora to ")]
    if not saved:
        pytest.fail(f"could not find the adapter dir in upstream output:\n{proc.stdout[-2000:]}")
    return load_file(f"{saved[-1].split('Saved lora to ')[-1].strip()}/adapter_model.safetensors")


def test_generation_parity(requires_base_model, tmp_path):
    cfg = requires_base_model
    upstream_sd = _run_upstream_generate(cfg)

    from t2l_analysis.generator import T2LGenerator

    generator = T2LGenerator(cfg, device=cfg.device)
    assert generator.code_dim == generator.bundle.args.hypernet_latent_size // 2
    code = generator.encode(generator.embed(DESCRIPTION))
    assert code.shape[-1] == generator.code_dim

    generator.save_adapter_dir(DESCRIPTION, tmp_path / "ours")
    ours_sd = load_file(str(tmp_path / "ours" / "adapter_model.safetensors"))

    assert set(ours_sd) == set(upstream_sd), (
        f"slot names differ: only ours {sorted(set(ours_sd) - set(upstream_sd))[:3]}, "
        f"only upstream {sorted(set(upstream_sd) - set(ours_sd))[:3]}"
    )
    worst_key, worst = max(
        ((k, float((ours_sd[k].float() - upstream_sd[k].float()).abs().max())) for k in ours_sd),
        key=lambda kv: kv[1],
    )
    assert worst < MAX_ABS_DIFF, f"largest disagreement {worst:.2e} at {worst_key}"


def test_generated_adapters_match_the_saved_state_dict(requires_base_model, tmp_path):
    """The adapter dict experiments intervene on is the same object the eval path scores."""
    from t2l_analysis.generator import T2LGenerator, adapters_to_state_dict

    cfg = requires_base_model
    generator = T2LGenerator(cfg, device=cfg.device)
    adapters = generator.adapters(DESCRIPTION)
    generator.save_adapter_dir(DESCRIPTION, tmp_path / "saved")
    saved = load_file(str(tmp_path / "saved" / "adapter_model.safetensors"))
    rebuilt = adapters_to_state_dict(adapters, generator.hypermod.module_names,
                                     generator.target_modules, generator.layer_indices)
    assert set(rebuilt) == set(saved)
    for key in saved:
        assert torch.allclose(rebuilt[key].float(), saved[key].float(), atol=MAX_ABS_DIFF), key
