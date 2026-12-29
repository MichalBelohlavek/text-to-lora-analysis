"""T2LGenerator -- description -> every intermediate of the chain, cached.

Loading: ALWAYS via t2l_analysis.loading.load_checkpoint -- the one loader. It owns the
attention-implementation override and returns bundle.meta, which MUST be merged into
every cache key so artifacts from different kernels never mix.

Upstream chain to REUSE, never reimplement (paths verified 2026-08-13):

    bundle = load_checkpoint(cfg, device)   # wraps hyper_modulator.load_hypermod_checkpoint
    from hyper_llm_modulator.utils.utils import embed_texts   # CLS pool, then
        # L2-normalize * sqrt(1024) -- load-bearing, do not re-embed by hand
    task_emb = embed_texts([desc], bundle.emb_model, bundle.emb_tokenizer,
                           bundle.task_desc_format_fn, bundle.pooling_fn, device)
    encoded = bundle.hypermod.task_encoder(task_emb)["encoded_task_emb"]
        # dim = latent_size // 2: 64 (mistral ckpt) / 256 (gemma, llama).
        # READ from bundle.args, never assume.
    lora_sd = bundle.hypermod.gen_lora(layer_indices, encoded)  # asserts batch 1 -> loop descs
        # layer_indices = torch.arange(n_layers) as in scripts/generate_lora.py

State dict <-> per-slot tensors: REUSE upstream lora_formatting.py --
lora_state_dict_to_tensor_dict (:109) turns gen_lora output into per-module/per-layer
A,B stacks, lora_tensor_dict_to_state_dict (:138) is the audited inverse for the
code_to_adapters -> save path. Do NOT hand-parse state-dict key names.

Hypernet hidden activations: forward hooks on hypermod.mixer / mlp1 / mlp2 / mlp3
(concat happens at hyper_modulator.py:~597). _hypernet_forward runs once per target
module, so each hook fires len(target_modules) times per gen_lora call, in the order
gen_lora iterates hypermod.target_modules -- that order is what names the captures.

Caching: cache.save_tensors takes FLAT {str: Tensor} -- '/'-join nested names
(e.g. "adapters/12/q_proj/A") -- and every cache key must include bundle.meta.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch

from . import cache
from .config import Config, vendor_cwd
from .loading import load_checkpoint

HIDDEN_MODULES = ("mixer", "mlp1", "mlp2", "mlp3")


def generation_key(meta: dict, **fields) -> dict:
    """Cache key for anything the hypernetwork produced: run metadata + what was asked."""
    return {**meta, **fields}


def _parse_layer(key: str) -> int:
    return int(key.split("layers.")[-1].split(".")[0])


def _check_complete(lora_sd: dict, target_modules, layer_indices) -> None:
    seen = set()
    for key in lora_sd:
        for module in target_modules:
            if module in key:
                side = "A" if "lora_A" in key else "B" if "lora_B" in key else None
                if side:
                    seen.add((_parse_layer(key), module, side))
    missing = [(l, m, s) for l in layer_indices for m in target_modules for s in ("A", "B")
               if (int(l), m, s) not in seen]
    if missing:
        raise ValueError(f"lora state dict is missing {len(missing)} slots, e.g. {missing[:4]}")


def state_dict_to_adapters(lora_sd: dict, target_modules, layer_indices, device="cpu") -> dict:
    """{(layer, module): (A [r, in], B [out, r])} via upstream lora_state_dict_to_tensor_dict."""
    from hyper_llm_modulator.utils.lora_formatting import lora_state_dict_to_tensor_dict

    layers = [int(l) for l in layer_indices]
    if layers != list(range(len(layers))):
        raise ValueError(
            f"upstream indexes its stacks by absolute layer index, so layer_indices must be "
            f"range(n_layers); got {layers[:4]}..."
        )
    _check_complete(lora_sd, target_modules, layers)
    td = lora_state_dict_to_tensor_dict(lora_sd, target_modules, layers, device)
    return {(l, m): (td["A"][m][l], td["B"][m][l]) for m in target_modules for l in layers}


def adapters_to_state_dict(adapters: dict, module_names, target_modules, layer_indices) -> dict:
    """Inverse of state_dict_to_adapters, via upstream lora_tensor_dict_to_state_dict."""
    from hyper_llm_modulator.utils.lora_formatting import lora_tensor_dict_to_state_dict

    layers = [int(l) for l in layer_indices]
    td = {
        side: {m: torch.stack([adapters[(l, m)][i] for l in layers]) for m in target_modules}
        for i, side in enumerate(("A", "B"))
    }
    return lora_tensor_dict_to_state_dict(td, module_names, target_modules, layers)


def flatten_intermediates(inter: dict) -> dict:
    """Nested intermediates -> the flat {name: Tensor} the safetensors cache takes."""
    flat = {"emb": inter["emb"], "code": inter["code"]}
    for name, tensor in inter.get("hidden", {}).items():
        flat[f"hidden/{name}"] = tensor
    for (layer, module), (A, B) in inter.get("adapters", {}).items():
        flat[f"adapters/{layer}/{module}/A"] = A
        flat[f"adapters/{layer}/{module}/B"] = B
    return flat


def unflatten_intermediates(flat: dict) -> dict:
    out = {"emb": flat["emb"], "code": flat["code"], "hidden": {}, "adapters": {}}
    pending: dict[tuple[int, str], dict] = {}
    for name, tensor in flat.items():
        if name.startswith("hidden/"):
            out["hidden"][name[len("hidden/"):]] = tensor
        elif name.startswith("adapters/"):
            _, layer, module, side = name.split("/")
            pending.setdefault((int(layer), module), {})[side] = tensor
    out["adapters"] = {slot: (sides["A"], sides["B"]) for slot, sides in pending.items()}
    return out


@contextmanager
def _hypernet_capture(hypermod, module_order: list[str]):
    """Record mixer/mlp1/mlp2/mlp3 outputs, named by the target module being generated."""
    calls: dict[str, list[torch.Tensor]] = {name: [] for name in HIDDEN_MODULES}
    handles = []

    def make_hook(name):
        def hook(module, args, output):
            calls[name].append(output.detach().to("cpu"))

        return hook

    for name in HIDDEN_MODULES:
        handles.append(getattr(hypermod, name).register_forward_hook(make_hook(name)))
    captured: dict[str, torch.Tensor] = {}
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()
    for name, outputs in calls.items():
        if len(outputs) != len(module_order):
            raise RuntimeError(
                f"hypernet hook on {name} fired {len(outputs)} times for {len(module_order)} "
                "target modules -- the upstream forward changed shape, re-read _hypernet_forward"
            )
        for module, tensor in zip(module_order, outputs):
            captured[f"{name}/{module}"] = tensor


class T2LGenerator:
    """Owns the loaded CheckpointBundle. One instance per profile."""

    def __init__(self, cfg: Config, device: str = "cuda"):
        from hyper_llm_modulator.utils import get_layers

        self.cfg = cfg
        self.device = device
        self.bundle = load_checkpoint(cfg, device)
        self.hypermod = self.bundle.hypermod
        # loading.pin_module_order already replaced peft's SET with a canonical list, so this
        # is the same order gen_lora iterates AND the same one indexing the trained layer-type
        # embedding -- hook captures, stacking and adapter keys all agree, run to run.
        self.target_modules = list(self.hypermod.target_modules)
        self.n_layers = len(get_layers(self.bundle.model))
        self.layer_indices = torch.arange(self.n_layers, dtype=torch.long, device=device)
        self.code_dim = self.bundle.args.hypernet_latent_size // 2
        self.meta = dict(self.bundle.meta)

    # -- chain -------------------------------------------------------------

    def embed(self, description: str) -> torch.Tensor:
        from hyper_llm_modulator.utils.utils import embed_texts

        with vendor_cwd(self.cfg), torch.no_grad():
            return embed_texts([description], self.bundle.emb_model, self.bundle.emb_tokenizer,
                               self.bundle.task_desc_format_fn, self.bundle.pooling_fn, self.device)

    def encode(self, task_emb: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            code = self.hypermod.task_encoder(task_emb)["encoded_task_emb"].detach()
        if code.shape[-1] != self.code_dim:
            raise RuntimeError(
                f"task code is {code.shape[-1]}D but args.hypernet_latent_size // 2 = {self.code_dim}"
            )
        return code

    def gen_state_dict(self, code: torch.Tensor, capture_hidden: bool = False):
        """gen_lora on a [1, code_dim] code. Returns (state_dict, hidden) with hidden {} unless asked."""
        code = code.reshape(1, -1).to(self.device)
        with vendor_cwd(self.cfg), torch.no_grad():
            if not capture_hidden:
                return self.hypermod.gen_lora(self.layer_indices, code), {}
            with _hypernet_capture(self.hypermod, self.target_modules) as hidden:
                lora_sd = self.hypermod.gen_lora(self.layer_indices, code)
        return lora_sd, hidden

    # -- public API --------------------------------------------------------

    def intermediates(self, description: str) -> dict:
        """All intermediates for one description, cache-through (cache.py, kind="gen",
        key includes bundle.meta).

        Returns {"emb": (1024,), "code": (latent//2,), "hidden": {name: tensor},
                 "adapters": {(layer, module): (A, B)}} -- adapters via upstream
        lora_state_dict_to_tensor_dict, see module docstring.
        """
        key = generation_key(self.meta, description=description, kind="intermediates")
        cached = cache.load_tensors(self.cfg, "gen", key)
        if cached is not None:
            return unflatten_intermediates(cached)
        emb = self.embed(description)
        code = self.encode(emb)
        lora_sd, hidden = self.gen_state_dict(code, capture_hidden=True)
        inter = {
            "emb": emb.reshape(-1).cpu(),
            "code": code.reshape(-1).cpu(),
            "hidden": hidden,
            "adapters": state_dict_to_adapters(lora_sd, self.target_modules, self.layer_indices),
        }
        cache.save_tensors(self.cfg, "gen", key, flatten_intermediates(inter))
        return inter

    def adapters(self, description: str) -> dict:
        return self.intermediates(description)["adapters"]

    def adapter_slot(self, description: str, slot) -> tuple:
        """One (layer, module) slot, read from the cache without deserializing the rest.

        A Level-0 sweep holds N descriptions x 52 slots; materialising every slot of every
        description at once is what stops it fitting in memory, so the slot-major passes
        read one slot at a time. Falls back to a full generate when nothing is cached yet.
        """
        layer, module = slot
        names = [f"adapters/{layer}/{module}/{side}" for side in ("A", "B")]
        key = generation_key(self.meta, description=description, kind="intermediates")
        cached = cache.load_tensors(self.cfg, "gen", key, names)
        if cached is not None:
            return cached[names[0]], cached[names[1]]
        return self.adapters(description)[slot]

    def code_to_adapters(self, code) -> dict:
        """Interventions entry: bypass text entirely, feed an edited task code to gen_lora."""
        code = torch.as_tensor(code)
        key = generation_key(self.meta, code=code.reshape(-1).cpu(), kind="code")
        cached = cache.load_tensors(self.cfg, "gen", key)
        if cached is not None:
            return unflatten_intermediates({**cached, "emb": torch.zeros(0), "code": code})["adapters"]
        lora_sd, _ = self.gen_state_dict(code)
        adapters = state_dict_to_adapters(lora_sd, self.target_modules, self.layer_indices)
        flat = flatten_intermediates({"emb": torch.zeros(0), "code": code.reshape(-1).cpu(),
                                      "hidden": {}, "adapters": adapters})
        cache.save_tensors(self.cfg, "gen", key, flat)
        return adapters

    def adapter_config(self):
        """The checkpoint's own peft config -- r/alpha/rslora, never hardcoded downstream."""
        return self.hypermod.peft_config

    def save_adapter_dir(self, description: str, out_dir) -> None:
        """Write a vLLM/peft-loadable adapter dir via upstream save_lora (gate 2/3 need it)."""
        emb = self.embed(description)
        code = self.encode(emb)
        lora_sd, _ = self.gen_state_dict(code)
        self._save_state_dict(lora_sd, out_dir)

    def save_adapters_dir(self, adapters: dict, out_dir) -> None:
        """Same, for an edited adapter dict (interventions -> vLLM eval)."""
        sd = adapters_to_state_dict(adapters, self.hypermod.module_names, self.target_modules,
                                    self.layer_indices)
        self._save_state_dict(sd, out_dir)

    def _save_state_dict(self, lora_sd: dict, out_dir) -> None:
        from hyper_llm_modulator.hyper_modulator import save_lora

        out_dir = Path(out_dir)
        with vendor_cwd(self.cfg):
            save_lora(lora_sd, self.hypermod.peft_config, str(out_dir))
            # upstream gen_and_save_lora also drops the base config next to the adapter --
            # vLLM's LoRARequest reads it.
            self.hypermod.model_config.save_pretrained(str(out_dir))
