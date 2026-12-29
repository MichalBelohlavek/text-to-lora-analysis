"""apply an arbitrary (possibly modified) adapter dict to the base model.

Default route: peft (standard module tree -- capture.py hooks attach to it, and it matches
upstream webui usage: PeftModel + load_adapter + set_adapter, webui/app.py).
Cross-check arm (gate 3): upstream's training-time route,
hyper_llm_modulator/hooks.py:add_lora_hooks(model, module_names, layer_indices, A, B,
scaling, input_dropout, training) driven as in sft_trainer.py:generate_and_hook_delta_w.

Scaling: upstream LoRA config is r=8, lora_alpha=16, use_rslora=true -- get the scaling
factor from the checkpoint's adapter_config.json, do not hardcode alpha/r. The model's own
per-layer scaling is checked against it: a PeftModel built from a different config would
otherwise apply the hypernetwork's weights at the wrong strength and nothing would flag it.

The model must already carry LoRA layers -- t2l_analysis.loading.load_checkpoint returns
exactly that (upstream builds PeftModel(model, peft_config)). Wrapping a bare model here
would hand back a different object than the caller holds and silently split the capture
hooks off the model being scored, so it is refused instead.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager


def lora_scaling(adapter_config) -> float:
    """alpha/r, times sqrt(r) under rslora -- upstream's own formula, not a copy of it."""
    from hyper_llm_modulator.utils import compute_scaling_factor

    return compute_scaling_factor(adapter_config)


def lora_layers(model) -> dict:
    """{(layer, module): peft LoraLayer} for every adapted module in the model."""
    out = {}
    for name, module in model.named_modules():
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        if "layers." not in name:
            continue
        out[(int(name.split("layers.")[-1].split(".")[0]), name.split(".")[-1])] = module
    return out


def _active(module) -> str:
    names = list(module.lora_A.keys())
    if len(names) != 1:
        raise ValueError(f"expected exactly one adapter on {module}, found {names}")
    return names[0]


def apply_adapters(model, adapters: dict, adapter_config: dict):
    """Attach adapters {(layer, module): (A, B)} to the model. Returns a handle for removal.

    Every slot is resolved and validated BEFORE any weight is touched. A validate-as-you-go
    loop that raises halfway leaves the model carrying part of an adapter with no handle to
    undo it -- and the next `adapters=None` control would silently score that leftover.
    """
    layers = lora_layers(model)
    if not layers:
        raise TypeError(
            "model has no LoRA layers -- load it through t2l_analysis.loading.load_checkpoint, "
            "which returns upstream's PeftModel(model, peft_config)"
        )
    expected_scaling = lora_scaling(adapter_config)
    staged = []
    for slot, (A, B) in adapters.items():
        if slot not in layers:
            raise KeyError(f"slot {slot} is not adapted in this model (have {len(layers)} slots)")
        module = layers[slot]
        name = _active(module)
        if abs(module.scaling[name] - expected_scaling) > 1e-9:
            raise ValueError(
                f"scaling mismatch at {slot}: model applies {module.scaling[name]}, the given "
                f"adapter_config implies {expected_scaling} -- the adapter would be applied at "
                "the wrong strength"
            )
        target_A, target_B = module.lora_A[name].weight, module.lora_B[name].weight
        if A.shape != target_A.shape or B.shape != target_B.shape:
            raise ValueError(
                f"shape mismatch at {slot}: got A{tuple(A.shape)} B{tuple(B.shape)}, "
                f"model wants A{tuple(target_A.shape)} B{tuple(target_B.shape)}"
            )
        staged.append((slot, target_A, target_B, A, B))

    saved = {}
    for slot, target_A, target_B, A, B in staged:
        saved[slot] = (target_A.data.clone(), target_B.data.clone())
        target_A.data.copy_(A.to(target_A.dtype).to(target_A.device))
        target_B.data.copy_(B.to(target_B.dtype).to(target_B.device))
    if hasattr(model, "enable_adapter_layers"):
        model.enable_adapter_layers()
    return {"saved": saved, "layers": layers}


def remove_adapters(model, handle) -> None:
    """Restore the weights apply_adapters overwrote. Idempotent."""
    for slot, (A, B) in handle.get("saved", {}).items():
        module = handle["layers"][slot]
        name = _active(module)
        module.lora_A[name].weight.data.copy_(A)
        module.lora_B[name].weight.data.copy_(B)
    handle["saved"] = {}


@contextmanager
def injected(model, adapters: dict, adapter_config: dict):
    """with injected(model, ad, cfg): ... -- guarantees removal, the only route experiments use.

    Evaluation mode is forced for the duration: the checkpoint's config carries
    lora_dropout=0.05, which would make a "deterministic" hf-backend score random.
    """
    was_training = model.training
    handle = apply_adapters(model, adapters, adapter_config)
    model.eval()
    try:
        yield model
    finally:
        remove_adapters(model, handle)
        model.train(was_training)


@contextmanager
def hook_injected(model, adapters: dict, scaling: float, input_dropout: float = 0.0):
    """Cross-check arm: the same edit through upstream's training-time forward hooks.

    add_lora_hooks wants A [bs, in, r] and B [bs, r, out] -- the transposes
    sft_trainer.generate_and_hook_delta_w passes -- and adds its delta on top of whatever
    the module already returns, so any peft adapter on the model is disabled for the
    duration. Batch size is 1 here (one probe input at a time), as in gate 3.
    """
    from hyper_llm_modulator.hooks import add_lora_hooks, remove_hook_handles_

    handles = []
    with ExitStack() as stack:
        if hasattr(model, "disable_adapter"):
            stack.enter_context(model.disable_adapter())
        try:
            for (layer, module), (A, B) in adapters.items():
                handles += add_lora_hooks(
                    model,
                    [module],
                    [layer],
                    A.transpose(-1, -2).unsqueeze(0),  # [1, in_features, r]
                    B.transpose(-1, -2).unsqueeze(0),  # [1, r, out_features]
                    scaling,
                    input_dropout,
                    False,
                )
            yield model
        finally:
            remove_hook_handles_(handles)
