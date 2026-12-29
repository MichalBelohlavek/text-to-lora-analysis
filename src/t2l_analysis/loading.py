"""Mechanics: the ONE model/checkpoint loader. Owns the attention-implementation override
and stamps run metadata, so parity-gate arms and cached artifacts never mix kernels.

Upstream get_model force-sets attn_implementation="flash_attention_2" AFTER merging
caller kwargs (utils/model_loading.py), so a config-driven override has to intercept
from_pretrained itself. Every model load in this repo -- both arms of the parity gates
included -- must go through load_checkpoint(). Loading upstream any other way
reintroduces the mixed-kernel bug the review flagged.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from .config import Config, vendor_cwd


@dataclass
class CheckpointBundle:
    args: Any
    hypermod: Any
    model: Any
    tokenizer: Any
    emb_model: Any
    emb_tokenizer: Any
    task_desc_format_fn: Any
    pooling_fn: Any
    meta: dict  # merge into EVERY cache key ({"attn_implementation", "profile", "checkpoint"})


@contextmanager
def attn_override(impl: str) -> Iterator[None]:
    """Swap the forced "flash_attention_2" for `impl` in any from_pretrained call.
    Only rewrites calls that explicitly pass flash_attention_2, so the gte encoder
    load (which passes no attn kwarg) is untouched."""
    if impl == "flash_attention_2":
        yield
        return
    import transformers

    classes = [transformers.AutoModelForCausalLM, transformers.AutoModel]
    state = {c: ("from_pretrained" in c.__dict__, c.from_pretrained.__func__) for c in classes}

    def _wrap(orig):
        def from_pretrained(cls, *args, **kwargs):
            if kwargs.get("attn_implementation") == "flash_attention_2":
                kwargs["attn_implementation"] = impl
            return orig(cls, *args, **kwargs)

        return classmethod(from_pretrained)

    try:
        for c, (_, orig) in state.items():
            c.from_pretrained = _wrap(orig)
        yield
    finally:
        for c, (had_own, orig) in state.items():
            if had_own:
                c.from_pretrained = classmethod(orig)
            else:
                delattr(c, "from_pretrained")  # restore inheritance from the base class


def pin_module_order(hypermod, order: list[str]) -> list[str]:
    """Fix which trained layer-type embedding row each target module gets.

    peft stores target_modules as a SET (adapter_config.json's list is converted), and upstream
    builds `module_to_int = {m: i for i, m in enumerate(self.target_modules)}` from it
    (hyper_modulator.py:320), then indexes the trained `layer_type_encoder` embedding with it
    (:578). Python randomises set iteration order per process, so without this pin q_proj gets
    row 0 in one run and row 1 in the next -- generating different adapters from the same
    description, with nothing in the cache key to tell the two regimes apart.

    Which assignment the checkpoint was TRAINED with cannot be read off the weights: the two
    embedding rows are anonymous, and the heads are name-keyed so they give nothing away. This
    function makes the choice explicit and reproducible; gate 1 is what settles WHICH choice
    reproduces the published numbers (flip configs/default.yaml's module_order to test the
    other one).
    """
    order = list(order)
    if sorted(order) != sorted(set(hypermod.target_modules)) or len(set(order)) != len(order):
        raise ValueError(
            f"module order {order} does not match the checkpoint's target modules "
            f"{sorted(set(hypermod.target_modules))}"
        )
    hypermod.target_modules = order
    hypermod.module_to_int = {m: i for i, m in enumerate(order)}
    return order


def load_checkpoint(cfg: Config, device: str = "cuda") -> CheckpointBundle:
    impl = cfg.attn_implementation
    with vendor_cwd(cfg), attn_override(impl):
        from hyper_llm_modulator.hyper_modulator import load_hypermod_checkpoint

        out = load_hypermod_checkpoint(str(cfg.profile.t2l_checkpoint / "hypermod.pt"), device)
    args, hypermod = out[0], out[1]
    order = pin_module_order(hypermod, cfg.module_order or list(args.target_modules))
    return CheckpointBundle(
        *out,
        meta={
            "attn_implementation": impl,
            "profile": cfg.profile.name,
            "checkpoint": str(cfg.profile.t2l_checkpoint),
            "module_order": ",".join(order),
        },
    )
