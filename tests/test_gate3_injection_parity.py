"""Gate 3: injection parity. Validates that intervention results transfer to the paper's
eval regime.

One generated adapter dir, scored two ways on the SAME fixed 300-example subsample:
(a) upstream vLLM path (eval_lora / run_eval.py), (b) our hf backend with peft injection.
Assert agreement within +-1.5 pts.

Cross-check arm: peft route vs upstream add_lora_hooks route -- logits on a handful of
inputs must match within float tolerance (this certifies the injection math itself,
independent of sampling).

Arm (a) needs vLLM on a GPU (a cluster node). The cross-check runs on CPU as soon as the gated base
model is available, and the same equality is already proven on a toy model in
tests/test_inject.py -- what this adds is the real module tree, real GQA shapes and bf16.
"""

import gc

import pytest
import torch

TOLERANCE_PTS = 1.5
DESCRIPTION = ("Decide whether the statement about the passage is true or false, and answer "
               "with a single word.")
PROBES = ["The Eiffel Tower is in Paris. True or false?",
          "Water boils at 300 degrees Celsius. True or false?"]
# The base model is bf16 (8 mantissa bits, relative quantum 2^-8), and the two routes add
# their delta at different points -- peft inside the module forward, upstream's hook on the
# module output -- so each rounds differently and the gap compounds over 26 layers. An
# absolute logit bound therefore measures accumulated rounding, not correctness: measured on
# gemma-2-2b the adapter moves logits by ~31 while the routes differ by ~0.3. So the
# correctness claim is certified per module against exact arithmetic (ROUTE_ULPS), and the
# end-to-end check is relative to the effect being tested (ROUTE_VS_EFFECT).
ROUTE_VS_EFFECT = 0.05     # route disagreement as a fraction of the adapter's own effect
ROUTE_ULPS = 2.0           # per-module distance from float64, in bf16 quanta
BF16_QUANTUM = 2.0**-8
PROBE_SLOTS = ((0, "q_proj"), (12, "v_proj"), (25, "q_proj"))


def test_injection_parity(requires_vllm, tmp_path):
    from t2l_analysis import evaluate, registry
    from t2l_analysis.generator import T2LGenerator

    cfg = requires_vllm
    task = registry.load_upstream_task(cfg, cfg.gates["benchmark"])
    spec = evaluate.eval_spec(cfg, task)

    generator = T2LGenerator(cfg, device=cfg.device)
    adapters = generator.adapters(DESCRIPTION)
    generator.save_adapter_dir(DESCRIPTION, tmp_path / "adapter")
    hf = evaluate.score_task(cfg, generator.bundle.model, generator.bundle.tokenizer, task,
                             adapters=adapters)
    del generator, adapters
    gc.collect()
    torch.cuda.empty_cache()

    vllm = evaluate.score_task_vllm(
        cfg, task, tmp_path / "adapter",
        ds_kwargs=evaluate.sliced_dataset_kwargs(spec, cfg.eval["subsample"]),
    )
    assert hf["n"] == vllm["n"], f"backends scored different row counts: {hf['n']} vs {vllm['n']}"
    delta = abs(hf["score"] - vllm["score"])
    assert delta <= TOLERANCE_PTS, (
        f"hf backend {hf['score']:.2f} vs upstream vLLM {vllm['score']:.2f} on {hf['n']} rows "
        f"of {task.name}: delta {delta:.2f} > {TOLERANCE_PTS} pts"
    )


def test_peft_vs_upstream_hooks_logits(requires_base_model):
    from t2l_analysis import inject
    from t2l_analysis.generator import T2LGenerator

    cfg = requires_base_model
    generator = T2LGenerator(cfg, device=cfg.device)
    model, tokenizer = generator.bundle.model, generator.bundle.tokenizer
    adapters = generator.adapters(DESCRIPTION)
    scaling = generator.hypermod.scaling
    assert scaling == pytest.approx(inject.lora_scaling(generator.adapter_config()))

    def run():
        # one probe at a time: add_lora_hooks assumes batch size 1
        return torch.stack([model(**tokenizer(p, return_tensors="pt").to(model.device))
                            .logits[0, -1].float().cpu() for p in PROBES])

    with torch.no_grad():
        base = run()
        with inject.injected(model, adapters, generator.adapter_config()):
            peft = run()
        with inject.hook_injected(model, adapters, scaling):
            hooks = run()

    assert torch.equal(peft.argmax(-1), hooks.argmax(-1)), (
        "the two injection routes predict different tokens"
    )
    effect = float((peft - base).abs().max())
    worst = float((peft - hooks).abs().max())
    assert worst < ROUTE_VS_EFFECT * effect, (
        f"routes disagree by {worst:.3f} logits, {worst / effect:.1%} of the adapter's own "
        f"effect ({effect:.3f}) -- above bf16 accumulation, so the two edits differ"
    )


def test_both_routes_apply_the_edit_exact_arithmetic_prescribes(requires_base_model):
    """The correctness claim, isolated from accumulated rounding.

    Each route's edited module output is compared against x W^T + scaling (x A^T) B^T
    computed in float64 on that module's own input. A wrong scaling, a transposed factor or
    a mis-assigned layer-type row is an order-1 error here; bf16 rounding is not.
    """
    from t2l_analysis import inject
    from t2l_analysis.generator import T2LGenerator

    cfg = requires_base_model
    generator = T2LGenerator(cfg, device=cfg.device)
    model, tokenizer = generator.bundle.model, generator.bundle.tokenizer
    adapters = generator.adapters(DESCRIPTION)
    modules = {slot: inject.lora_layers(model)[slot] for slot in PROBE_SLOTS}
    enc = tokenizer(PROBES[0], return_tensors="pt").to(model.device)

    def capture(ctx):
        """Hooks are registered INSIDE ctx so ours runs after upstream's and sees the edit."""
        seen, handles = {}, []
        with torch.no_grad():
            with ctx:
                for slot, mod in modules.items():
                    handles.append(mod.register_forward_hook(
                        lambda m, a, o, s=slot: seen.__setitem__(
                            s, (a[0].detach().double(),
                                (o[0] if isinstance(o, tuple) else o).detach().double()))))
                try:
                    model(**enc)
                finally:
                    for h in handles:
                        h.remove()
        return seen

    peft = capture(inject.injected(model, adapters, generator.adapter_config()))
    hooks = capture(inject.hook_injected(model, adapters, generator.hypermod.scaling))

    for slot, mod in modules.items():
        W = mod.base_layer.weight.double().T
        A, B = (t.double() for t in adapters[slot])
        for name, captured in (("peft", peft), ("hooks", hooks)):
            # Each route is judged against ITS OWN input: by layer 25 the two routes' inputs
            # already differ by accumulated rounding, and charging that to the injection math
            # would test the base model's determinism instead.
            x, out = captured[slot]
            reference = x @ W + generator.hypermod.scaling * ((x @ A.T) @ B.T)
            budget = float(reference.abs().max()) * BF16_QUANTUM * ROUTE_ULPS
            error = float((out - reference).abs().max())
            assert error < budget, (
                f"{name} route at {slot} is {error:.5f} from exact arithmetic, over the "
                f"{ROUTE_ULPS}-ulp bf16 budget of {budget:.5f} -- a real error, not rounding"
            )


def test_the_hooks_route_is_not_secretly_a_no_op(requires_base_model):
    """A cross-check that agreed because both routes did nothing would pass silently."""
    from t2l_analysis import inject
    from t2l_analysis.generator import T2LGenerator

    cfg = requires_base_model
    generator = T2LGenerator(cfg, device=cfg.device)
    model, tokenizer = generator.bundle.model, generator.bundle.tokenizer
    adapters = generator.adapters(DESCRIPTION)
    enc = tokenizer(PROBES[0], return_tensors="pt").to(model.device)
    with torch.no_grad():
        base = model(**enc).logits[0, -1].float().cpu()
        with inject.hook_injected(model, adapters, generator.hypermod.scaling):
            hooked = model(**enc).logits[0, -1].float().cpu()
    assert float((base - hooked).abs().max()) > 1.0
