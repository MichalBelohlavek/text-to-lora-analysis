"""Activation second moments for the data-induced metric, kept in factored form.

Weight-space distance systematically OVERSTATES functional disagreement, because ΔW only
ever reaches the model through its action on activations and input activations occupy a
strongly anisotropic cone -- any component of ΔW orthogonal to the span of typical
activations is invisible. The fix is to measure in the geometry the loss sees. For a linear
layer y = Wx,

    E_x ||ΔW x||^2 = tr(ΔW Sigma ΔW^T),   Sigma = E[x x^T]

so the Sigma-norm is not a stylistic preference: it is the first-order measure of how much a
weight perturbation changes the layer's function on the actual data distribution. The same
Sigma is the input-side Kronecker factor of the K-FAC approximation to the Fisher, which is
why it is also the right metric for anything touching curvature or EWC-style importance.

Sigma is returned FACTORED, as X with Sigma = X^T X / n. A dense Sigma for d_in = 2304 is
21 MB per layer in fp32 and worse-conditioned than the sample it came from; n ~ 500 rows
carry the same information at a twentieth of the size. deltaw.gram and DeltaW.sigma_inner
both take the factor directly.

Rank caveat, which must be reported with any number derived from it: estimated from n
samples, Sigma has rank at most n. When n < d_in the Sigma-inner-product is only a
SEMI-norm, and adapters differing inside the null space of the estimate are indistinguishable
under it. That is arguably correct -- those directions genuinely do not arise in data -- but
it means n belongs in the output, and stability under resampling is worth checking.
"""

from __future__ import annotations

import numpy as np
import torch


def _module_for(model, slot):
    from .inject import lora_layers

    layers = lora_layers(model)
    if slot not in layers:
        raise KeyError(f"slot {slot} is not adapted in this model")
    return layers[slot]


class _Reservoir:
    """Bounded uniform sample of a stream of activation rows (Algorithm R).

    Buffering every token first and subsampling afterwards is what makes this pass explode:
    64 prompts x 512 tokens x 2304 dims x 52 slots is ~16 GB in float32 before a single row
    is discarded. The reservoir holds n_rows from the outset and is still uniform over every
    token seen, so the estimate is the same and the memory is bounded by the output.
    """

    def __init__(self, n_rows: int, rng):
        self.n_rows = n_rows
        self.rng = rng
        self.seen = 0
        self.rows: np.ndarray | None = None

    def add(self, batch: np.ndarray) -> None:
        if self.rows is None:
            self.rows = np.empty((0, batch.shape[1]), dtype=np.float32)
        take = min(self.n_rows - self.rows.shape[0], batch.shape[0])
        if take > 0:
            self.rows = np.vstack([self.rows, batch[:take]])
            self.seen += take
        for row in batch[take:]:
            self.seen += 1
            j = int(self.rng.integers(0, self.seen))
            if j < self.n_rows:
                self.rows[j] = row


def collect_inputs(model, tokenizer, prompts, slots, n_rows: int = 512, seed: int = 1234,
                   max_length: int = 512, device=None) -> dict:
    """{slot: X [n, d_in]} -- token activations entering each adapted projection.

    Rows are token positions pooled across prompts and reservoir-sampled to n_rows, so the
    estimate is not bounded by how much of the stream fits in memory. The sample is uniform
    over TOKENS, not over prompts, so a long prompt contributes proportionally more rows --
    which is the correct weighting for Sigma = E[x x^T] over the activations the model
    actually processes, but does mean a single very long prompt can dominate a small sample.
    Prompts here are truncated to a common max_length, which bounds that.

    Runs with the adapter disabled: Sigma describes the distribution the BASE model presents
    to the layer, which is the distribution both a generated and an oracle adapter act on, and
    making it adapter-dependent would put a different geometry under each arm of a comparison.
    """
    modules = {slot: _module_for(model, slot) for slot in slots}
    rng = np.random.default_rng(seed)
    reservoirs = {slot: _Reservoir(n_rows, rng) for slot in slots}
    device = device or model.device

    def hook(module, args, slot=None):
        x = args[0].detach().reshape(-1, args[0].shape[-1]).float().cpu().numpy()
        reservoirs[slot].add(x)

    was_training = model.training
    model.eval()
    handles = [m.register_forward_pre_hook(
        lambda mod, args, slot=slot: hook(mod, args, slot=slot)) for slot, m in modules.items()]
    try:
        with torch.no_grad():
            disable = getattr(model, "disable_adapter", None)
            ctx = disable() if disable is not None else _null_context()
            with ctx:
                for prompt in prompts:
                    enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                                    max_length=max_length).to(device)
                    model(**enc)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    out = {}
    for slot, reservoir in reservoirs.items():
        if reservoir.rows is None or reservoir.rows.shape[0] == 0:
            raise RuntimeError(f"no activations captured for {slot} -- the hook never fired")
        out[slot] = reservoir.rows.astype(np.float64)
    return out


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def compress_factors(factors: dict) -> tuple[dict, dict]:
    """Replace each [n, d_in] factor by an exactly equivalent [min(n, d_in), d_in] one.

    Sigma = X^T X / n, and any Y with Y^T Y / n' = Sigma describes the same metric. The R of a
    QR of X is such a Y once rescaled by sqrt(n' / n), so when n > d_in the factor shrinks from
    4096 rows to 2304 with no approximation whatsoever -- same Sigma, same semi-norm null space,
    same everything a downstream inner product can see.

    Not cosmetic. Every Sigma-metric quantity contracts an adapter against this factor, for
    every adapter at every slot, so the row count is a
    direct multiplier on the dominant cost of the sweep.
    """
    out, report = {}, {}
    for slot, X in factors.items():
        A = np.asarray(X, dtype=np.float64)
        n, d = A.shape
        if n <= d:
            out[slot] = A
            report[slot] = {"n_rows_in": n, "n_rows_out": n}
            continue
        out[slot] = np.linalg.qr(A, mode="r") * np.sqrt(d / n)
        report[slot] = {"n_rows_in": n, "n_rows_out": d}
    return out, report


def sigma_rank_report(factors: dict) -> list[dict]:
    """Per slot: how many rows the estimate rests on, and whether it is a norm or a semi-norm."""
    rows = []
    for slot, X in sorted(factors.items(), key=str):
        layer, module = slot
        rows.append({"layer": layer, "module": module, "n_rows": int(X.shape[0]),
                     "d_in": int(X.shape[1]),
                     "semi_norm": bool(X.shape[0] < X.shape[1]),
                     "effective_rank": float(np.linalg.matrix_rank(X))})
    return rows
