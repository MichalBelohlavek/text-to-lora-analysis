"""the hypernetwork's output head, split into what cannot depend on the description
and what must.

Levels 0-2 all report the same shape of answer -- a large constant plus a smaller
code-dependent perturbation -- and none of them says where the constant lives in theta.
This module answers that by exploiting an exact algebraic fact about the released SFT
checkpoints rather than by fitting anything.

Upstream builds the head as a single `nn.Linear(head_in_size, r*(d_in + d_out))` per target
module, with `head_use_bias=(training_task == "sft" and mt_lora_path is None)` and
`zero_init_head=(training_task == "sft")` (hyper_modulator.py:912-936). The bias is
initialised to the concatenated peft LoRA init -- bias-HyperInit, Beck et al. 2023
(hyper_modulator.py:534-541) -- so at step 0 the network emits exactly one adapter for every
description and every layer. The head output is then split [A-part, B-part] by
`split_shapes` and reshaped (hyper_modulator.py:684-696), and for SFT a per-(module, layer)
`AB_offset` is added. In `gemma_2b_t2l` that offset is numerically zero, so

    A(z, l, m) = A_bias(m) + reshape(W_A(m) h(z, l, m))
    B(z, l, m) = B_bias(m) + reshape(W_B(m) h(z, l, m))

holds to floating point, with h the head input -- which `T2LGenerator` already captures and
caches as `hidden/mlp3/<module>`. Nothing here needs a forward pass, a GPU, or the base
model: the split is a property of the weights and of tensors already on disk.

WHY THIS IS NOT A GAUGE VIOLATION. deltaw.py forbids statistics on A or B alone because the
map (A, B) -> ΔW has an r^2-dimensional fibre and the hypernetwork does not canonicalise it.
That argument bites when two adapters are COMPARED through their factors. It does not apply
to a decomposition defined by the architecture: the bias is a fixed tensor in the trained
checkpoint, not a coordinate choice, and every quantity this module exports is a DeltaW or a
Frobenius/Sigma inner product between DeltaWs. Factors are handed out by exactly one method,
`factors()`, for the reconstruction check that certifies the split -- the same escape-hatch
discipline `DeltaW.to_factors` uses.

The four-term decomposition is exact and its terms are NOT orthogonal:

    ΔW = s(B_b A_b) + s(B_b A_h) + s(B_h A_b) + s(B_h A_h)

so `||t_k||^2 / ||ΔW||^2` does not sum to one over k and must never be presented as a
partition. `projection_shares` computes `<t_k, ΔW> / ||ΔW||^2` instead, which does sum to one
exactly, from the same Gram that carries the norms and the cross terms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .deltaw import DeltaW, gram


def _as_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        import torch

        # numpy cannot read bf16 at all, and float() on a float64 tensor would round it down,
        # so route each dtype to the widest thing numpy can take from it. Same rule as
        # deltaw._as2d, kept local rather than imported so neither module owns the other.
        x = x.detach().cpu()
        x = x.to(torch.float32 if x.dtype == torch.bfloat16 else torch.float64)
        return np.asarray(x.numpy(), dtype=np.float64)
    return np.asarray(x, dtype=np.float64)


class HeadMap:
    """One target module's output head, as the exact affine map h -> (A, B).

    Construct through `from_checkpoint`, which reads the head weight and bias straight out of
    `hypermod.pt`. That deliberately does NOT go through `loading.load_checkpoint`: the one-loader
    rule exists so that anything running a model forward shares an attention implementation, and
    this reads two tensors and never builds a model. `verify_against` is what keeps the shortcut
    honest -- it reconstructs cached adapters through this map and reports the error.
    """

    __slots__ = ("module", "_W", "_b", "r", "d_in", "d_out", "scaling")

    def __init__(self, module: str, weight, bias, r: int, d_in: int, d_out: int,
                 scaling: float = 1.0):
        W = _as_numpy(weight)
        b = _as_numpy(bias)
        expected = r * (d_in + d_out)
        if W.ndim != 2 or W.shape[0] != expected:
            raise ValueError(
                f"head weight for {module} is {W.shape}, expected [{expected}, head_in] for "
                f"r={r}, d_in={d_in}, d_out={d_out}"
            )
        if b.shape != (expected,):
            raise ValueError(f"head bias for {module} is {b.shape}, expected ({expected},)")
        self.module = module
        self._W = W
        self._b = b
        self.r = int(r)
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.scaling = float(scaling)

    @classmethod
    def from_checkpoint(cls, checkpoint_dir, module: str, r: int, d_in: int, d_out: int,
                        scaling: float = 1.0) -> "HeadMap":
        import torch

        path = Path(checkpoint_dir)
        path = path if path.is_file() else path / "hypermod.pt"
        # weights_only=True: this reads a plain state dict and never needs to unpickle a class.
        state = torch.load(path, map_location="cpu", weights_only=True)
        offset_keys = [f"AB_offset.{side}.{module}" for side in ("A", "B")]
        for key in offset_keys:
            if key in state and float(state[key].abs().max()) != 0.0:
                raise ValueError(
                    f"{key} is non-zero in {path}, so A and B carry a per-layer additive term "
                    "this decomposition does not model -- extend HeadMap before using it here"
                )
        return cls(module, state[f"heads.{module}.weight"], state[f"heads.{module}.bias"],
                   r, d_in, d_out, scaling)

    @property
    def head_in(self) -> int:
        return self._W.shape[1]

    @property
    def split(self) -> tuple[int, int]:
        """`split_shapes` for this module: (r*d_in, r*d_out), A-part first."""
        return (self.r * self.d_in, self.r * self.d_out)

    # -- the split ---------------------------------------------------------

    def _unflatten(self, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Upstream's own reshape: A is [r, d_in] row-major, B is [r, d_out] then transposed."""
        n_a, _ = self.split
        A = flat[..., :n_a].reshape(*flat.shape[:-1], self.r, self.d_in)
        B = flat[..., n_a:].reshape(*flat.shape[:-1], self.r, self.d_out)
        return A, np.swapaxes(B, -1, -2)

    def factors(self, h=None) -> tuple[np.ndarray, np.ndarray]:
        """ESCAPE HATCH, exactly as DeltaW.to_factors is: (A, B) at head input `h`, or the
        bias-only factors when `h` is None. For reconstruction checks and for building a
        DeltaW -- never for a statistic, which belongs on the DeltaW."""
        if h is None:
            return self._unflatten(self._b)
        return self._unflatten(self._b + _as_numpy(h) @ self._W.T)

    def head_factors(self, h) -> tuple[np.ndarray, np.ndarray]:
        """The bias-free part, W h, split the same way. Same escape-hatch status."""
        return self._unflatten(_as_numpy(h) @ self._W.T)

    # -- ΔW objects --------------------------------------------------------

    def bias_delta(self) -> DeltaW:
        """s B_bias A_bias -- the same rank-r edit at every layer, for every description.

        This is the adapter the network emitted before training moved the head weights off
        zero, and the only term in the decomposition that is constant in BOTH arguments.
        """
        A, B = self.factors(None)
        return DeltaW(A, B, self.scaling)

    def delta_at(self, h) -> DeltaW:
        """The full emitted ΔW at head input `h`."""
        A, B = self.factors(h)
        return DeltaW(A, B, self.scaling)

    def terms(self, h) -> dict[str, DeltaW]:
        """The four exact terms of ΔW at head input `h`. See `head_terms`."""
        A, B = self.factors(h)
        A_b, B_b = self.factors(None)
        return head_terms(A, B, A_b, B_b, self.scaling)

    def perturbation_terms(self, h, h_mean) -> dict[str, DeltaW]:
        """ΔW(h) minus the edit at `h_mean`, split by order in dh. See `deviation_terms`."""
        A, B = self.factors(h)
        A_c, B_c = self.factors(h_mean)
        return deviation_terms(A, B, A_c, B_c, self.scaling)

    def constant_delta(self, h_mean) -> DeltaW:
        """C = the adapter this head emits at the mean head input of a family of codes."""
        return self.delta_at(h_mean)

    # -- certification -----------------------------------------------------

    def verify_against(self, A_emitted, B_emitted, h) -> dict:
        """Reconstruct a cached (A, B) through this map and report the error.

        The whole module rests on the claim that the emitted factors ARE bias + W h. This is
        the measurement of that claim, and every driver runs it before it computes anything --
        a silently wrong split would produce a beautifully self-consistent decomposition of
        the wrong object.
        """
        A, B = self.factors(h)
        A_e, B_e = _as_numpy(A_emitted), _as_numpy(B_emitted)
        if A.shape != A_e.shape or B.shape != B_e.shape:
            raise ValueError(
                f"shape mismatch: reconstructed A {A.shape} B {B.shape} against emitted "
                f"A {A_e.shape} B {B_e.shape}"
            )
        out = {}
        for name, got, want in (("A", A, A_e), ("B", B, B_e)):
            scale = float(np.abs(want).max()) or 1.0
            err = float(np.abs(got - want).max())
            out[f"max_abs_{name}"] = err
            out[f"max_rel_{name}"] = err / scale
        out["max_rel"] = max(out["max_rel_A"], out["max_rel_B"])
        return out


def module_heads(checkpoint_dir, modules, r: int, d_in: int, d_out: dict, scaling: float) -> dict:
    """One HeadMap per target module. `d_out` is per module -- q and v differ (2048 vs 1024)."""
    return {m: HeadMap.from_checkpoint(checkpoint_dir, m, r, d_in, d_out[m], scaling)
            for m in modules}


# -- splitting emitted factors ----------------------------------------------
#
# These take the factors the hypernetwork actually emitted and split them by SUBTRACTION,
# which is exact in float64 given a float32 cache. Rebuilding the head-driven part as W h
# instead reproduces the cached factors only to ~1e-7 relative -- the floor deltaw.py warns
# about for differences of near-equal adapters -- and costs a [P, 2048] GEMM per adapter for
# the privilege. HeadMap.verify_against is where W earns its keep: once, as a premise check.
#
# GAUGE CARVE-OUT, and it is narrow. deltaw.py forbids factor-level statistics because the
# (A, B) -> ΔW fibre is r^2-dimensional and nothing canonicalises it. For THIS checkpoint the
# hypernetwork emits A and B as two slices of one nn.Linear output in a fixed layout, so rank
# index k of A and column k of B are the same architectural coordinate for every code and every
# layer -- a canonical frame, which is what makes a mean over codes of the FACTORS a meaningful
# object rather than a mean of arbitrary rotations. That licence is void across checkpoints,
# across training seeds, and after any re-factorisation: in particular DeltaW.truncate returns
# factors in the SVD frame, so `mean_adapter.safetensors` must be consumed as a ΔW and never
# mixed with these at factor level.


def head_terms(A, B, A_bias, B_bias, scaling: float) -> dict[str, DeltaW]:
    """ΔW split by which side of the head each factor came from.

    `bias_bias` is code- AND layer-independent -- the edit the network emitted before training
    moved the head weights off their zero init. `bias_head` and `head_bias` are linear in the
    head's output, `head_head` is the only quadratic one. They sum to ΔW exactly and are not
    mutually orthogonal, so read them through `projection_shares`.
    """
    A, B = _as_numpy(A), _as_numpy(B)
    A_b, B_b = _as_numpy(A_bias), _as_numpy(B_bias)
    A_h, B_h = A - A_b, B - B_b
    return {"bias_bias": DeltaW(A_b, B_b, scaling), "bias_head": DeltaW(A_h, B_b, scaling),
            "head_bias": DeltaW(A_b, B_h, scaling), "head_head": DeltaW(A_h, B_h, scaling)}


def deviation_terms(A, B, A_ref, B_ref, scaling: float) -> dict[str, DeltaW]:
    """ΔW minus the edit built from the reference factors, split by order in the deviation.

    With A = A_ref + dA and B = B_ref + dB,

        ΔW - s B_ref A_ref = s(B_ref dA) + s(dB A_ref) + s(dB dA)

    and only the last term is second order. Taking `A_ref`, `B_ref` as the code-mean factors
    makes the subtracted object the FACTOR-mean adapter, which is not the family mean -- the
    two differ by exactly the mean of the quadratic term, so `s B_ref A_ref` and
    `mean_z ΔW(z)` must be reported as separate objects and their gap measured rather than
    assumed small.
    """
    A, B = _as_numpy(A), _as_numpy(B)
    A_r, B_r = _as_numpy(A_ref), _as_numpy(B_ref)
    dA, dB = A - A_r, B - B_r
    return {"linear_in_A": DeltaW(dA, B_r, scaling), "linear_in_B": DeltaW(A_r, dB, scaling),
            "quadratic": DeltaW(dA, dB, scaling)}


# -- reading a decomposition honestly ---------------------------------------


def projection_shares(terms, total: DeltaW | None = None, sigma_factor=None) -> dict:
    """Shares of `total` carried by each term, from one Gram over the terms.

    With ΔW = sum_k t_k, the identity <t_k, ΔW> = sum_j <t_k, t_j> makes every share a row sum
    of the terms' own Gram, and sum_k <t_k, ΔW> = ||ΔW||^2 makes them sum to exactly one. That
    is the only decomposition of overlapping terms that is a partition of the total, which is
    why it is what this returns.

    Also returned, because they answer different questions and disagree when the terms overlap:
    `energy` is ||t_k||^2 / ||ΔW||^2, which sums to more than one when the terms are positively
    aligned and less when they cancel, and `cosines` is the pairwise term geometry that says
    which it is. Pass `sigma_factor` to compute all of it in the Sigma metric instead.
    """
    names = list(terms)
    G = gram([terms[n] for n in names], sigma_factor=sigma_factor)
    total_energy = float(G.sum()) if total is None else (
        total.sigma_inner(total, sigma_factor) if sigma_factor is not None
        else total.frobenius_inner(total))
    if total_energy <= 0:
        raise ValueError("the total edit has zero energy -- no share is defined")
    diag = np.sqrt(np.maximum(np.diag(G), 0.0))
    denom = np.outer(diag, diag)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.where(denom > 0, G / denom, np.nan)
    return {
        "names": names,
        "projection": {n: float(G[i].sum() / total_energy) for i, n in enumerate(names)},
        "energy": {n: float(G[i, i] / total_energy) for i, n in enumerate(names)},
        "gram": G,
        "cosines": cos,
        "total_energy": total_energy,
        # A closed decomposition has projection shares summing to 1. It will not when `total`
        # was supplied independently and does not equal the sum of the terms, which is exactly
        # the mistake worth catching.
        "closure": float(G.sum() / total_energy),
        # How much of the total lives in the cross terms rather than in any single term. It is
        # the exact amount by which the energy shares fail to be a partition, and it is what
        # decides whether share language is admissible at all: a cross budget comparable to the
        # smallest diagonal share being quoted means that share is not a property of its term.
        "cross_budget": float((G.sum() - np.trace(G)) / total_energy),
    }


def alignment(reference: DeltaW, target: DeltaW, sigma_factor=None) -> dict:
    """The inner-product half of `explained_by`, with no SVD anywhere.

    Exists because the exact family mean over N rank-r adapters has rank up to rN, so
    `explained_by` would spend four SVDs of a [d_out, rN] factor per call -- and, worse, the
    subspace quantities it computes are vacuous against a target of rank 1920 in 2048
    dimensions, where a random rank-8 reference already overlaps by r*k/d ~ 7.5 of a possible
    8. Subspace comparisons belong between objects of the SAME rank; magnitudes and directions
    are well defined whatever the ranks are, and that is what this returns.
    """
    inner = (reference.sigma_inner(target, sigma_factor) if sigma_factor is not None
             else reference.frobenius_inner(target))
    n_ref = (reference.sigma_norm(sigma_factor) if sigma_factor is not None
             else reference.frobenius_norm())
    n_tgt = (target.sigma_norm(sigma_factor) if sigma_factor is not None
             else target.frobenius_norm())
    if n_tgt == 0:
        raise ValueError("target has zero norm -- nothing to explain")
    return {"projection_share": float(inner / n_tgt**2),
            "cosine": float(inner / (n_ref * n_tgt)) if n_ref > 0 else float("nan"),
            "norm_ratio": float(n_ref / n_tgt),
            "reference_norm": float(n_ref), "target_norm": float(n_tgt)}


def explained_by(reference: DeltaW, target: DeltaW, sigma_factor=None) -> dict:
    """How much of `target` the single edit `reference` accounts for, three ways.

    Use only where `reference` and `target` have comparable rank -- see `alignment` for why.

    `projection_share` is <reference, target>/||target||^2 -- the coefficient of the term in
    the total, signed, and the one that composes additively across terms.
    `cosine` is the direction agreement, insensitive to magnitude.
    `subspace_energy` is ||P target||^2 / ||target||^2 with P onto col(reference) -- the
    fraction of the target that lives in the reference's DIRECTIONS regardless of how it
    combines them. It is an upper bound on what any rescaling of the reference could explain,
    and it needs a Haar null (nulls.subspace_overlap_null) before it means anything.
    """
    inner = (reference.sigma_inner(target, sigma_factor) if sigma_factor is not None
             else reference.frobenius_inner(target))
    n_ref = (reference.sigma_norm(sigma_factor) if sigma_factor is not None
             else reference.frobenius_norm())
    n_tgt = (target.sigma_norm(sigma_factor) if sigma_factor is not None
             else target.frobenius_norm())
    if n_tgt == 0:
        raise ValueError("target has zero norm -- nothing to explain")
    projected = target.project(reference.column_basis())
    n_proj = (projected.sigma_norm(sigma_factor) if sigma_factor is not None
              else projected.frobenius_norm())
    return {
        "projection_share": float(inner / n_tgt**2),
        "cosine": float(inner / (n_ref * n_tgt)) if n_ref > 0 else float("nan"),
        "subspace_energy": float(n_proj**2 / n_tgt**2),
        "rejected_energy": float(1.0 - n_proj**2 / n_tgt**2),
        "norm_ratio": float(n_ref / n_tgt),
        "subspace_overlap": reference.subspace_overlap(target),
        "reference_rank": reference.numerical_rank(),
        "target_rank": target.numerical_rank(),
    }
