"""Gauge-safe ΔW -- the only sanctioned view of a generated adapter's weight edit.

ΔW = scaling * (B @ A) is invariant under B -> B M, A -> M^-1 A for any invertible M, so
the map (A, B) -> ΔW has an r^2-dimensional fibre. The hypernetwork emits A and B directly
and nothing in training canonicalises that gauge across descriptions, so two outputs can
have near-orthogonal factors and be the identical linear map. Any statistic computed on A
or B alone is therefore a statistic about an arbitrary coordinate choice. Hence: factors
are private, every public method is gauge-invariant, and to_factors() is the single
escape hatch -- for handing weights to an injector, never for measuring anything.

Nothing here materialises a d_out x d_in matrix. Every quantity reduces to r x r work:

    <B1 A1, B2 A2>_F      = tr((B1^T B2)(A2 A1^T))                     O(d r^2)
    (accurate to ~eps * ||ΔW1|| * ||ΔW2|| * r in ABSOLUTE terms, so norms of DIFFERENCES of
     near-identical adapters lose relative precision far sooner than the dense route does --
     below ~1e-7 relative separation the factored route is no longer meaningful)
    <B1 A1, B2 A2>_Sigma  = tr((B2^T B1)(A1 Sigma A2^T))               O(d r n) factored
    singular values       = SVD of R_B R_A^T from QRs of B and A^T     O(d r^2)
    column space          = orthonormalised B (valid when A has full row rank)

Scaling correctness (a silent multiplicative error otherwise): the checkpoint's LoRA
config is r=8, alpha=16, use_rslora=true, so the applied scale is alpha/r * sqrt(r) ~ 5.66,
not alpha/r = 2. Build through from_slot(..., scaling=inject.lora_scaling(peft_config)) and
never hardcode it. Upstream's gen_lora already undoes the reconstruction config's z-scoring
and delta_w_scaling internally (convert_to_raw_scale, recon checkpoints only), so its
output needs no further un-normalising -- but a raw head output would, which is why the
scale enters here once and only here.

Batched entry point: gram(), which turns N adapters for one (layer, module) slot into their
N x N Frobenius (or Sigma) inner-product matrix with two GEMMs. Every Level 0 statistic --
ICC, the mean-adapter control, reliability -- is a function of that matrix alone.
"""

from __future__ import annotations

import numpy as np


def _torch_float64(x):
    import torch

    return torch.float64 if x.dtype != torch.bfloat16 else torch.float32


def _as2d(x, what: str) -> np.ndarray:
    if hasattr(x, "detach"):
        # numpy cannot read bf16 at all, and the base model's weights are bf16. Go straight to
        # float64: routing through .float() would round a float64 tensor to fp32 on the way in.
        x = x.detach().cpu().to(_torch_float64(x))
    # copy=True on purpose. Without it a DeltaW aliases the caller's buffer, so a later in-place
    # edit silently changes an already-constructed adapter, and every DeltaW built by
    # stack_slot pins the whole [N, r, d] stack through its .base.
    a = np.array(x, dtype=np.float64, copy=True)
    if a.ndim != 2:
        raise ValueError(f"{what} must be 2-D, got shape {a.shape}")
    return a


def stable_rank_of(spectrum) -> float:
    s = np.asarray(spectrum, dtype=np.float64)
    return float((s**2).sum() / s[0] ** 2) if s.size and s[0] > 0 else float("nan")


def entropy_rank_of(spectrum) -> float:
    """exp(H(p)) with p_i = sigma_i / sum sigma_j (Roy & Vetterli 2007).

    Defined on SINGULAR values, not on eigenvalues. A Gram matrix hands back eigenvalues,
    which are the squares -- feed sqrt(lambda) or the number means something else and is
    systematically smaller.
    """
    s = np.asarray(spectrum, dtype=np.float64)
    total = s.sum()
    if total <= 0:
        return float("nan")
    p = s / total
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def participation_ratio_of(spectrum) -> float:
    s = np.asarray(spectrum, dtype=np.float64)
    num = (s**2).sum() ** 2
    den = (s**4).sum()
    return float(num / den) if den > 0 else float("nan")


def effective_ranks_of(spectrum) -> dict:
    """All three at once -- they disagree when the spectrum is one dominant direction plus
    a flat tail, and that disagreement is itself worth reporting."""
    return {"stable_rank": stable_rank_of(spectrum),
            "entropy_rank": entropy_rank_of(spectrum),
            "participation_ratio": participation_ratio_of(spectrum)}


class DeltaW:
    """The weight edit of one adapter slot, as ΔW = scaling * B @ A.

    Construct with A [r, d_in] and B [d_out, r] -- the orientation upstream's
    lora_state_dict_to_tensor_dict produces and peft's lora_A/lora_B weights expect.
    """

    __slots__ = ("_A", "_B", "_scaling")

    def __init__(self, A, B, scaling: float = 1.0):
        A = _as2d(A, "A")
        B = _as2d(B, "B")
        if A.shape[0] != B.shape[1]:
            raise ValueError(
                f"rank mismatch: A is [r={A.shape[0]}, in={A.shape[1]}] but B is "
                f"[out={B.shape[0]}, r={B.shape[1]}]"
            )
        self._A = A
        self._B = B
        self._scaling = float(scaling)

    @classmethod
    def from_slot(cls, slot_pair, scaling: float = 1.0) -> "DeltaW":
        A, B = slot_pair
        return cls(A, B, scaling)

    @property
    def shape(self) -> tuple[int, int]:
        return (self._B.shape[0], self._A.shape[1])

    @property
    def rank(self) -> int:
        """Nominal rank -- the number of factor columns, an upper bound on the true rank."""
        return self._A.shape[0]

    @property
    def scaling(self) -> float:
        return self._scaling

    def to_factors(self) -> tuple[np.ndarray, np.ndarray]:
        """ESCAPE HATCH: the raw (A, B) for an injector. Never measure anything with these
        -- they are gauge-dependent and comparing them across descriptions is meaningless."""
        return self._A, self._B

    # -- inner products ----------------------------------------------------

    def _scaled_B(self) -> np.ndarray:
        return self._B * self._scaling

    def frobenius_inner(self, other: "DeltaW") -> float:
        self._check_compatible(other)
        P = self._scaled_B().T @ other._scaled_B()      # [r1, r2]
        Q = other._A @ self._A.T                        # [r2, r1]
        return float((P * Q.T).sum())

    def frobenius_norm(self) -> float:
        return float(np.sqrt(max(self.frobenius_inner(self), 0.0)))

    def cosine(self, other: "DeltaW") -> float:
        na, nb = self.frobenius_norm(), other.frobenius_norm()
        if na == 0.0 or nb == 0.0:
            return float("nan")  # a zero edit has no direction; 0.0 would read as "unrelated"
        return self.frobenius_inner(other) / (na * nb)

    def sigma_inner(self, other: "DeltaW", sigma_factor) -> float:
        """<ΔW1, ΔW2>_Sigma with Sigma = X^T X / n, X = `sigma_factor` [n, d_in].

        This is the first-order measure of how differently the two edits act on real data:
        E_x ||ΔW x||^2 = tr(ΔW Sigma ΔW^T). Keep Sigma factored -- a dense 2304^2 fp32
        Sigma is 21 MB per layer, and n ~ 500 activations carry the same information.
        """
        self._check_compatible(other)
        X = _as2d(sigma_factor, "sigma_factor")
        if X.shape[1] != self.shape[1]:
            raise ValueError(
                f"sigma_factor has {X.shape[1]} input features but ΔW expects {self.shape[1]}"
            )
        n = X.shape[0]
        At = (self._A @ X.T) / np.sqrt(n)                # [r1, n]
        Bt = (other._A @ X.T) / np.sqrt(n)               # [r2, n]
        P = other._scaled_B().T @ self._scaled_B()       # [r2, r1]
        Q = At @ Bt.T                                    # [r1, r2]
        return float((P * Q.T).sum())

    def sigma_norm(self, sigma_factor) -> float:
        return float(np.sqrt(max(self.sigma_inner(self, sigma_factor), 0.0)))

    def in_metric(self, sigma_factor) -> "DeltaW":
        """The same edit re-expressed so that its FROBENIUS geometry is the Sigma geometry.

        With Sigma = Y^T Y (Y = sigma_factor / sqrt(n)), ΔW Y^T has Frobenius inner products
        equal to the original's Sigma inner products, because
        <ΔW_1 Y^T, ΔW_2 Y^T>_F = tr(ΔW_1 Y^T Y ΔW_2^T) = <ΔW_1, ΔW_2>_Sigma. Only the A
        factor moves (A -> A Y^T), so B, its column space and every subspace quantity are
        untouched -- the view changes how far apart two edits are, never where they act.

        The point is not economy of expression. Every statistic exists in both
        metrics, and computing the Sigma versions by threading a sigma_factor through each
        one separately would mean two implementations of every quantity. This way there is
        one implementation and two inputs, so the Frobenius and Sigma columns of a result
        table cannot drift apart. It is also what makes the pairwise work affordable: the
        d_in x n contraction happens once per adapter instead of once per PAIR.
        """
        Y = _as2d(sigma_factor, "sigma_factor")
        if Y.shape[1] != self.shape[1]:
            raise ValueError(
                f"sigma_factor has {Y.shape[1]} input features but ΔW expects {self.shape[1]}"
            )
        return DeltaW(self._A @ Y.T / np.sqrt(Y.shape[0]), self._B, self._scaling)

    def _check_compatible(self, other: "DeltaW") -> None:
        if self.shape != other.shape:
            raise ValueError(f"shape mismatch: {self.shape} vs {other.shape}")

    # -- spectrum ----------------------------------------------------------

    def singular_values(self) -> np.ndarray:
        """Exact singular values of ΔW, descending, without forming it.

        B = Q_B R_B and A^T = Q_A R_A give ΔW = Q_B (R_B R_A^T) Q_A^T; singular values are
        invariant under multiplication by matrices with orthonormal columns, so they are
        exactly those of the small middle factor.
        """
        R_B = np.linalg.qr(self._scaled_B(), mode="r")
        R_A = np.linalg.qr(self._A.T, mode="r")
        return np.linalg.svd(R_B @ R_A.T, compute_uv=False)

    def numerical_rank(self, tol: float | None = None) -> int:
        """Rank of B above a tolerance -- the true dimension of col(ΔW)."""
        S = np.linalg.svd(self._B, compute_uv=False)
        if S.size == 0:
            return 0
        if tol is None:
            tol = max(self._B.shape) * np.finfo(np.float64).eps * S[0]
        return int((S > tol).sum())

    def column_basis(self, tol: float | None = None) -> np.ndarray:
        """Orthonormal basis for col(ΔW), with exactly as many columns as B has rank.

        Reduced QR would always hand back r columns, and when B is column-rank-deficient the
        surplus ones are arbitrary Householder directions rather than anything belonging to
        col(ΔW) -- so they MOVE under the gauge B -> BM, A -> M^-1 A while ΔW stays
        bit-identical. That is precisely the failure the private-factor discipline exists to
        prevent, and it is not hypothetical: at rank 3 of a nominal 4 the reported subspace
        overlap swings by more than its own mean across gauges of the same adapter. An SVD
        basis truncated at the numerical rank is gauge-invariant by construction.
        """
        U, S, _ = np.linalg.svd(self._B, full_matrices=False)
        if S.size == 0:
            return U[:, :0]
        if tol is None:
            tol = max(self._B.shape) * np.finfo(np.float64).eps * S[0]
        return np.ascontiguousarray(U[:, : int((S > tol).sum())])

    def principal_angles(self, other: "DeltaW") -> np.ndarray:
        """Principal angles (radians, ascending) between the two column spaces."""
        self._check_compatible(other)
        s = np.linalg.svd(self.column_basis().T @ other.column_basis(), compute_uv=False)
        return np.arccos(np.clip(s, -1.0, 1.0))

    def subspace_overlap(self, other: "DeltaW") -> float:
        """sum_i cos^2(theta_i) = ||Q_a^T Q_b||_F^2, in [0, r].

        Ignores magnitudes entirely and asks only whether the two edits COULD act on the
        same directions, and nothing about how hard they push. Two adapters
        can span identical subspaces (overlap r) and still have Frobenius cosine near zero.
        Meaningless without a random-subspace null: see nulls.subspace_overlap_null, since
        two independent r-dimensional subspaces already overlap by about r^2/d.
        """
        self._check_compatible(other)
        return float(np.sum((self.column_basis().T @ other.column_basis()) ** 2))

    def project(self, basis) -> "DeltaW":
        """P ΔW as a DeltaW, with P projecting onto the span of `basis` [d_out, k].

        Kept factored the cheap way round: P ΔW = Q (Q^T B) A, so the returned adapter has
        Q itself as its B factor and (Q^T B) A as its A factor -- k r d_in work, no
        d_out x k product built. That keeps the projected object usable as an
        object (its Sigma-norm) rather than only as a Frobenius number.

        Gauge-safe in both arguments: col(ΔW) does not move under B -> BM, so neither does
        the projection, and the result is a genuine ΔW rather than a coordinate artefact.
        """
        Q = _as2d(basis, "basis")
        if Q.shape[0] != self.shape[0]:
            raise ValueError(f"basis is on {Q.shape[0]} rows but ΔW has {self.shape[0]} outputs")
        return DeltaW((Q.T @ self._scaled_B()) @ self._A, Q, 1.0)

    def reject(self, basis) -> "DeltaW":
        """(I - P) ΔW as a DeltaW, with P projecting onto the span of `basis` [d_out, k].

        The complement of project(), and NOT obtainable as `self - self.project(basis)`. That
        difference is the right linear map but the wrong FACTORISATION: it concatenates to
        A = [A ; (Q^T B) A], whose second block is a linear function of the first, so A loses
        row rank and col(BA) is no longer col(B). column_basis() documents that it is valid
        only when A has full row rank, so the concatenated form would report a 2r-dimensional
        column space for a map of rank r. Here the rejection is folded into B instead --
        B' = (I - Q Q^T) B -- which keeps A untouched and the rank honest.

        This is what "the task-specific part" means as a SUBSPACE. Subtracting the family mean
        adapter removes the shared edit but leaves the shared DIRECTIONS: col(ΔW - mean) is
        generically col(ΔW) + col(mean), so every mean-removed adapter still contains the
        mean's r directions and every pair of them shares those r for free. Rejecting the mean's
        subspace instead returns a rank-r edit orthogonal to it, which is directly comparable
        to the uncentered adapter -- same rank, same random-subspace null.
        """
        Q = _as2d(basis, "basis")
        if Q.shape[0] != self.shape[0]:
            raise ValueError(f"basis is on {Q.shape[0]} rows but ΔW has {self.shape[0]} outputs")
        B = self._scaled_B()
        return DeltaW(self._A, B - Q @ (Q.T @ B), 1.0)

    def components(self) -> list["DeltaW"]:
        """The rank-1 SVD components sigma_k u_k v_k^T, each as its own DeltaW.

        A family of T rank-r adapters spans up to rT directions, so measuring how many it
        actually spans means working with those rT pieces rather than with T whole adapters
        -- a Gram over the adapters can never exceed dimension T and would put a ceiling of
        1/r on the sharing coefficient by construction.

        Gauge-safe, with one caveat worth stating: the SVD of ΔW is a property of ΔW, not of
        the factors, but individual components are only well defined where the singular
        values are distinct. Level 1 measured entropy rank 7.95 of 8 with stable rank ~5.3,
        so the spectrum is flat enough that near-ties are possible and any statement about a
        SPECIFIC component should be treated as unstable. Statements about the span of all r
        of them are not affected.
        """
        Q_B, R_B = np.linalg.qr(self._scaled_B())
        Q_A, R_A = np.linalg.qr(self._A.T)
        U, S, Vt = np.linalg.svd(R_B @ R_A.T)
        left = Q_B @ U                                   # [d_out, r]
        right = Vt @ Q_A.T                               # [r, d_in]
        return [DeltaW(right[k:k + 1], left[:, k:k + 1] * S[k], 1.0) for k in range(S.size)]

    def grassmann_distance(self, other: "DeltaW") -> float:
        """Geodesic distance between the two column spaces, (sum_i theta_i^2)^(1/2).

        The natural metric on the space of r-dimensional subspaces: invariant to any change
        of basis within each subspace and so gauge-safe without further care. Paired with a
        log-ratio of norms it factors "how far apart are these two adapters" into where each
        one acts and how hard it pushes, which can behave completely differently -- and a
        single distance conflating them cannot say which.
        """
        return float(np.sqrt((self.principal_angles(other) ** 2).sum()))

    def projected_norm(self, basis) -> float:
        """||P ΔW||_F with P projecting onto the span of `basis` [d_out, k], orthonormal.

        Stays factored: with C = basis^T B, ||C A||_F^2 = tr((C^T C)(A A^T)) and both factors
        are r x r. Used to ask whether the update lives in the well-travelled part of the
        base weight's spectrum (rescale) or writes into directions the base model barely
        uses (re-route).

        Deliberately not project().frobenius_norm(): this one is swept over k up to 512, and
        the projected adapter has rank k, so that route would form a k x k Gram per call
        instead of an r x r one. Same number, and 4000 times the work at the top of the sweep.
        """
        Q = _as2d(basis, "basis")
        if Q.shape[0] != self.shape[0]:
            raise ValueError(f"basis is on {Q.shape[0]} rows but ΔW has {self.shape[0]} outputs")
        C = Q.T @ self._scaled_B()
        return float(np.sqrt(max(float(np.trace((C.T @ C) @ (self._A @ self._A.T))), 0.0)))

    def stable_rank(self) -> float:
        return stable_rank_of(self.singular_values())

    def entropy_rank(self) -> float:
        return entropy_rank_of(self.singular_values())

    def participation_ratio(self) -> float:
        return participation_ratio_of(self.singular_values())

    def effective_ranks(self) -> dict:
        return effective_ranks_of(self.singular_values())

    # -- algebra -----------------------------------------------------------

    def __add__(self, other: "DeltaW") -> "DeltaW":
        """Exact sum, kept factored by concatenation: B1A1 + B2A2 = [B1 B2] @ [A1; A2].

        Rank adds. A mean over N rank-8 adapters is rank <= 8N, which is why it is not a
        legal LoRA adapter and must be applied as a factored (or dense) weight delta rather
        than loaded through peft at r=8.
        """
        self._check_compatible(other)
        return DeltaW(np.vstack([self._A, other._A]),
                      np.hstack([self._scaled_B(), other._scaled_B()]), 1.0)

    def __sub__(self, other: "DeltaW") -> "DeltaW":
        return self + (other * -1.0)

    def __mul__(self, factor: float) -> "DeltaW":
        return DeltaW(self._A, self._B, self._scaling * float(factor))

    __rmul__ = __mul__

    @classmethod
    def sum(cls, deltas) -> "DeltaW":
        """One concatenation rather than a fold of pairwise adds, which would copy O(N^2)."""
        deltas = list(deltas)
        if not deltas:
            raise ValueError("sum of no adapters is undefined")
        shape = deltas[0].shape
        for d in deltas:
            if d.shape != shape:
                raise ValueError(f"shape mismatch: {d.shape} vs {shape}")
        return DeltaW(np.vstack([d._A for d in deltas]),
                      np.hstack([d._scaled_B() for d in deltas]), 1.0)

    @classmethod
    def mean(cls, deltas) -> "DeltaW":
        deltas = list(deltas)
        if not deltas:
            raise ValueError("mean of no adapters is undefined")
        return cls.sum(deltas) * (1.0 / len(deltas))

    def truncate(self, k: int) -> tuple["DeltaW", float]:
        """Best rank-k approximation (Eckart-Young), plus the spectral energy it retains.

        The mean over N rank-r adapters has rank up to rN, so it is not a legal LoRA and
        cannot be loaded through peft at r=8. Truncating it back to r=8 gives an adapter
        that CAN be injected the ordinary way -- and the retained-energy number says how
        much of the constant adapter that route throws away, which has to be reported
        alongside any conclusion drawn from it.
        """
        if k < 1:
            raise ValueError(f"rank must be at least 1, got {k}")
        Q_B, R_B = np.linalg.qr(self._scaled_B())
        Q_A, R_A = np.linalg.qr(self._A.T)
        U, S, Vt = np.linalg.svd(R_B @ R_A.T)
        k = min(k, S.size)
        energy = float((S[:k] ** 2).sum() / (S**2).sum()) if S.sum() > 0 else float("nan")
        B = Q_B @ (U[:, :k] * S[:k])
        # ascontiguousarray, not cosmetics: this A is a transposed view, and safetensors
        # writes the raw buffer with the declared shape, so saving it would silently store the
        # transpose reinterpreted -- no error, wrong adapter.
        A = np.ascontiguousarray((Q_A @ Vt[:k].T).T)
        return DeltaW(A, B, 1.0), energy

    def __repr__(self) -> str:
        return f"DeltaW(shape={self.shape}, rank={self.rank}, scaling={self._scaling:.4f})"


# -- batched pairwise inner products ---------------------------------------


def gram(deltas, sigma_factor=None) -> np.ndarray:
    """N x N Frobenius (or Sigma) inner products for one slot, in two GEMMs.

    The naive loop is O(N^2) small matmuls; stacking the factors turns the whole thing into
    Bmat @ Bmat.T and Amat @ Amat.T followed by a block-sum, which is what makes an ICC over
    a few hundred adapters a laptop job. Blocks may have different ranks (sums of adapters
    do), so the reduction is by offset rather than reshape.
    """
    deltas = list(deltas)
    if not deltas:
        raise ValueError("gram of no adapters is undefined")
    shape = deltas[0].shape
    for d in deltas:
        if d.shape != shape:
            raise ValueError(f"gram needs one slot at a time: {d.shape} vs {shape}")

    if any(d.rank == 0 for d in deltas):
        # np.add.reduceat with two equal offsets returns the ROW at that offset instead of an
        # empty sum, so a rank-0 block would silently take its neighbour's inner products.
        raise ValueError("gram received a rank-0 block; drop empty adapters before calling")
    Bmat = np.vstack([d._scaled_B().T for d in deltas])       # [R, d_out]
    if sigma_factor is None:
        Amat = np.vstack([d._A for d in deltas])              # [R, d_in]
    else:
        X = _as2d(sigma_factor, "sigma_factor")
        if X.shape[1] != shape[1]:
            raise ValueError(
                f"sigma_factor has {X.shape[1]} input features but ΔW expects {shape[1]}"
            )
        Amat = np.vstack([d._A for d in deltas]) @ X.T / np.sqrt(X.shape[0])

    M = (Bmat @ Bmat.T) * (Amat @ Amat.T)
    starts = np.cumsum([0] + [d.rank for d in deltas[:-1]])
    rows = np.add.reduceat(M, starts, axis=0)
    return np.add.reduceat(rows, starts, axis=1)


def stack_slot(A_stack, B_stack, scaling: float = 1.0) -> list[DeltaW]:
    """[N, r, d_in] and [N, d_out, r] -> N DeltaW for one slot."""
    if len(A_stack) != len(B_stack):
        raise ValueError(f"got {len(A_stack)} A blocks and {len(B_stack)} B blocks")
    return [DeltaW(A, B, scaling) for A, B in zip(A_stack, B_stack)]


def pooled_gram(slot_grams) -> np.ndarray:
    """Gram of the whole adapter (all slots at once) = sum of the per-slot Grams.

    Stacking slots is a block-diagonal arrangement in weight space, so Frobenius inner
    products add exactly. Never average them: that would silently reweight slots by count.
    """
    grams = list(slot_grams)
    if not grams:
        raise ValueError("pooled_gram of no slots is undefined")
    total = np.zeros_like(grams[0], dtype=np.float64)
    for g in grams:
        if g.shape != total.shape:
            raise ValueError(f"slot Grams disagree on N: {g.shape} vs {total.shape}")
        total += g
    return total
