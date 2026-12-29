"""Level 0 -- does the task description actually determine the adapter?

The gate for the whole programme. T2L's premise is a map z -> ΔW; if ΔW barely moves when z
changes, T2L is one multi-task adapter with cosmetic conditioning and every question above
this level evaporates. The failure mode is mechanically plausible rather than exotic: the
SFT objective minimises task loss averaged over the training distribution and never rewards
DISCRIMINATING between tasks, so if one generic adapter captures most of the attainable
loss reduction, nothing pushes gradient descent to use z at all.

"Does the description matter?" hides two claims that come apart, so both are measured here:

  parametric  -- does swapping the description change ΔW?          (this module, no model)
  behavioural -- does swapping it change downstream accuracy?      (this module + evaluate)

The asymmetry matters when reading them. Parametric variation with flat accuracy is a
MEASUREMENT problem (live mechanism, blunt instrument -- the fix is harder eval tasks).
Behavioural variation without parametric variation is essentially impossible, since ΔW is
the only channel from z to the output, and indicates a bug rather than a finding.

Parametric statistics, all computed from a per-slot Gram matrix (deltaw.gram):

  icc()                   -- between-task over total variance in weight space. ICC ~ 0 says
                             task identity contributes nothing; ICC ~ 1 says ΔW is
                             essentially determined by which task was asked for.
  mean_adapter_deviation()-- ||ΔW(z) - mean ΔW||_F / ||mean ΔW||_F, the decisive control:
                             build the object the collapse hypothesis says is sufficient and
                             compare against it. Constructive, not correlational.

Behavioural conditions (conditions()), per task: aligned / paraphrase / swapped / random /
null, plus the base-model floor and the oracle-LoRA ceiling. Swapped is the strongest test
because it is a valid, well-formed, in-distribution description that is simply the wrong
one; random strings are weaker, since gibberish may leave the encoder's training
distribution and a drop there can be OOD encoder behaviour rather than conditioning.

  rho = (acc_aligned - acc_swapped) / (acc_oracle - acc_base)

reads as: of the total adaptation available on this task, what fraction is attributable to
the description. Raw differences are uninterpretable without that denominator. Where the
denominator is small rho is unstable and heavy-tailed, hence headroom_filter() and
bootstrapping the whole ratio rather than propagating errors analytically. Pair by TASK,
never by example: between-task variance in accuracy dwarfs the effect being chased.

NOT covered here: the positive control. A null on the released SFT checkpoint has two
explanations -- the phenomenon is absent, or the instrument is broken -- and only running
the same pipeline on a RECONSTRUCTION-trained T2L (whose loss regresses onto per-task target
adapters and so directly penalises ignoring z) separates them. Only SFT checkpoints are
released, so that control needs a training run and is the named blocker on interpreting any
null from this module.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

NULL_DESCRIPTION = "Solve the task."
CONDITIONS = ("aligned", "paraphrase", "swapped", "random", "null")
ANCHORS = ("base", "oracle")


# -- variance decomposition in weight space --------------------------------


def _group_index(labels) -> tuple[list, list[np.ndarray]]:
    labels = list(labels)
    order = sorted(set(labels), key=str)
    return order, [np.array([i for i, x in enumerate(labels) if x == g]) for g in order]


def sums_of_squares(gram: np.ndarray, labels) -> dict:
    """Total / within-group / between-group scatter of the ΔWs behind `gram`.

    Every term is an inner-product identity, so nothing is materialised:
        SS_total  = sum_i G_ii - (1/N) sum_ij G_ij
        SS_within = sum_g [ sum_{i in g} G_ii - (1/n_g) sum_{i,j in g} G_ij ]
    and SS_between is their difference, which equals sum_g n_g ||mean_g - grand||^2.
    """
    G = np.asarray(gram, dtype=np.float64)
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError(f"gram must be square, got shape {G.shape}")
    n = G.shape[0]
    if len(labels) != n:
        raise ValueError(f"{len(labels)} labels for a {n}x{n} gram")
    groups, index = _group_index(labels)
    diag = float(np.trace(G))
    ss_total = diag - G.sum() / n
    ss_within = 0.0
    for idx in index:
        ss_within += float(G[idx][:, idx].diagonal().sum() - G[np.ix_(idx, idx)].sum() / len(idx))
    return {"ss_total": ss_total, "ss_within": ss_within, "ss_between": ss_total - ss_within,
            "n": n, "n_groups": len(groups), "group_sizes": [len(i) for i in index]}


def icc(gram: np.ndarray, labels) -> dict:
    """One-way random-effects ICC(1) over ΔW treated as a vector under Frobenius.

    Uses the unbiased variance-component estimator rather than the raw scatter ratio:
    within-group scatter enters the between-group mean square too, so SS_b/(SS_b+SS_w)
    is upward-biased at small group sizes. Both are returned -- `icc` is the headline,
    `variance_share` is the raw ratio -- because they answer slightly different questions
    and a gap between them is a small-K warning.

    A negative point estimate is a real possible outcome (between-task variance
    indistinguishable from zero) and is reported as-is, not clipped to 0.
    """
    ss = sums_of_squares(gram, labels)
    n, k = ss["n"], ss["n_groups"]
    df_between, df_within = k - 1, n - k
    out = dict(ss)
    if df_between <= 0 or df_within <= 0:
        out.update({"icc": float("nan"), "variance_share": float("nan"),
                    "ms_between": float("nan"), "ms_within": float("nan"),
                    "var_between": float("nan"), "var_within": float("nan"), "k0": float("nan")})
        return out
    ms_between = ss["ss_between"] / df_between
    ms_within = ss["ss_within"] / df_within
    sizes = np.asarray(ss["group_sizes"], dtype=np.float64)
    k0 = (n - (sizes**2).sum() / n) / df_between      # = group size when balanced
    var_between = (ms_between - ms_within) / k0
    denom = var_between + ms_within
    total = ss["ss_between"] + ss["ss_within"]
    out.update({
        "icc": float(var_between / denom) if denom != 0 else float("nan"),
        "variance_share": float(ss["ss_between"] / total) if total > 0 else float("nan"),
        "ms_between": ms_between, "ms_within": ms_within,
        "var_between": var_between, "var_within": ms_within, "k0": float(k0),
    })
    return out


def icc_permutation_null(gram: np.ndarray, labels, n_perm: int = 1000, seed: int = 1234) -> dict:
    """Null distribution of the ICC under shuffled task labels.

    The grouping is the only thing permuted, so the adapters, their geometry and every
    numerical property of the Gram are held fixed -- what dies is the correspondence between
    an adapter and the task it was generated for. Anything the estimator reports on that
    shuffled design is what it would report on structure that is not there, which is the
    only way to know whether an observed ICC is large.

    p is the fraction of permutations reaching the observed value, with the standard +1
    correction so it can never be reported as exactly zero.
    """
    observed = icc(gram, labels)["icc"]
    rng = np.random.default_rng(seed)
    shuffled = list(labels)
    draws = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(shuffled)
        draws[i] = icc(gram, shuffled)["icc"]
    finite = draws[np.isfinite(draws)]
    return {"observed": observed, "null_mean": float(finite.mean()) if finite.size else float("nan"),
            "null_sd": float(finite.std()) if finite.size else float("nan"),
            "null_q95": float(np.quantile(finite, 0.95)) if finite.size else float("nan"),
            "null_max": float(finite.max()) if finite.size else float("nan"),
            "p": float((1 + (finite >= observed).sum()) / (1 + finite.size)),
            "n_perm": int(finite.size)}


def mean_adapter_deviation(gram: np.ndarray) -> dict:
    """||ΔW_i - mean ΔW||_F / ||mean ΔW||_F for every adapter, from the Gram alone.

    The collapse hypothesis says one adapter plus a small perturbation explains T2L. This
    builds that object implicitly: with xbar = (1/N) sum x_i,
        ||x_i - xbar||^2 = G_ii - (2/N) sum_j G_ij + (1/N^2) sum_jk G_jk
        ||xbar||^2       = (1/N^2) sum_jk G_jk
    Small ratios mean conditioning is a perturbation on a constant adapter. The ratio is
    scale-free, so it is comparable across slots and layers.
    """
    G = np.asarray(gram, dtype=np.float64)
    n = G.shape[0]
    mean_sq = G.sum() / n**2
    dev_sq = np.diag(G) - 2.0 * G.mean(axis=1) + mean_sq
    dev_sq = np.maximum(dev_sq, 0.0)                   # rounding can push a zero deviation < 0
    if mean_sq <= 0:
        ratio = np.full(n, np.nan)
    else:
        ratio = np.sqrt(dev_sq) / np.sqrt(mean_sq)
    return {"ratio": ratio, "mean_norm": float(np.sqrt(mean_sq)),
            "deviation_norm": np.sqrt(dev_sq),
            "median_ratio": float(np.median(ratio)), "mean_ratio": float(np.mean(ratio))}


def per_slot_report(slot_grams: dict, labels) -> list[dict]:
    """One row per (layer, module): its ICC and mean-adapter deviation."""
    rows = []
    for slot, G in slot_grams.items():
        layer, module = slot
        stats = icc(G, labels)
        dev = mean_adapter_deviation(G)
        rows.append({"layer": layer, "module": module, "icc": stats["icc"],
                     "variance_share": stats["variance_share"],
                     "ss_between": stats["ss_between"], "ss_within": stats["ss_within"],
                     "mean_adapter_norm": dev["mean_norm"],
                     "median_deviation_ratio": dev["median_ratio"]})
    return sorted(rows, key=lambda r: (r["layer"], r["module"]))


# -- behavioural conditions ------------------------------------------------


def swapped_assignment(task_names, seed: int = 1234) -> dict:
    """A derangement of the task list: every task gets another task's description.

    Deterministic given the seed, and no task keeps its own -- a fixed point would score
    an aligned run under the swapped label and pull the effect toward zero.
    """
    names = sorted(task_names)
    if len(names) < 2:
        raise ValueError("a swap needs at least two tasks")
    rng = random.Random(seed)
    for _ in range(1000):
        shuffled = names[:]
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(names, shuffled)):
            return dict(zip(names, shuffled))
    raise RuntimeError("failed to draw a derangement")  # pragma: no cover


def random_descriptions(args) -> list[str]:
    """Upstream's own gibberish probes (checkpoint args.additional_eval_descs).

    Reused rather than invented so the random-string condition sits where the authors put
    it -- these are the strings the released checkpoint was monitored against during
    training, which is the closest thing to a canonical choice.
    """
    descs = list(getattr(args, "additional_eval_descs", None) or [])
    if not descs:
        raise ValueError("checkpoint args carry no additional_eval_descs to use as gibberish")
    return descs


@dataclass
class ConditionSet:
    """The description each condition feeds the hypernetwork, for one task."""

    task: str
    aligned: str
    paraphrase: str
    swapped: str
    random: str
    null: str = NULL_DESCRIPTION

    def as_dict(self) -> dict:
        return {c: getattr(self, c) for c in CONDITIONS}


def conditions(task_descriptions: dict, gibberish: list[str], seed: int = 1234) -> dict:
    """{task: ConditionSet} from {task: [descriptions]}.

    aligned and paraphrase are two DIFFERENT descriptions of the same task, which is what
    SNI actually provides -- the metadata carries ~100-200 rewordings per task, so the
    paraphrase condition is a genuine semantic restatement rather than a surface edit.
    A task with only one description cannot support the condition and raises.
    """
    swap = swapped_assignment(task_descriptions.keys(), seed)
    rng = random.Random(seed)
    out = {}
    for task in sorted(task_descriptions):
        descs = list(task_descriptions[task])
        if len(descs) < 2:
            raise ValueError(f"task {task!r} has {len(descs)} descriptions; paraphrase needs 2")
        aligned, paraphrase = descs[0], descs[1]
        donor = list(task_descriptions[swap[task]])
        out[task] = ConditionSet(
            task=task, aligned=aligned, paraphrase=paraphrase, swapped=donor[0],
            random=gibberish[rng.randrange(len(gibberish))],
        )
    return out


def condition_descriptions(task_descriptions: dict, gibberish: list[str], k: int = 3,
                           seed: int = 1234) -> dict:
    """{task: {condition: [descriptions]}} -- k descriptions per condition, not one.

    A single description per condition is underpowered here. The paired spread of accuracy
    differences across tasks is around 10 points on SNI, while the effect being chased is a
    couple of points, so per-condition sampling noise has to be averaged down as well as
    paired away. The paper itself averages three descriptions per benchmark.

    Conditions that have only one possible text -- null, and the anchors -- stay singletons:
    generation is deterministic, so scoring "Solve the task." three times would buy nothing
    and cost three times the compute.
    """
    swap = swapped_assignment(task_descriptions.keys(), seed)
    rng = random.Random(seed)
    out = {}
    for task in sorted(task_descriptions):
        own = sample_descriptions(task_descriptions[task], min(2 * k, len(
            set(task_descriptions[task]))), seed, task)
        if len(own) < 2:
            raise ValueError(f"task {task!r} has {len(own)} descriptions; paraphrase needs 2")
        if len(own) < 2 * k:
            raise ValueError(
                f"task {task!r} has {len(own)} unique descriptions but {2 * k} are needed for "
                f"{k} aligned plus {k} disjoint paraphrases -- overlapping them would compare "
                "a condition against its own members and bias the contrast toward zero"
            )
        aligned, paraphrase = own[:k], own[k:2 * k]
        donor = sample_descriptions(task_descriptions[swap[task]], k, seed, swap[task])
        out[task] = {
            "aligned": aligned,
            "paraphrase": paraphrase,
            "swapped": donor,
            # Capped at the number of distinct probes the checkpoint carries (3). Cycling
            # past that would score one string twice on a fresh run and once on a resumed
            # one, so the same command would give two different `random` numbers.
            "random": list(gibberish[:min(k, len(gibberish))]),
            "null": [NULL_DESCRIPTION],
        }
    return out


def sample_descriptions(descriptions, k: int, seed: int, task: str) -> list[str]:
    """k descriptions of one task, stable for (task, seed) forever.

    Sampling rather than taking the first k: the metadata lists are generated in one pass
    and adjacent entries are more alike than distant ones, so a head slice understates
    within-task spread and inflates ICC.
    """
    descs = list(dict.fromkeys(descriptions))          # de-dup, order preserved
    if len(descs) < k:
        raise ValueError(f"task {task!r} has {len(descs)} unique descriptions, asked for {k}")
    idx = sorted(random.Random(f"{seed}:{task}").sample(range(len(descs)), k))
    return [descs[i] for i in idx]


# -- the rho statistic -----------------------------------------------------


@dataclass
class TaskScores:
    """Accuracies for one task, in percentage points."""

    task: str
    aligned: float
    swapped: float
    base: float
    oracle: float | None = None
    paraphrase: float | None = None
    random: float | None = None
    null: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def headroom(self) -> float:
        """acc_oracle - acc_base: the total adaptation a task-specific adapter buys here."""
        if self.oracle is None:
            return float("nan")
        return self.oracle - self.base


def rho(row: TaskScores) -> float:
    """Fraction of available adaptation attributable to the description, for one task."""
    head = row.headroom
    if not np.isfinite(head) or head == 0:
        return float("nan")
    return (row.aligned - row.swapped) / head


def headroom_filter(rows, min_headroom_pts: float = 5.0) -> tuple[list, list]:
    """Split tasks into those with enough oracle-to-base gap to carry a ratio, and the rest.

    A ratio with a small noisy denominator is heavy-tailed, so tasks the base model already
    handles must be reported separately rather than averaged in. Tasks with no oracle land
    in the dropped list too -- their rho is undefined, not zero.
    """
    keep, drop = [], []
    for row in rows:
        (keep if np.isfinite(row.headroom) and row.headroom >= min_headroom_pts else drop).append(row)
    return keep, drop


def pooled_rho(rows) -> float:
    """Ratio of mean differences, not mean of per-task ratios.

    Averaging per-task ratios weights a task with a 3-point headroom as heavily as one with
    30 and inherits every heavy tail; the ratio of means is the stable estimator and is what
    the bootstrap CI is built on.
    """
    rows = [r for r in rows if np.isfinite(r.headroom)]
    if not rows:
        return float("nan")
    num = float(np.mean([r.aligned - r.swapped for r in rows]))
    den = float(np.mean([r.headroom for r in rows]))
    return num / den if den != 0 else float("nan")


def pooled_rho_with_headroom(min_headroom_pts: float = 5.0):
    """pooled_rho composed with its own task selection, for bootstrapping.

    Handing this to bootstrap_over_tasks re-applies the headroom filter inside every resample,
    so the interval carries the selection's own uncertainty instead of pretending the kept set
    was fixed in advance.
    """

    def statistic(rows):
        keep, _ = headroom_filter(rows, min_headroom_pts)
        return pooled_rho(keep) if keep else float("nan")

    return statistic


def bootstrap_over_tasks(rows, statistic, n_boot: int = 10000, seed: int = 1234,
                         alpha: float = 0.05) -> dict:
    """Percentile CI for any task-level statistic, resampling TASKS with replacement.

    The task is the unit of analysis: between-task variance in accuracy dwarfs the effect,
    so resampling examples would give a confidently wrong interval.

    Pass the UNFILTERED rows and let `statistic` apply any selection itself. Selecting tasks
    on observed headroom and then using that same observed headroom as rho's denominator
    biases rho downward -- conditioning on h_hat >= threshold inflates E[h_hat] in the kept
    set while leaving the numerator alone -- and a bootstrap that resamples an
    already-filtered list reproduces the bias in every draw instead of measuring it. The bias
    runs toward "conditioning is vestigial", which is the conclusion we would least like to
    reach by accident.

    `n_finite` counts draws the statistic could evaluate. The interval is a percentile
    interval OF THOSE, so when it is well below n_boot the nominal coverage is optimistic.
    """
    rows = list(rows)
    point = statistic(rows)
    if len(rows) < 2:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_tasks": len(rows)}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(rows), len(rows))
        draws[b] = statistic([rows[i] for i in idx])
    finite = draws[np.isfinite(draws)]
    lo, hi = (np.quantile(finite, [alpha / 2, 1 - alpha / 2]) if finite.size
              else (float("nan"), float("nan")))
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_tasks": len(rows),
            "n_boot": n_boot, "n_finite": int(finite.size),
            "effective_coverage": float((1 - alpha) * finite.size / n_boot) if n_boot else 0.0}


def condition_value(row, condition: str):
    """One condition's score off a TaskScores row, whether it is a field or an extra arm.

    The five conditions and the two anchors are fields because every task has them. Arms added
    later -- the fixed constant adapters -- live in `extra`, and they have to reach the same
    paired machinery as everything else rather than a second copy of it.
    """
    if hasattr(row, condition):
        return getattr(row, condition)
    return getattr(row, "extra", {}).get(condition)


def paired_difference(rows, condition_a: str, condition_b: str, n_boot: int = 10000,
                      seed: int = 1234) -> dict:
    """Paired test of condition_a - condition_b across tasks.

    One difference per task, then test whether their mean is nonzero. Wilcoxon accompanies
    the t-test because accuracy differences across a handful of tasks are not reliably
    normal and the sign structure is what the claim rests on.
    """
    from scipy import stats

    diffs = []
    dropped = 0
    for row in rows:
        a, b = condition_value(row, condition_a), condition_value(row, condition_b)
        # A pivot over scores yields float NaN, never None, for a cell that did not run. NaN
        # passes an `is None` guard and then poisons the mean, the tests and the CI -- and a
        # nan p-value reads as "not significant", which silently flips the pre-committed 2x2
        # into the opposite cell. One absent cell in one task is enough.
        if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
            dropped += 1
            continue
        diffs.append(a - b)
    diffs = np.asarray(diffs, dtype=np.float64)
    out = {"condition_a": condition_a, "condition_b": condition_b, "n_tasks": int(diffs.size),
           "n_dropped": dropped,
           "mean_diff": float(diffs.mean()) if diffs.size else float("nan")}
    if diffs.size < 2:
        return {**out, "t_p": float("nan"), "wilcoxon_p": float("nan"),
                "lo": float("nan"), "hi": float("nan")}
    if np.all(diffs == 0):
        # Every rank is dropped, so the signed-rank statistic is 0/0. scipy reports 1.0 with
        # a divide warning; nan says "undefined" rather than "definitely no effect".
        out["t_p"] = out["wilcoxon_p"] = float("nan")
    else:
        out["t_p"] = float(stats.ttest_1samp(diffs, 0.0).pvalue)
        out["wilcoxon_p"] = float(stats.wilcoxon(diffs).pvalue)
    rng = np.random.default_rng(seed)
    means = np.array([diffs[rng.integers(0, diffs.size, diffs.size)].mean() for _ in range(n_boot)])
    out["lo"], out["hi"] = (float(x) for x in np.quantile(means, [0.025, 0.975]))
    return out


def read_result(icc_value: float, behavioural_p: float, alpha: float = 0.05) -> str:
    """The protocol's pre-committed 2x2, applied to the numbers rather than after the fact.

    Committing the interpretation before the run is what stops every outcome from confirming
    whatever was already believed. The bottom-left cell is the one people miss.
    """
    if not np.isfinite(behavioural_p):
        return ("UNREADABLE: the behavioural test returned no p-value (missing cells), so the "
                "2x2 has only one axis -- do not read a verdict off it")
    high_icc = np.isfinite(icc_value) and icc_value >= 0.5
    sensitive = behavioural_p < alpha
    if high_icc and sensitive:
        return "conditioning is real -- proceed to Level 1"
    if high_icc and not sensitive:
        return ("ΔW varies but the benchmarks cannot see it -- a measurement problem, "
                "needs harder and more discriminative eval tasks")
    if not high_icc and sensitive:
        return ("behavioural sensitivity without parametric variation is near-impossible "
                "(ΔW is the only channel) -- stop and debug gauge handling before interpreting")
    return "conditioning is vestigial -- pivot to explaining why the mechanism failed to materialise"
