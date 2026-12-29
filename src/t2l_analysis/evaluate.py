"""task accuracy for any registry Task (benchmark / lol / custom), two backends.

hf backend (default, deterministic, hookable): greedy generate with the task's prompt
template + chat template, score with the matching upstream eval logic --
QA tasks: hyper_llm_modulator/utils/eval_tasks.py (QATask, TASK_EVAL_FNS),
lol tasks: rouge on response_field as in vllm_eval.py (LOL_TEMPLATE = "{task_def}\n\n{problem}"),
custom tasks: exact/normalized match on Task.samples answers.

vllm backend (fast, upstream-faithful, nondeterministic): passthrough to upstream --
save an adapter dir first (generator.save_adapter_dir), then
hyper_llm_modulator/utils/eval_hypermod.py:eval_lora / do_eval_task, or scripts/run_eval.py.
Used by gate 1/3 and headline tables only, never for intervention sweeps.

Subsampling: eval.subsample examples drawn with eval.seed, fixed per task across the whole
study so every intervention sees identical inputs. The DEFAULT mode is "slice" (the first n
rows of upstream's own eval split), because that is the only subsample a vLLM run can be
told to take as well -- gate 3 compares the two backends on the same examples, and
upstream's own configs subsample by slicing (BENCHMARK_TASK_INFO uses "train[:500]").

Where the eval contract comes from: NOT re-derived here. A benchmark's template, split,
response field and metric are read off upstream's own EVAL_FNS partial, so the hf backend
asks exactly what upstream's vLLM path asks. Scores are PERCENTAGES (upstream reports
fractions -- the paper tables are points, and the gate tolerances are in points).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

from .config import Config, vendor_cwd
from .loading import attn_override
from .registry import Task

MAX_MODEL_LEN = 2**12  # upstream vllm_eval.eval_model

# Upstream's vLLM arm tokenizes the templated prompt with tokenizer.encode(prompt)
# (vllm/transformers_utils/tokenizer_group/tokenizer_group.py:58), and encode defaults to
# add_special_tokens=True -- on top of a chat template that already emits bos_token for the
# system turn. So upstream feeds the model TWO leading bos tokens, and the hf backend has to
# make the same call: "fixing" it here would turn gate 3 into a measurement of tokenization
# rather than of injection. capture.py uses this too, so activations belong to the same
# prompt the scores came from.
ADD_SPECIAL_TOKENS = True


@dataclass
class EvalSpec:
    metric: str                       # accuracy | rouge | exact
    template: str
    system_message: str = ""
    response_field: str = "answer"
    prefill_text: str = ""
    dataset_name: str | None = None
    dataset_kwargs: dict = field(default_factory=dict)
    preprocessing_fn: Callable | None = None
    eval_fn: Callable | None = None


def eval_spec(cfg: Config, task: Task) -> EvalSpec:
    """The prompt/metric contract for a task, taken from upstream wherever upstream owns it."""
    if task.source == "custom":
        return EvalSpec(metric="exact", template="{prompt}", system_message="",
                        response_field="answer")
    if task.source == "lol":
        with vendor_cwd(cfg):
            from hyper_llm_modulator.utils import get_preprocessing_fn
            from hyper_llm_modulator.vllm_eval import LOL_DATASET_NAMES, LOL_TEMPLATE
        return EvalSpec(
            metric="rouge",
            template=LOL_TEMPLATE,
            system_message="",
            response_field="answer",
            dataset_name=LOL_DATASET_NAMES[task.name],
            dataset_kwargs={"split": "test"},
            preprocessing_fn=get_preprocessing_fn(task.name),
        )
    with vendor_cwd(cfg):
        from hyper_llm_modulator.vllm_eval import EVAL_FNS, eval_qa, eval_rouge
    if task.name not in EVAL_FNS:
        raise NotImplementedError(f"upstream has no eval fn for {task.name!r}")
    fn = EVAL_FNS[task.name]
    kw = dict(getattr(fn, "keywords", {}))
    base = getattr(fn, "func", fn)
    if base is eval_qa:
        metric = "accuracy"
    elif base is eval_rouge:
        metric = "rouge"
    else:
        raise NotImplementedError(
            f"{task.name} is scored by upstream's {base.__name__} (code execution / math "
            "extraction), which the hf backend does not reproduce -- use backend='vllm'"
        )
    return EvalSpec(
        metric=metric,
        template=kw["template"],
        system_message=kw.get("system_message", ""),
        response_field=kw.get("response_field", "answer"),
        prefill_text=kw.get("prefill_text") or "",
        dataset_name=kw.get("dataset_name"),
        dataset_kwargs=dict(kw.get("dataset_kwargs") or {}),
        preprocessing_fn=kw.get("preprocessing_fn"),
        eval_fn=kw.get("eval_fn"),
    )


# ---- prompt assembly -----------------------------------------------------


def format_question(spec: EvalSpec, sample: dict) -> str:
    return spec.template.format(**sample)


def build_messages(spec: EvalSpec, question: str, description: str | None = None) -> list[dict]:
    """System turn then user turn, as fishfarm's QATask/RougeTask build them.

    A description is prepended to the user turn exactly the way upstream prepends its ICL
    block (vllm_eval.eval: `question = in_context_message + "\\n\\n" + question`), so the
    compiled-prompt comparison sits in the same regime as the paper's prepending baseline.
    """
    content = f"{description}\n\n{question}" if description else question
    return [{"role": "system", "content": spec.system_message},
            {"role": "user", "content": content}]


def build_prompt(tokenizer, spec: EvalSpec, sample: dict, description: str | None = None) -> str:
    messages = build_messages(spec, format_question(spec, sample), description)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt + spec.prefill_text


# ---- samples -------------------------------------------------------------


def subsample(rows: list, n: int | None, mode: str, seed: int, task_name: str) -> list:
    """The fixed evaluation subset for a task. Stable for (task, seed) forever."""
    if n is None or n >= len(rows):
        return list(rows)
    if mode == "slice":
        return list(rows[:n])
    if mode == "random":
        idx = sorted(random.Random(f"{seed}:{task_name}").sample(range(len(rows)), n))
        return [rows[i] for i in idx]
    raise ValueError(f"unknown subsample mode {mode!r} -- use slice or random")


def sliced_dataset_kwargs(spec: EvalSpec, n: int | None) -> dict:
    """The hf backend's slice subsample expressed as a HF split string, for the vLLM arm.

    Gate 3 only means something if both backends score the SAME rows, and upstream's eval
    can only be told which rows to take through the split -- hence "slice" being the
    default subsample mode.
    """
    if n is None:
        return dict(spec.dataset_kwargs)
    split = spec.dataset_kwargs.get("split")
    if not split:
        raise ValueError(f"{spec.dataset_name} has no split to slice")
    if "[" in split:
        raise ValueError(f"split {split!r} is already sliced -- refusing to slice it twice")
    return {**spec.dataset_kwargs, "split": f"{split}[:{n}]"}


def load_samples(cfg: Config, task: Task, spec: EvalSpec | None = None) -> list[dict]:
    """Evaluation rows for a task, already subsampled and preprocessed."""
    spec = spec or eval_spec(cfg, task)
    if task.source == "custom":
        rows = list(task.samples or [])
    else:
        import datasets

        ds = datasets.load_dataset(spec.dataset_name, **spec.dataset_kwargs)
        if spec.preprocessing_fn is not None:
            ds = ds.map(spec.preprocessing_fn, batched=False)
        rows = list(ds)
    return subsample(rows, cfg.eval.get("subsample"), cfg.eval.get("subsample_mode", "slice"),
                     cfg.eval.get("seed", 0), task.name)


# ---- scoring -------------------------------------------------------------


def score_generations(spec: EvalSpec, generations: list[str], answers: list[str]):
    """(score in percent, per-sample details) under the spec's metric."""
    if len(generations) != len(answers):
        raise ValueError(f"{len(generations)} generations for {len(answers)} answers")
    if spec.metric == "rouge":
        return _score_rouge(generations, answers)
    if spec.metric == "accuracy":
        eval_fn = spec.eval_fn
    elif spec.metric == "exact":
        from hyper_llm_modulator.utils.eval_tasks import get_accuracy

        eval_fn = get_accuracy
    else:
        raise ValueError(f"unknown metric {spec.metric!r}")
    per_sample = [{"output": g, "answer": a, "is_correct": int(eval_fn(g, a))}
                  for g, a in zip(generations, answers)]
    return 100.0 * sum(s["is_correct"] for s in per_sample) / len(per_sample), per_sample


def _score_rouge(generations: list[str], answers: list[str]):
    """fishfarm's RougeTask config and aggregation (mean of per-sample fmeasure)."""
    from fishfarm.tasks.rouge import RougeScorerConfig
    from rouge_score import rouge_scorer

    config = RougeScorerConfig(use_stemmer=True)
    scorer = rouge_scorer.RougeScorer(rouge_types=list(config.rouge_types),
                                      use_stemmer=config.use_stemmer,
                                      split_summaries=config.split_summaries,
                                      tokenizer=config.tokenizer)
    per_sample = []
    for generation, answer in zip(generations, answers):
        scores = scorer.score(answer, generation)
        per_sample.append({"output": generation, "answer": answer,
                           **{f"{t}_fmeasure": scores[t].fmeasure for t in config.rouge_types}})
    score = 100.0 * sum(s["rougeL_fmeasure"] for s in per_sample) / len(per_sample)
    return score, per_sample


# ---- backends ------------------------------------------------------------


def _deterministic_backend() -> None:
    """The determinism preamble upstream's vllm_eval.eval sets, minus the vLLM-only bits."""
    import torch
    from transformers import set_seed

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(42)


# Attention-matrix budget for the eager kernel, in batch x tokens^2. Eager materialises
# [batch, heads, seq, seq] in float32 while flash-attention-2 never does, so the configured
# batch is a ceiling that only holds for short prompts. Calibrated against the failure it
# exists to stop: gemma-2-2b on a 16 GB V100 dies on lol_210 (median prompt 2814 characters,
# roughly 700 tokens) at batch 32, allocating 678 MiB to 1.12 GiB inside the softmax, while
# every task under about 1000 characters runs at 32 without trouble.
EAGER_ATTENTION_BUDGET = 32 * 400 ** 2


def eager_batch_size(cfg: Config, batch_size: int, n_tokens: int) -> int:
    """The configured batch, reduced only where the eager attention matrix would not fit.

    Returns `batch_size` unchanged under flash-attention-2 and for short prompts, so nothing
    already scored is affected. A long-prompt task was never scoreable at the configured batch
    under eager -- the choice is a smaller batch or no cell at all, not a different number
    versus the same number.
    """
    if cfg.attn_implementation != "eager" or n_tokens <= 0:
        return batch_size
    return max(1, min(batch_size, EAGER_ATTENTION_BUDGET // (n_tokens * n_tokens)))


def generate_hf(cfg: Config, model, tokenizer, prompts: list[str]) -> list[str]:
    """Greedy generation, batched, returning only the continuation of each prompt."""
    import torch

    _deterministic_backend()
    max_new = int(cfg.eval.get("max_new_tokens", 2**9))
    batch_size = int(cfg.eval.get("batch_size", 8))
    probe = tokenizer(prompts, padding=False, truncation=True,
                      max_length=MAX_MODEL_LEN - max_new,
                      add_special_tokens=ADD_SPECIAL_TOKENS)["input_ids"]
    longest = max((len(ids) for ids in probe), default=0) + max_new
    batch_size = eager_batch_size(cfg, batch_size, longest)
    outputs: list[str] = []
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=MAX_MODEL_LEN - max_new,
                            add_special_tokens=ADD_SPECIAL_TOKENS)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.no_grad():
                generated = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                           pad_token_id=tokenizer.pad_token_id)
            new_tokens = generated[:, enc["input_ids"].shape[1]:]
            outputs += tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    finally:
        model.train(was_training)
    return outputs


def score_task(cfg: Config, model, tokenizer, task: Task, adapters: dict | None = None,
               backend: str | None = None, description: str | None = None,
               adapter_config=None) -> dict:
    """Returns {"task": ..., "backend": ..., "n": ..., "score": float, "per_sample": [...]}.

    adapters=None scores the raw base model (the control every experiment needs).
    description prepends a task description to every prompt (compiled-prompt comparisons).

    adapter_config defaults to the MODEL's own peft config, which is right for a T2L-generated
    adapter but wrong for a foreign one: an oracle LoRA trained with a different lora_alpha or
    without rslora would then be applied at gemma's 5.6569 instead of its own scaling, and
    inject's mismatch guard compares the model against itself so it cannot fire. Pass the
    oracle's own config to score it at the strength it was trained for.
    """
    backend = backend or cfg.eval.get("backend", "hf")
    if backend != "hf":
        raise ValueError(
            f"backend {backend!r} is not scored through this entry point -- the vllm arm loads "
            "its own engine from an adapter DIRECTORY, see score_task_vllm"
        )
    spec = eval_spec(cfg, task)
    rows = load_samples(cfg, task, spec)
    prompts = [build_prompt(tokenizer, spec, row, description) for row in rows]
    answers = [str(row[spec.response_field]) for row in rows]

    if adapters is None:
        generations = generate_hf(cfg, model, tokenizer, prompts)
    else:
        from .inject import injected

        with injected(model, adapters, adapter_config or _adapter_config(model, cfg)):
            generations = generate_hf(cfg, model, tokenizer, prompts)
    score, per_sample = score_generations(spec, generations, answers)
    return {"task": task.name, "backend": "hf", "metric": spec.metric, "n": len(rows),
            "score": score, "description": description, "per_sample": per_sample}


def _adapter_config(model, cfg: Config):
    """The peft config the model itself was built with -- never a hand-written one."""
    configs = getattr(model, "peft_config", None)
    if not configs:
        raise TypeError("model carries no peft_config -- load it via loading.load_checkpoint")
    return next(iter(configs.values()))


def published_benchmark_score(cfg: Config, benchmark: str, out_dir, use_icl: bool = False,
                              gpu_memory_utilization: float = 0.6) -> dict:
    """Reproduce one published benchmark number the way upstream produces it (gate 1).

    Upstream's table entry for a benchmark is the MEAN over that benchmark's evaluation
    descriptions (res_aggregator groups by (model, split) and averages), each description
    generating its own adapter, all scored through vLLM in one engine load. This runs that
    for a single benchmark instead of the whole 10-task sweep.

    The hypernetwork and base model are released BEFORE the vLLM engine starts, exactly as
    eval_hypermod_checkpoint does -- both in memory at once needs a bigger GPU than the run.
    """
    import gc
    from pathlib import Path

    import torch

    from .generator import T2LGenerator

    generator = T2LGenerator(cfg, device=cfg.device)
    descriptions = generator.bundle.args.eval_ds_info[benchmark]["descriptions"]
    lora_dirs = []
    for i, description in enumerate(descriptions):
        lora_dir = Path(out_dir) / benchmark / f"desc_{i}"
        generator.save_adapter_dir(description, lora_dir)
        lora_dirs.append(str(lora_dir))
    del generator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    with vendor_cwd(cfg), attn_override(cfg.attn_implementation):
        from hyper_llm_modulator.utils.eval_hypermod import do_eval_task
        from hyper_llm_modulator.utils.model_loading import get_tokenizer

        results = do_eval_task(
            cfg.profile.base_model,
            get_tokenizer(cfg.profile.base_model).chat_template,
            str(out_dir),
            lora_dirs,
            benchmark,
            use_icl=use_icl,
        )
    per_desc = [100.0 * entry["results"]["acc"] for entry in results[benchmark]]
    return {"benchmark": benchmark, "score": sum(per_desc) / len(per_desc), "per_description": per_desc,
            "n_descriptions": len(per_desc), "use_icl": use_icl, "lora_dirs": lora_dirs}


def score_task_vllm(cfg: Config, task: Task, adapter_dir=None, gpu_memory_utilization: float = 0.6,
                    ds_kwargs: dict | None = None) -> dict:
    """Upstream's own eval path on a saved adapter dir (gate 1/3, headline tables only).

    Nondeterministic per upstream's README -- never use it for intervention sweeps. Needs
    vLLM and a GPU: on the dev box this is the cluster arm.
    """
    with vendor_cwd(cfg), attn_override(cfg.attn_implementation):
        from hyper_llm_modulator.utils.model_loading import get_tokenizer
        from hyper_llm_modulator.vllm_eval import eval as upstream_eval

        chat_template = get_tokenizer(cfg.profile.base_model).chat_template
        results = upstream_eval(
            cfg.profile.base_model,
            [str(adapter_dir)] if adapter_dir is not None else None,
            task.name,
            chat_template,
            gpu_memory_utilization=gpu_memory_utilization,
            ds_kwargs=ds_kwargs,
        )
    key = str(adapter_dir) if adapter_dir is not None else cfg.profile.base_model
    result: Any = results[key]
    metrics = result.aggregate_metrics
    metric = "acc" if "acc" in metrics else "rougeL_fmeasure"
    return {"task": task.name, "backend": "vllm", "metric": metric,
            "n": len(result.sample_details), "score": 100.0 * metrics[metric],
            "aggregate_metrics": metrics, "per_sample": result.sample_details}
