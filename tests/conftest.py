from pathlib import Path

import pytest
import torch
import torch.nn as nn

from t2l_analysis.config import load_config


class _ToyAttention(nn.Module):
    def __init__(self, d_model: int, d_v: int):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_v, bias=False)


class _ToyLayer(nn.Module):
    def __init__(self, d_model: int, d_v: int):
        super().__init__()
        self.self_attn = _ToyAttention(d_model, d_v)

    def forward(self, x):
        return torch.cat([self.self_attn.q_proj(x), self.self_attn.v_proj(x)], dim=-1)


class _ToyBackbone(nn.Module):
    def __init__(self, n_layers: int, d_model: int, d_v: int):
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(d_model, d_v) for _ in range(n_layers)])

    def forward(self, x):
        return torch.stack([layer(x) for layer in self.layers], dim=0)


class ToyModel(nn.Module):
    """A q_proj/v_proj-per-layer stub shaped like the models upstream's helpers expect.

    get_layers() finds .model.layers, peft targets q_proj/v_proj by name, and the forward
    returns the edited modules' outputs directly -- so an injection route's effect is
    readable end-to-end without a 2B-parameter download.
    """

    def __init__(self, n_layers=2, d_model=6, d_v=4):
        super().__init__()
        self.model = _ToyBackbone(n_layers, d_model, d_v)
        self.n_layers, self.d_model, self.d_v = n_layers, d_model, d_v

    def forward(self, x):
        return self.model(x)


@pytest.fixture
def toy_model():
    torch.manual_seed(0)
    return ToyModel()


@pytest.fixture(scope="session")
def tiny_tokenizer():
    """A real tokenizer (the locally cached gte one) wearing upstream's gemma chat template.

    Nothing here depends on gemma's vocabulary -- what the capture tests need is a tokenizer
    that applies the same chat template upstream applies, offline.
    """
    from transformers import AutoTokenizer

    from t2l_analysis.config import PROJECT_ROOT

    template = PROJECT_ROOT / "text-to-lora/chat_templates/google/gemma-2-2b-it/chat_template.jinja"
    if not template.exists():
        pytest.skip("upstream chat template missing")
    try:
        tokenizer = AutoTokenizer.from_pretrained("Alibaba-NLP/gte-large-en-v1.5", local_files_only=True)
    except Exception as e:  # no cached encoder -> nothing to tokenize with, offline
        pytest.skip(f"gte tokenizer not cached locally: {e}")
    tokenizer.chat_template = template.read_text().replace("    ", "").replace("\n", "")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    return tokenizer


@pytest.fixture
def tiny_lm(tiny_tokenizer):
    """A randomly initialised 2-layer Llama: a REAL transformers model with eager attention,
    q_proj/v_proj and GQA, small enough to run on CPU in milliseconds and needing no download.

    It stands in for the gated base model wherever a test needs real attention maps, hidden
    states and module outputs rather than the arithmetic stub ToyModel provides.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=tiny_tokenizer.vocab_size, hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
                         attn_implementation="eager")
    return LlamaForCausalLM(config).eval()


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def _assets_state(cfg) -> str:
    if (Path(cfg.profile.t2l_checkpoint) / "hypermod.pt").exists():
        return "ready"
    if (cfg.assets / "trained_t2l").is_dir():
        return "misconfigured"
    return "not_downloaded"


@pytest.fixture(scope="session")
def base_model_available(cfg) -> bool:
    """The base model is license-gated on HF -- present only after an accepted licence."""
    from transformers import AutoConfig

    try:
        AutoConfig.from_pretrained(cfg.profile.base_model, local_files_only=True)
        return True
    except Exception:
        return False


@pytest.fixture
def requires_base_model(gated_cfg, base_model_available):
    if not base_model_available:
        pytest.skip(
            f"{gated_cfg.profile.base_model} is not in the HF cache -- it is license-gated: "
            "huggingface-cli login, accept the licence, then "
            f"scripts/download_assets.py --only {gated_cfg.profile.name}"
        )
    return gated_cfg


@pytest.fixture
def requires_vllm(requires_base_model):
    """vLLM + a real GPU: the cluster arm. Never silently 'passes' on the dev box."""
    import torch

    cfg = requires_base_model
    if not cfg.gates.get("vllm"):
        pytest.skip("gates.vllm is off in configs/default.yaml -- this arm runs on the cluster")
    if not torch.cuda.is_available():
        pytest.fail("gates.vllm is on but no CUDA device is visible -- fix the config or the job")
    return cfg


@pytest.fixture(scope="session")
def gated_cfg(cfg):
    """Skips ONLY when assets were never downloaded. A downloaded trained_t2l/ that lacks
    the configured checkpoint dir is a config error and FAILS loudly -- the gates must
    never skip green on a wrong subdir guess."""
    state = _assets_state(cfg)
    if state == "not_downloaded":
        pytest.skip(f"assets not downloaded for profile {cfg.profile.name} -- run scripts/download_assets.py")
    if state == "misconfigured":
        available = sorted(p.name for p in (cfg.assets / "trained_t2l").iterdir() if p.is_dir())
        pytest.fail(
            f"trained_t2l/ is downloaded but the configured checkpoint {cfg.profile.t2l_checkpoint} "
            f"is absent. Available: {available}. Fix configs/default.yaml -- do not let gates skip."
        )
    return cfg
