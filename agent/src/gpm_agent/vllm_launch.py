"""Start vLLM on this machine for whatever models are on disk (D97).

vLLM serves the model it was started with, and nothing else. So on a machine the pool rented,
"loading a model" means: the agent fetched its weights into the models directory, and the engine
is started again to pick them up. This module is that start. It runs on the machine, from the
agent's archive, when the machine's own restart script calls it — never over the agent's
protocol, and never with anything the pool said other than bounded numbers in the environment.

A machine holds one model (D94): one vLLM process on the engine port, given nine tenths of the
accelerator. Several complete models on disk start the first alone, and the rest are said.

**On a machine with several cards, the model runs once on each** (D107): a copy per card, pinned
to it, each given its share of the host's workers, with the router on the engine port in front
choosing the least busy copy — the pool still dials one port. The copies share nothing, so a
model of any kind — dense, mixture-of-experts, embedding — runs the same way on any number of
cards, and it must fit on one card.

**A model too large for one card is split across a group of them** (D114): with
`GPM_VLLM_CARDS_PER_COPY` set to N, the model runs once per group of N cards, as one vLLM
process with `--tensor-parallel-size N`, and each card holds a 1/N share of it. One card
per copy is the case above. A machine whose cards do not divide into groups of N, or a model whose
attention heads do not divide by N, is refused before anything starts, as a set that does not fit.

**Each model is started no longer than it goes** (D146): the pool sends one longest sequence for
every process, and a model whose own files state a shorter one — Whisper's decoder, a reranker —
is started at its own, which is recorded so the agent can say so.

It stops whatever it started last time before starting anything, so calling it twice is a
restart and not a second copy fighting the first for the same memory.

**On a machine whose agent installs vLLM** (D159) the agent runs this launcher itself, as a
program — `python -m gpm_agent.cli vllm-start` — with `--vllm` naming the installed version's own
program. That option takes only a file named `vllm` inside the agent's engines directory, so still
nothing the pool sends becomes part of a command (D41); and the agent stops what this started with
`gpm-agent vllm-stop`, never by importing this module (D63).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

# Written by the hub fetch when every file of a model has landed. A directory without it is a
# download in progress, and serving half a model is worse than serving none.
from .modelhub import (  # noqa: F401 - the marker's name is part of this module's API
    COMPLETE_MARKER,
    is_complete,
)

#: The router's map of model to engine, when there is more than one model (kept where the agent
#: reads how the router is known, `vllm_state`).
from .vllm_state import UPSTREAMS_FILE  # noqa: E402

log = logging.getLogger("gpm.vllm-start")


#: What this launcher started, so the next start can stop it first.
PIDS_FILE = ".gpm-vllm.pids"

#: Where an older launcher kept its state, in the models directory itself. Found there now, they
#: came with the models from another machine, or from before: removed, never acted on (D139).
LEGACY_STATE = (PIDS_FILE, ".gpm-vllm.started.json", UPSTREAMS_FILE)

#: The share of the accelerator the process may take. vLLM's own recommendation for a single
#: model; the rest is headroom the driver and the runtime need.
TOTAL_MEMORY_SHARE = 0.90

#: What a process needs beyond its weights, when the card's size is known: room for the cache
#: it batches in and for its own workspace. A model needs its weights (with a tenth over for what
#: loading them costs) plus this reserve; one that does not fit is refused before anything starts,
#: rather than started and watched die.
WEIGHT_OVERHEAD = 1.10
CACHE_RESERVE_BYTES = 3 * 1024**3

# What this launcher started, by model — process, port, log — is read back by the agent to tell
# a process that has since died from one still loading. The reading lives apart from this
# module: the agent never imports this launcher, which starts what the machine's start-up asks
# (D63). The programs the agent starts itself are whisper.cpp's server (D148) and, where the
# machine's owner lets it install engines, Ollama's (D150) — each with fixed arguments.
from . import platform as host_platform  # noqa: E402
from .modelhub import REPO_ID, directory_for  # noqa: E402
from .vllm_state import (  # noqa: E402,F401
    RUN_MARKER,
    STARTED_FILE,
    another_boot,
    boot_id,
    capped_lengths,
    failed_engines,
    is_engine,
    is_router,
    last_error_line,
    loading_engines,
    read_record,
    state_dir_for,
)

#: The pool's one number for every process's longest sequence, which each model is held to its
#: own maximum of (D146).
MAX_MODEL_LEN = "GPM_VLLM_MAX_MODEL_LEN"

#: The pool's numbers, under the names the agent writes them in (D41). Only those present are
#: passed on: an absent one means "the engine's own default", not zero.
NUMBER_FLAGS = (
    ("GPM_VLLM_MAX_NUM_SEQS", "--max-num-seqs"),
    ("GPM_VLLM_MAX_NUM_BATCHED_TOKENS", "--max-num-batched-tokens"),
    (MAX_MODEL_LEN, "--max-model-len"),
)

#: Where a model's configuration states its longest sequence, in the order vLLM v0.29.0 reads
#: them (`derive_max_model_len_and_key`, vllm/transformers_utils/model_arch_config_convertor.py).
#: The smallest one present is the model's maximum — except `model_max_length`, which, where set,
#: is taken as it stands.
LENGTH_KEYS = (
    "max_position_embeddings",  # most models
    "n_positions",  # GPT-2
    "max_seq_len",  # MPT
    "seq_length",  # ChatGLM2
    "model_max_length",  # Command-R
    "max_target_positions",  # Whisper's decoder
    "max_sequence_length",
    "max_seq_length",
    "seq_len",
)

#: Where a model built from a text model and another (vision, audio) keeps the text model's own
#: configuration: the names transformers' `get_text_config()` looks under, and `llm_config`,
#: which vLLM renames to `text_config` before it looks.
TEXT_SECTIONS = ("text_encoder", "decoder", "generator", "text_config", "llm_config")

#: Scalings vLLM does not multiply the length by: their `max_position_embeddings` is already the
#: scaled length.
UNSCALED_ROPE = ("su", "longrope", "llama3")

#: A sentence-transformers model's own tokenizer settings. vLLM takes `max_seq_length` from the
#: first of these it finds as the model's maximum outright (`get_sentence_transformer_tokenizer_config`).
SENTENCE_TRANSFORMER_FILES = (
    "sentence_bert_config.json",
    "sentence_roberta_config.json",
    "sentence_distilbert_config.json",
    "sentence_camembert_config.json",
    "sentence_albert_config.json",
    "sentence_xlm-roberta_config.json",
    "sentence_xlnet_config.json",
)

#: What an architecture's name ends in, and whether vLLM v0.29.0 runs a model so named as a
#: pooling model (embedding, classifying, ranking) rather than generating text — its own table
#: for a model it does not decide otherwise (`_SUFFIX_TO_DEFAULTS`, vllm/config/model.py), checked
#: in order, so a generating `…ChatModel` or `…LMHeadModel` is not taken for an encoder's `…Model`.
POOLING_BY_SUFFIX = (
    ("ForCausalLM", False),
    ("ForConditionalGeneration", False),
    ("ChatModel", False),
    ("LMHeadModel", False),
    ("ForTextEncoding", True),
    ("EmbeddingModel", True),
    ("ForSequenceClassification", True),
    ("ForAudioClassification", True),
    ("ForImageClassification", True),
    ("ForVideoClassification", True),
    ("ClassificationModel", True),
    ("ForRewardModeling", True),
    ("RewardModel", True),
    ("Model", True),
)

#: A sentence-transformers model lists its modules here; one naming a pooling module is run as a
#: pooling model whatever its architecture (`get_pooling_config`).
SENTENCE_TRANSFORMER_MODULES = "modules.json"
SENTENCE_TRANSFORMER_POOLING = "sentence_transformers.models.Pooling"

#: How many cards each copy of a model spans (D114). Absent means one: a copy on each card.
CARDS_PER_COPY = "GPM_VLLM_CARDS_PER_COPY"
#: What vLLM can split a model across: its attention heads are divided between the cards.
SPLITS = (1, 2, 4, 8)

#: The named options the pool may ask for (D100), and what each means for each model family —
#: the family read from the model's own `config.json` (`model_type`), on this machine. The pool
#: sends only a name from this table; the flags are written here and nowhere else, so nothing the
#: pool says becomes part of a command (D41). A family missing from an option's row starts
#: without it, and says so; a row of `*` is every family's. Parser names checked against vLLM v0.29.0's
#: registries.
OPTIONS: dict[str, dict[str, tuple[str, ...]]] = {
    # Lets an app send `tools` and get tool calls back as structured `tool_calls`.
    "tool_calling": {
        "gemma4": ("--enable-auto-tool-choice", "--tool-call-parser", "gemma4"),
        "qwen2": ("--enable-auto-tool-choice", "--tool-call-parser", "hermes"),
        "qwen3": ("--enable-auto-tool-choice", "--tool-call-parser", "hermes"),
        "qwen3_moe": ("--enable-auto-tool-choice", "--tool-call-parser", "hermes"),
        "gpt_oss": ("--enable-auto-tool-choice", "--tool-call-parser", "openai"),
    },
    # Returns a thinking model's reasoning apart from its answer, as `reasoning_content`.
    "reasoning": {
        "gemma4": ("--reasoning-parser", "gemma4"),
        "qwen3": ("--reasoning-parser", "qwen3"),
        "qwen3_moe": ("--reasoning-parser", "qwen3"),
    },
    # Spreads a mixture-of-experts model's experts across the cards it runs on; takes no value, and
    # does nothing for a model with no experts — so every family (`*`) has it, a new one included.
    "expert_parallel": {
        "*": ("--enable-expert-parallel",),
    },
}


@dataclass
class Started:
    """What one call started, for the log and for the next call to stop."""

    engines: list[dict[str, Any]] = field(default_factory=list)
    proxy: Optional[dict[str, Any]] = None
    skipped: list[str] = field(default_factory=list)
    #: Options asked for that a model's family does not have, said out loud.
    not_applied: list[str] = field(default_factory=list)
    #: Why nothing was started, when the model could not have run on this card.
    refused: Optional[str] = None
    #: The model's share of the card and what it was sized for, for the record.
    plan: dict[str, Any] = field(default_factory=dict)
    #: The boot of the machine it was started in (`boot_id`), where the system says.
    boot_id: Optional[str] = None

    def pids(self) -> list[int]:
        found = [e["pid"] for e in self.engines if e.get("pid")]
        if self.proxy and self.proxy.get("pid"):
            found.append(self.proxy["pid"])
        return found


def served_name(directory: Path) -> str:
    """The name a model is served under: its repository, from the directory the fetch made.

    The fetch flattened `owner/name` to `owner__name` so that nothing a pool says can climb out
    of the models directory; this undoes exactly that and nothing more.
    """
    return directory.name.replace("__", "/", 1)


def complete_models(models_dir: Path) -> list[Path]:
    """Model directories whose every file has landed, in a stable order."""
    if not models_dir.is_dir():
        return []
    return sorted(
        path for path in models_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".") and is_complete(path)
    )


def size_of(directory: Path) -> int:
    return sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())


def amd_card_memory() -> list[int]:
    """The memory of each AMD card this machine was given, in bytes, from the kernel's files
    (D302) — as the agent's facts read it, with no program run. Empty where there is none, and on
    a machine with anything of NVIDIA's (`facts.nvidia_here`): there an AMD card is a processor's
    own graphics, not the card vLLM runs on, and an `nvidia-smi` that did not answer is no reason to
    size the set by it."""
    from . import facts

    probes = facts.Probes()
    if facts.nvidia_here(probes):
        return []
    return [size for card in facts.amd_cards_given(probes)
            if isinstance(size := card.get("memory_bytes"), int) and size > 0]


def card_memory_bytes(run: Callable[..., Any] = subprocess.run,
                      amd: Callable[[], list[int]] = amd_card_memory) -> Optional[int]:
    """The accelerator's memory — the smallest card's — from NVIDIA's driver; where it does not
    answer, from the kernel's files for the AMD cards this machine was given, so a start on AMD's
    cards (vLLM's ROCm image, D332) sizes each model's share as one on NVIDIA's does. None
    where neither says."""
    try:
        out = run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                  capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    sizes = [int(line.strip()) for line in (out or "").splitlines() if line.strip().isdigit()]
    if sizes:
        return min(sizes) * 1024 * 1024
    try:
        found = amd()
    except OSError:
        return None
    return min(found) if found else None


def card_devices(env: Mapping[str, str], run: Callable[..., Any] = subprocess.run) -> list[str]:
    """The cards to put a copy on: those the machine's own environment limits it to, or every
    card the driver lists — or none, where neither says, and one copy runs where CUDA puts it."""
    visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        return [d.strip() for d in visible.split(",") if d.strip()]
    try:
        out = run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                  capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip().isdigit()]


def cards_per_copy(env: Mapping[str, str]) -> int:
    """How many cards each copy of a model spans, as the pool's number says; one without it."""
    value = env.get(CARDS_PER_COPY, "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else 1


def card_groups(cards: Sequence[str], per_copy: int) -> tuple[list[Optional[str]], Optional[str]]:
    """Where each copy runs — a card, a group of cards, or None for "wherever CUDA puts it" —
    or why this machine's cards cannot be grouped this way.

    One card per copy keeps D107 exactly: several cards, a copy pinned to each; one or none
    known, a single unpinned copy. Several per copy needs the cards listed, and a whole number
    of groups: a card left over would be paid for and never used.
    """
    if per_copy == 1:
        return (list(cards) if len(cards) > 1 else [None]), None
    if per_copy not in SPLITS:
        return [], f"a model can be split across {', '.join(map(str, SPLITS))} cards, not {per_copy}"
    if not cards:
        return [], f"the models are to be split across {per_copy} cards and the driver lists none here"
    if len(cards) % per_copy:
        return [], (
            f"the models are to be split across {per_copy} cards and this machine has {len(cards)}, "
            f"which is not a whole number of groups of {per_copy}"
        )
    return [",".join(cards[i:i + per_copy]) for i in range(0, len(cards), per_copy)], None


def attention_heads(directory: Path) -> Optional[int]:
    """The model's attention heads, from its own configuration — or None if it does not say.
    A model built from a text model and another (vision, audio) keeps them under `text_config`."""
    try:
        config = json.loads((directory / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    for section in (config, config.get("text_config")):
        if isinstance(section, dict) and isinstance(section.get("num_attention_heads"), int):
            return section["num_attention_heads"]
    return None


def split_refusal(directories: Sequence[Path], per_copy: int) -> Optional[str]:
    """Why these models cannot be split across `per_copy` cards, if one of them cannot.

    vLLM gives each card an equal share of a model's attention heads, and refuses to start when
    they do not divide — after the machine has been rented and the weights fetched. Said here,
    before anything starts, the way a set that does not fit is. A model that does not state its
    heads is left to vLLM, which will say.
    """
    if per_copy == 1:
        return None
    for directory in directories:
        heads = attention_heads(directory)
        if heads is not None and heads % per_copy:
            return (
                f"{served_name(directory)} has {heads} attention heads, which do not divide "
                f"between {per_copy} cards; split it across fewer cards"
            )
    return None


def memory_plan(size: int, card_bytes: Optional[int], per_copy: int = 1) -> tuple[float, Optional[str]]:
    """The model's share of every card it runs on — the launcher's share — or why it cannot run on them.

    With the card's size known, the model needs its weights plus a cache reserve on each card: a
    model split across `per_copy` cards puts a 1/`per_copy` share of its weights on each, and still
    needs the reserve on each (D114). One whose need exceeds the launcher's share of the card is
    refused, with the arithmetic. Without the card's size, it is started and vLLM says.
    """
    if card_bytes is None:
        return TOTAL_MEMORY_SHARE, None
    need = int(size * WEIGHT_OVERHEAD / per_copy) + CACHE_RESERVE_BYTES
    usable = TOTAL_MEMORY_SHARE * card_bytes
    if need > usable:
        split = f", split across {per_copy} cards," if per_copy > 1 else ""
        return TOTAL_MEMORY_SHARE, (
            f"the model{split} needs {need / 1e9:.1f} GB on each card (its share of the weights plus a "
            f"{CACHE_RESERVE_BYTES / 1024**3:.0f} GiB cache reserve) and this card gives {usable / 1e9:.1f} GB; "
            f"a larger card, or the model split across more cards"
        )
    return TOTAL_MEMORY_SHARE, None


#: The pool's numbers that are the host's whole, to be split between its copies: the workers
#: the pool sends a host are for all its cards, and vLLM's limit is per process (D107).
SPLIT_BETWEEN_COPIES = {"GPM_VLLM_MAX_NUM_SEQS"}


def number_flags(env: Mapping[str, str], copies: int = 1, max_model_len: Optional[int] = None) -> list[str]:
    """The pool's numbers as flags. `max_model_len` is the model's own maximum, where it states
    one: the pool's length is held to it, never raised to it."""
    flags: list[str] = []
    for variable, flag in NUMBER_FLAGS:
        value = env.get(variable, "").strip()
        if value.isdigit():
            if variable in SPLIT_BETWEEN_COPIES and copies > 1:
                # Rounded up: a host of 13 on two cards runs 7 and 7, never 6 and 6.
                value = str(max(1, math.ceil(int(value) / copies)))
            if variable == MAX_MODEL_LEN and max_model_len is not None:
                value = str(min(int(value), max_model_len))
            flags += [flag, value]
    return flags


def asked_max_model_len(env: Mapping[str, str]) -> Optional[int]:
    """The longest sequence the pool asked every process for, or None where it asked for none."""
    value = env.get(MAX_MODEL_LEN, "").strip()
    return int(value) if value.isdigit() else None


def _json_object(path: Path) -> Optional[dict[str, Any]]:
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def _length(value: Any) -> Optional[float]:
    """A stated length, or None for anything that is not a positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    return value


def text_section(config: dict[str, Any]) -> dict[str, Any]:
    """The part of a model's configuration that describes its text model: the configuration
    itself, or the one section nested under a name vLLM looks under."""
    nested = [config[name] for name in TEXT_SECTIONS if isinstance(config.get(name), dict)]
    return nested[0] if len(nested) == 1 else config


def _rope_scaled(length: float, text: dict[str, Any]) -> float:
    """The length as vLLM scales it by the model's rotary-position scaling, if any.

    The same rule as vLLM's `_get_and_verify_max_len`: multiplied by the scaling's `factor`,
    except for scalings already counted in the stated length and for Gemma 3, whose stated
    length is already scaled; a `yarn` scaling multiplies the length it was trained at instead.
    """
    rope = text.get("rope_parameters") or text.get("rope_scaling")
    if not isinstance(rope, dict) or not rope or "gemma3" in str(text.get("model_type") or ""):
        return length
    # One scaling, or one per kind of attention layer.
    each = list(rope.values()) if all(isinstance(v, dict) for v in rope.values()) else [rope]
    factor: Any = 1.0
    for entry in each:
        kind = entry.get("rope_type") or entry.get("type") or "default"
        if kind in UNSCALED_ROPE:
            continue
        factor = entry.get("factor", factor)
        if kind == "yarn":
            trained = (_length(text.get("original_max_position_embeddings"))
                       or _length(entry.get("original_max_position_embeddings"))
                       or _length(text.get("max_position_embeddings")))
            length = trained or length
    return length * (_length(factor) or 1.0)


def runs_as_pooling(directory: Path, config: dict[str, Any]) -> bool:
    """Does vLLM v0.29.0 run this model as a pooling model — the only kind it holds to its
    tokenizer's length?

    The rule vLLM applies when the launcher names no runner, which it never does: a
    sentence-transformers model whose `modules.json` names a pooling module is one, whatever its
    architecture; otherwise the first architecture in `config.json` whose name ends in a suffix
    of `POOLING_BY_SUFFIX` decides — `…ForSequenceClassification` and an encoder's bare `…Model`
    pool, `…ForCausalLM` generates. A model naming none generates, as vLLM's default runner does.
    vLLM consults its registry of architectures before that table; for the encoders and
    generators it registers, the two agree.
    """
    try:
        modules = json.loads((directory / SENTENCE_TRANSFORMER_MODULES).read_text())
    except (OSError, ValueError):
        modules = None
    if isinstance(modules, list) and any(
        isinstance(module, dict) and module.get("type") == SENTENCE_TRANSFORMER_POOLING for module in modules
    ):
        return True
    architectures = config.get("architectures")
    for architecture in architectures if isinstance(architectures, list) else []:
        if not isinstance(architecture, str):
            continue
        for suffix, pooling in POOLING_BY_SUFFIX:
            if architecture.endswith(suffix):
                return pooling
    return False


def max_model_len_of(directory: Path) -> Optional[int]:
    """The longest sequence vLLM v0.29.0 will start this model with, from the model's own files —
    or None where they do not say, and vLLM takes whatever it is given.

    vLLM refuses to start a model with a `--max-model-len` above this, and the pool sends one
    number for every process: a text model's context, which Whisper's decoder (448) and many
    rerankers (512) are far below (D146). Read the way vLLM derives it (`_get_and_verify_max_len`
    in vllm/config/model.py): the smallest of the stated lengths in the text model's section,
    held to the tokenizer's own limit for a pooling model with absolute positions
    (`runs_as_pooling`) — never for one that generates — scaled as the model's rotary positions
    are, and replaced outright by a sentence-transformers model's own `max_seq_length`.

    It reads the files, not transformers' classes, so a length a class supplies only by default
    goes unseen. Missing a stated length makes the answer longer, which costs nothing: vLLM
    refuses a length too long exactly as it would have refused the pool's own number.
    """
    config = _json_object(directory / "config.json")
    if config is None:
        return None
    text = text_section(config)
    stated = [found for key in LENGTH_KEYS if (found := _length(text.get(key))) is not None]
    length: Optional[float] = min(stated) if stated else None
    if (named := _length(text.get("model_max_length"))) is not None:
        length = named
    if config.get("position_embedding_type") == "absolute" and runs_as_pooling(directory, config):
        tokenizer = _json_object(directory / "tokenizer_config.json") or {}
        if (limit := _length(tokenizer.get("model_max_length"))) is not None:
            length = limit if length is None else min(length, limit)
    if length is None:
        return None
    length = _rope_scaled(length, text)
    for name in SENTENCE_TRANSFORMER_FILES:
        encoder = _json_object(directory / name)
        if encoder:
            if "max_seq_length" in encoder and "do_lower_case" in encoder:
                length = _length(encoder["max_seq_length"]) or length
            break
    return int(length)



def family_of(directory: Path) -> Optional[str]:
    """The model's family, as its own configuration names it — or None if it does not."""
    try:
        found = json.loads((directory / "config.json").read_text()).get("model_type")
    except (OSError, ValueError, AttributeError):
        return None
    return found if isinstance(found, str) else None


def option_flags(options: Sequence[str], family: Optional[str]) -> tuple[list[str], list[str]]:
    """The flags for `options` on a model of `family`, and the options that do not apply to it.

    A name not in the table is refused, not skipped: the command line's own choices already
    stop one arriving, so reaching here with one is a bug worth hearing about.
    """
    flags: list[str] = []
    missing: list[str] = []
    for option in options:
        if option not in OPTIONS:
            raise ValueError(f"unknown option {option!r}; known: {sorted(OPTIONS)}")
        row = OPTIONS[option].get(family or "", OPTIONS[option].get("*"))
        if row is None:
            missing.append(option)
            continue
        flags += row
    return flags, missing


def _cmdline(pid: int) -> Optional[bytes]:
    """A process's command line: from /proc, where vLLM runs; elsewhere as the system's `ps` says
    it, so that what a test machine starts is recognised too (`platform.command_line`)."""
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        pass
    return host_platform.command_line(pid)


def _ours(pid: int, cmdline: Callable[[int], Optional[bytes]], models_dir: Path) -> bool:
    """Is this process one a launcher on this machine started for this models directory — an
    engine (`vllm serve <a model directory in it>`) or the router (`proxy --upstreams <its map>`)?
    A number from a file is only a number: it may be another machine's, brought with its models,
    or, after the machine restarted, any program's — the owner's own `vllm`, an editor open on a
    file named for it."""
    said = cmdline(pid)
    if not said:
        return False
    return is_engine(said, models_dir) or is_router(said, models_dir)


#: How long processes made to end (SIGKILL) are waited for until they are gone: the next start
#: sizes each engine's cache from the card's free memory, which a process not yet ended still holds.
GONE_WAIT_S = 15.0


def stop_previous(models_dir: Path, *, kill: Optional[Callable[[int, int], None]] = None,
                  alive: Optional[Callable[[int], bool]] = None, grace_s: float = 30.0,
                  cmdline: Optional[Callable[[int], Optional[bytes]]] = None,
                  boot: Optional[Callable[[], Optional[str]]] = None,
                  gone_s: float = GONE_WAIT_S) -> list[int]:
    """Stop what the last call started. A process already gone is not an error.

    Only a process that is still an engine or the router for this models directory by its own
    command line is signalled (`_ours`): a number in a file is only a number. On a machine
    its owner uses for other things too (D159), one restarted since has handed those numbers to
    the owner's own programs, and the next start — the agent's own, as it starts — would otherwise
    end them. Where the system says which boot this is (Linux), nothing recorded under another
    boot is signalled at all, whatever its number runs now.

    What an older launcher started is listed in the models directory, where it kept its state
    then: on a host upgraded in place those engines still hold the cards and ports. They are
    stopped too, by the same rule, since that file may equally have come from another machine
    with the models (D139)."""
    models_dir = Path(models_dir)
    cmdline = cmdline or _cmdline
    pids_file = state_dir_for(models_dir) / PIDS_FILE
    record = read_record(models_dir) or {}
    elsewhere = another_boot(record, (boot or boot_id)())
    if elsewhere:
        log.info("what the last start began was recorded before this machine restarted; nothing of it is signalled")
    signalled = dict(kill=kill, alive=alive, grace_s=grace_s, gone_s=gone_s)
    try:
        pids = [] if elsewhere else [int(p) for p in json.loads(pids_file.read_text())]
    except (OSError, ValueError, TypeError):
        pids = []
    try:
        older = [int(p) for p in json.loads((models_dir / PIDS_FILE).read_text())]
    except (OSError, ValueError, TypeError):
        older = []
    pids += [p for p in older if p not in pids]
    stopped = _stop([p for p in pids if _ours(p, cmdline, models_dir)], **signalled)
    pids_file.unlink(missing_ok=True)
    return stopped


def _alive_by_signal(pid: int, kill: Callable[[int, int], None] = os.kill) -> bool:
    try:
        kill(pid, 0)
        return True
    except OSError:
        return False


def _signal_group(pid: int, signum: int) -> None:
    """Signal a process the launcher started, with every process it started: each leads a session
    of its own (`start_new_session`), so its group is numbered as it is — an engine's own worker
    processes are in it. One that does not lead its group (never so, as started here) alone. A
    leader that has ended already leaves its group behind, still numbered as it was: that number
    goes to no other process while any process is in the group (as `platform.stop` relies on)."""
    try:
        leads = os.getpgid(pid) == pid
    except ProcessLookupError:
        leads = True
    except PermissionError:
        leads = False
    if leads:
        os.killpg(pid, signum)
    else:
        os.kill(pid, signum)


def _group_gone(pgid: int, proc: Path = Path("/proc")) -> bool:
    """Has every process in the group `pgid` ended? From /proc where there is one, where a process
    that has exited and that nobody reaps — in a container whose first process never does — is
    known for what it is, and has ended too: the group still answers a signal while it is there.
    Elsewhere, the system's own answer to a signal sent to the group."""
    if (proc / "self" / "stat").exists():
        try:
            entries = [entry for entry in proc.iterdir() if entry.name.isdigit()]
        except OSError:
            entries = []
        for entry in entries:
            try:
                # The state, the parent and the group follow the command name, in parentheses.
                fields = (entry / "stat").read_text().rpartition(")")[2].split()
            except OSError:
                continue  # gone meanwhile
            if len(fields) > 2 and fields[2] == str(pgid) and fields[0] not in ("Z", "X"):
                return False
        return True
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _stop(pids: Sequence[int], *, kill: Optional[Callable[[int, int], None]], alive: Optional[Callable[[int], bool]],
          grace_s: float, gone_s: float = GONE_WAIT_S) -> list[int]:
    """Ask each process — with its whole process group (`_signal_group`) — to end, give them
    `grace_s` together, then make those still there end, and wait up to `gone_s` until they have:
    what starts next sizes its cache from the memory these release. `kill` replaces the signalling
    (a test's), which then also answers whether a process is there."""
    own = kill is None or kill is os.kill
    signal_it = _signal_group if own else kill

    def is_alive(pid: int) -> bool:
        if alive is not None:
            return alive(pid)
        # The system's own answer, which knows an exited process nobody reaped is not running.
        return host_platform.alive(pid) if own else _alive_by_signal(pid, signal_it)

    def gone(pid: int) -> bool:
        return not is_alive(pid) and (not own or _group_gone(pid))

    stopped = []
    for pid in pids:
        if not is_alive(pid):
            continue
        try:
            signal_it(pid, signal.SIGTERM)
            stopped.append(pid)
        except OSError:
            continue
    deadline = time.monotonic() + grace_s
    while not all(gone(pid) for pid in stopped) and time.monotonic() < deadline:
        time.sleep(0.5)
    killed = []
    for pid in stopped:
        if not gone(pid):
            try:
                signal_it(pid, signal.SIGKILL)
                killed.append(pid)
            except OSError:
                pass
    deadline = time.monotonic() + gone_s
    while not all(gone(pid) for pid in killed) and time.monotonic() < deadline:
        time.sleep(0.1)
    return stopped


def agent_command() -> list[str]:
    """How this launcher's router runs the agent again: as this process was run. From the agent's archive or its `gpm-agent` program,
    that file; as a module (`python -m gpm_agent.cli`, as the agent that runs vLLM itself starts
    this, D159), the module again, under the same guard on where it imports from — its file alone
    is part of a package, and would not run."""
    main_module = sys.modules.get("__main__")
    spec = getattr(main_module, "__spec__", None)
    if spec is not None and spec.name == "gpm_agent.cli":
        guard = ["-I"] if sys.flags.isolated else ["-P"] if getattr(sys.flags, "safe_path", False) else []
        return [*guard, "-m", "gpm_agent.cli"]
    return [sys.argv[0]]


#: The program `--vllm` may name: a file of this name, inside the agent's engines directory.
VLLM_PROGRAM = "vllm"


def vllm_refusal(vllm: str, engines_dir: Path) -> Optional[str]:
    """Why `vllm` may not be run as vLLM here, or None. Only the program of a version the agent
    installed (D157): an absolute path to a file named `vllm` that is, links followed, inside the
    agent's engines directory. The pool never sends a path (D41); this holds even if something
    else on the machine one day did."""
    path = Path(vllm)
    if not path.is_absolute():
        return f"--vllm must be an absolute path, and {vllm!r} is not"
    if path.name != VLLM_PROGRAM:
        return f"--vllm names {path.name!r}; only a program named {VLLM_PROGRAM!r} is run as vLLM"
    root = os.path.realpath(engines_dir)
    real = os.path.realpath(path)
    if os.path.commonpath([root, real]) != root:
        return (
            f"--vllm {vllm} is not inside this agent's engines directory ({engines_dir}): only a "
            "version of vLLM the agent installed is run this way"
        )
    if not os.path.isfile(real):
        return f"--vllm {vllm} is not a file"
    return None


#: The most of `--models-from` read: a list of repository ids, a few hundred bytes in practice.
MODELS_FROM_MAX_BYTES = 1 << 20


def models_named(path: str) -> tuple[Optional[set[str]], Optional[str]]:
    """The model directories `--models-from` names, or why its file names none.

    The file is the agent's own, in its engine's directory, which its settings place (D159): a
    JSON list of the models the pool told it to hold, each a model repository id (`owner/name`,
    `modelhub.REPO_ID`) — exactly what the hub's fetch accepts before it makes a directory, and
    turned into that directory's name the same way (`modelhub.directory_for`). Anything else in it
    refuses the start. Nothing in it becomes a flag, an option or a path of its own: it only
    chooses among the directories the fetch already made (D41)."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MODELS_FROM_MAX_BYTES + 1)
    except OSError as exc:
        return None, f"--models-from {path} cannot be read: {exc.strerror or exc}"
    if len(raw) > MODELS_FROM_MAX_BYTES:
        return None, f"--models-from {path} is larger than {MODELS_FROM_MAX_BYTES} bytes"
    try:
        named = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None, f"--models-from {path} is not JSON"
    if not isinstance(named, list):
        return None, f"--models-from {path} is not a list of models"
    directories: set[str] = set()
    for repo in named:
        if not isinstance(repo, str) or len(repo) > 200 or not REPO_ID.fullmatch(repo):
            return None, f"--models-from {path} names {repo!r}, which is not a model repository id"
        directories.add(directory_for(".", repo).name)
    return directories, None


def launch(
    models_dir: str | Path,
    port: int,
    *,
    options: Sequence[str] = (),
    vllm: str = VLLM_PROGRAM,
    agent: Optional[str] = None,
    python: str = sys.executable,
    env: Optional[Mapping[str, str]] = None,
    popen: Callable[..., Any] = subprocess.Popen,
    kill: Optional[Callable[[int, int], None]] = None,
    alive: Optional[Callable[[int], bool]] = None,
    card_bytes: Optional[int] = None,
    probe_card: Callable[[], Optional[int]] = card_memory_bytes,
    devices: Optional[Sequence[str]] = None,
    probe_devices: Callable[[Mapping[str, str]], list[str]] = card_devices,
    cmdline: Callable[[int], Optional[bytes]] = _cmdline,
    only: Optional[Collection[str]] = None,
    boot: Optional[Callable[[], Optional[str]]] = None,
) -> Started:
    """Stop what ran before, then start vLLM for every complete model on disk — or, with `only`,
    for those of them whose directories it names (`--models-from`, `models_named`).

    Nothing on disk yet is the ordinary state of a machine that has just booted, and is not an
    error: this returns having started nothing, and is called again once the fetch has finished.

    `vllm` is the program each engine runs: `vllm` on the PATH, or a version the agent installed,
    which `main` has checked (`vllm_refusal`). `agent` is how the router runs the agent again
    (`agent_command`, where unnamed). `boot` says which boot of the machine this is (`boot_id`),
    recorded with the processes so that none is signalled once the machine has restarted.
    """
    models_dir = Path(models_dir).expanduser()
    state = state_dir_for(models_dir)
    host_platform.private_dir(state, parents=True, exist_ok=True)
    env = dict(os.environ if env is None else env)
    this_boot = (boot or boot_id)()
    stop_previous(models_dir, kill=kill, alive=alive, cmdline=cmdline, boot=lambda: this_boot)
    for name in LEGACY_STATE:
        (models_dir / name).unlink(missing_ok=True)
    (state / STARTED_FILE).unlink(missing_ok=True)

    started = Started(boot_id=this_boot)
    found = [d for d in complete_models(models_dir) if only is None or d.name in only]
    if not found:
        return started

    if len(found) > 1:
        # A machine holds one model: the first, and the rest said out loud rather than left to
        # fight over the same memory.
        started.skipped = [served_name(d) for d in found[1:]]
        log.warning("several models on disk, and a machine serves one; serving %s only", served_name(found[0]))
        found = found[:1]

    (directory,) = found
    name = served_name(directory)
    logs = state / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    size = size_of(directory)
    per_copy = cards_per_copy(env)
    # The smallest card, when they differ: every copy is planned for the card it might get.
    card = card_bytes if card_bytes is not None else probe_card()
    share, refused = memory_plan(size, card, per_copy)
    cards = list(devices) if devices is not None else probe_devices(env)
    # A copy on each card — or on each group of cards, for a model split across several (D114).
    placements, not_grouped = card_groups(cards, per_copy)
    refused = not_grouped or split_refusal(found, per_copy) or refused
    copies = len(placements)
    router = copies > 1
    # The model's own longest sequence, which the pool's one number is held to (D146).
    own = max_model_len_of(directory)
    asked = asked_max_model_len(env)
    started.plan = {
        "card_bytes": card,
        "cards": cards,
        "cards_per_copy": per_copy,
        "models": {name: {"weights_bytes": size}},
    }
    if asked is not None and own is not None and own < asked:
        # Recorded for the agent to report: the host serves this model shorter than the pool
        # asked, because the model goes no further.
        started.plan["models"][name]["max_model_len_capped"] = {"asked": asked, "applied": own}
        log.info("%s is started at --max-model-len %d, its own maximum; the pool asked for %d", name, own, asked)
    if refused:
        # Said where the agent reads it, so the pool hears the reason instead of watching
        # processes die one by one.
        started.refused = refused
        log.error("not starting vLLM: %s", refused)
        _record(models_dir, started)
        return started
    upstreams: dict[str, list[str]] = {}
    family = family_of(directory)
    extra, missing = option_flags(options, family)
    for option in missing:
        started.not_applied.append(f"{option} for {name} (family {family or 'unknown'})")
        log.warning("%s has no %s in its family (%s); started without it", name, option, family)

    for index, device in enumerate(placements):
        engine_port = port if not router else port + 1 + index
        argv = [
            vllm, "serve", str(directory),
            "--served-model-name", name,
            # Loopback, always: the pool reaches the machine through a forward, and binding
            # anything wider only exposes the engine (D77).
            "--host", "127.0.0.1",
            "--port", str(engine_port),
            "--gpu-memory-utilization", str(share),
            *(["--tensor-parallel-size", str(per_copy)] if per_copy > 1 else []),
            *number_flags(env, copies, own),
            *extra,
        ]
        log_path = logs / (f"{directory.name}.log" if device is None
                           else f"{directory.name}.card{device.replace(',', '-')}.log")
        engine = {"model": name, "port": engine_port, "memory_share": share,
                  "card": device, "pid": None, "argv": argv, "log": str(log_path)}
        started.engines.append(engine)
        upstreams.setdefault(name, []).append(f"http://127.0.0.1:{engine_port}")
        # The copies on separate cards start together: they share nothing.
        start_engine(engine, env, popen)

    itself = [agent] if agent else agent_command()
    if router:
        map_file = state / UPSTREAMS_FILE
        draft = map_file.with_suffix(".new")
        draft.write_text(json.dumps(upstreams, indent=2, sort_keys=True))
        draft.replace(map_file)
        argv = [python, *itself, "proxy", "--upstreams", str(map_file),
                "--host", "127.0.0.1", "--port", str(port)]
        out = open(logs / "proxy.log", "ab")
        process = popen(argv, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        started.proxy = {"port": port, "pid": getattr(process, "pid", None), "argv": argv}

    (state / PIDS_FILE).write_text(json.dumps(started.pids()))
    _record(models_dir, started)
    return started


def start_engine(engine: dict[str, Any], env: Mapping[str, str], popen: Callable[..., Any]) -> Any:
    """Start one planned engine — on its own card, if it has one — and note its process. Its log
    is kept across starts, so each start is marked in it first: the reason a start failed is read
    from after its own mark."""
    card = engine.get("card")
    process_env = dict(env) if card is None else {**env, "CUDA_VISIBLE_DEVICES": card}
    with open(engine["log"], "ab") as out:  # the process keeps its own copy
        out.write(f"\n{RUN_MARKER} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
        out.flush()
        process = popen(engine["argv"], stdout=out, stderr=subprocess.STDOUT, env=process_env,
                        start_new_session=True)
    engine["pid"] = getattr(process, "pid", None)
    return process


def stop(models_dir: str | Path, **kwargs: Any) -> list[int]:
    """Stop what the launcher last started here, and forget its record of it: nothing then runs,
    and nothing it started is a model that failed. For the agent that runs vLLM itself (D159), to
    switch versions or hand the port to another engine — run as `gpm-agent vllm-stop`, never in
    the agent's own process (D63)."""
    models_dir = Path(models_dir).expanduser()
    stopped = stop_previous(models_dir, **kwargs)
    (state_dir_for(models_dir) / STARTED_FILE).unlink(missing_ok=True)
    return stopped


def main_stop(args: Any) -> int:
    """`gpm-agent vllm-stop`: what the last `vllm-start` began, stopped."""
    stopped = stop(args.models_dir)
    print(f"gpm-agent vllm-stop: stopped {len(stopped)} process{'' if len(stopped) == 1 else 'es'}")
    return 0


def _record(models_dir: Path, started: Started) -> None:
    """What was started (or why nothing was), for the agent to read back."""
    record = {
        "at": time.time(),
        "boot_id": started.boot_id,
        "refused": started.refused,
        "plan": started.plan,
        "engines": [{k: v for k, v in e.items() if k != "argv"} for e in started.engines],
        "proxy": {k: v for k, v in started.proxy.items() if k != "argv"} if started.proxy else None,
    }
    target = state_dir_for(models_dir) / STARTED_FILE
    draft = target.with_suffix(".new")
    draft.write_text(json.dumps(record, indent=2))
    draft.replace(target)


def add_arguments(parser: Any) -> None:
    parser.add_argument("--models-dir", required=True, help="where the agent fetched the models")
    parser.add_argument("--port", type=int, required=True, help="the port the pool dials")
    parser.add_argument("--option", action="append", default=[], choices=sorted(OPTIONS),
                        help="a named option; each model gets it if its family has it (D100)")
    # The one way to name another program: a version of vLLM the agent installed, by its own
    # program, inside the agent's engines directory and nowhere else (D159). The agent passes it;
    # the pool never can, since nothing it says reaches this command line (D41).
    parser.add_argument("--vllm", default=None,
                        help="a version of vLLM this agent installed: its `vllm` program, inside the "
                             "agent's engines directory (`vllm` on the PATH if unset)")
    parser.add_argument("--engines-dir", default=None,
                        help="the agent's engines directory, where its owner moved it (engines_path); "
                             "the system's own place if unset")
    # Which of the models on disk to start: those the pool told the agent to hold, written by the
    # agent into its own engine directory (D159). Without it, every complete model on disk — a
    # rented host's, whose models directory holds only what it was bought for.
    parser.add_argument("--models-from", default=None,
                        help="a file the agent wrote: a JSON list of the models to start (model repository "
                             "ids), of those complete on disk; every complete model on disk if unset")


def add_stop_arguments(parser: Any) -> None:
    parser.add_argument("--models-dir", required=True, help="where the agent fetched the models")


def run_verb(verb: str, argv: Sequence[str]) -> int:
    """`gpm-agent vllm-start` or `vllm-stop`, with its arguments read here: the
    agent's command line hands them over unread, so that it need not import this module to build
    itself — it is also what `gpm-agent serve` runs, and the agent that answers the pool never
    imports this launcher (D63)."""
    parser = argparse.ArgumentParser(prog=f"gpm-agent {verb}")
    if verb == "vllm-start":
        add_arguments(parser)
        run = main
    elif verb == "vllm-stop":
        add_stop_arguments(parser)
        run = main_stop
    else:
        raise ValueError(f"{verb!r} is not one of the launcher's verbs")
    return run(parser.parse_args(list(argv)))


def main(args: Any) -> int:
    vllm = VLLM_PROGRAM
    if args.vllm is not None:
        engines = Path(args.engines_dir).expanduser() if args.engines_dir else host_platform.engines_dir()
        refused = vllm_refusal(args.vllm, engines)
        if refused:
            print(f"gpm-agent vllm-start: not started — {refused}")
            return 2
        vllm = args.vllm
    only = None
    if args.models_from is not None:
        only, refused = models_named(args.models_from)
        if refused:
            print(f"gpm-agent vllm-start: not started — {refused}")
            return 2
    started = launch(args.models_dir, args.port, options=args.option, vllm=vllm, only=only)
    if started.refused:
        print(f"gpm-agent vllm-start: not started — {started.refused}")
        return 1
    if not started.engines:
        print("gpm-agent vllm-start: no complete model on disk yet; nothing started")
        return 0
    for engine in started.engines:
        on = f", card {engine['card']}" if engine.get("card") is not None else ""
        print(f"started {engine['model']} on {engine['port']} (memory {engine['memory_share']}{on})")
    if started.proxy:
        print(f"started the router on {started.proxy['port']}")
    for name in started.skipped:
        print(f"not started: {name} (several models on disk, and a machine serves one)")
    for what in started.not_applied:
        print(f"not applied: {what}")
    for name, planned in started.plan.get("models", {}).items():
        if capped := planned.get("max_model_len_capped"):
            print(f"capped: {name} at --max-model-len {capped['applied']}, its own maximum "
                  f"(the pool asked for {capped['asked']})")
    return 0
