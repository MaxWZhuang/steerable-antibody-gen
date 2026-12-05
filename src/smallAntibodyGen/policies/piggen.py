"""The p-IgGen adapter: the pinned autoregressive paired-antibody language model behind the policy boundary.

Callers hand over :class:`~smallAntibodyGen.policies.base.AntibodySequence` objects. Native token ids (``<PAD>`` 0, the
residue table, the start sentinel ``"1"`` 23 and the end sentinel ``"2"`` 24) stay in this file.

Score (``ScoringMode.EXACT_AR``): the summed log-likelihood of the COMPLETE serialised sequence under the native causal LM,
conditional on the fixed start token,

    S(x) = sum_{t=0}^{L-2} [ z_{t, x_{t+1}} - logsumexp_k z_{t, k} ],     x = "1" + VH + VL + "2",    L = 2 + |VH| + |VL|,

with the softmax taken over ALL 26 native tokens. There is no token at the chain junction, nothing is truncated, the start token
has no likelihood term, and every residue and the terminal ``"2"`` contributes exactly once. ``edit_sites`` are annotations that
do not change the score; an edit to the sequence itself can change every later term. A 20-way softmax, a length average or a
score over the edit sites only would each be a different quantity.

Sampling (``sample``): teacher-forced, left to right over the template's edit sites in ascending SERIALISED position, whatever order
``edit_sites`` lists them in. At a site the model sees the prefix ``"1" + ...`` up to (not including) that position, so the fixed
residues before it and the residues already drawn are context and later fixed residues (and the whole light chain, for a heavy site)
are not. The 20 canonical logits are transformed once (``base.canonical_categorical``: allowed residues, temperature, nucleus) and
the residue is drawn from that distribution ``q``. ``proposal_log_probs`` is ``sum_j log q_j`` for the drawn sequence, exact for
the proposal that ran; ``log_probs`` is the model's own :meth:`score_sequences` value (``EXACT_AR``) of the returned sequences. An
importance weight ``exp(log_probs - proposal_log_probs)`` is only meaningful for a proposal whose support covers the target
(``top_p < 1`` truncates it), and nothing here corrects for that.

Representation: the final normalised GPT-NeoX hidden state (the input of the LM head) of the complete unmasked serialisation.
Pooled output is the mean over positions ``0 .. L-1`` of each row alone (both sentinels included); per-residue output is
``hidden[1 : L-1]`` (``len(VH) + len(VL)`` rows, heavy then light).

Loading. :func:`load_pinned_piggen` is offline and fails closed: the tracked release manifest is the authority (revision, byte
sizes and SHA-256 of all seven files), competing weight or adapter files beside ``model.safetensors`` are refused before anything
is deserialised, the tokenizer is validated as JSON (never through ``AutoTokenizer``), the raw config is checked against the
audited release, and the native state is preflighted and loaded strictly. ``transformers`` and ``safetensors`` are imported only
inside the functions that need them, so importing this module (or the registry) never imports either.

The release's ``config.json`` ships ``bos_token_id = 0`` and ``eos_token_id = 2``; 0 is ``<PAD>`` and 2 is the residue R. Those
values are asserted as known-defective metadata and are NEVER used: this adapter takes its start and end ids from the validated
vocabulary.
"""
from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import torch

from ..experiments.her2_data import CANONICAL
from ..experiments.her2_routes_conditions import unconditioned_vocabulary
from ..experiments.her2_routes_serial import HEAVY, LIGHT
from ..models.dplm_policy import _positive_int, state_tensors_digest
from .base import (
    AntibodyPolicy, AntibodySequence, ModelLineage, PolicyCapabilities, SampledSequences, ScoreDirection, ScoredSequences,
    ScoringMode, UnsupportedCapability, allowed_mask, batched_readout, canonical_categorical, checked_sample_request, digest,
    draw_categorical, inference_scope, require_preserved, sampling_generator, substitute_sites,
)

PIGGEN_REPO = "ollieturnbull/p-IgGen"
PIGGEN_REVISION = "0e5c4ed4e4c6bed0a0c7e56ad6fa24c63ed56023"
#: The tracked release manifest: the trust anchor for the seven release files. (The retrieval record that sits beside the weights
#: supplies no trust anchor.) A module constant so a test can point it at a controlled pin.
PIGGEN_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "specs" / "benchmarks" / "piggen_backbone.json"
RELEASE_FILES = ("README.md", "config.json", "generation_config.json", "model.safetensors", "special_tokens_map.json",
                 "tokenizer.json", "tokenizer_config.json")
WEIGHTS_FILE = "model.safetensors"
_LOADED_FILES = ("config.json", "tokenizer.json", WEIGHTS_FILE)

PIGGEN_PARAMETERS = 22_097_408
#: Release dimensions. A mismatch means a different model; the response is to stop, not to coerce.
PIGGEN_ARCHITECTURE = {"num_hidden_layers": 4, "num_attention_heads": 8, "hidden_size": 768, "intermediate_size": 2048,
                       "vocab_size": 26, "max_position_embeddings": 400}
#: The other pinned settings of the release config, required when ``expect_architecture`` is true.
PIGGEN_PINNED_SETTINGS = {"attention_bias": True, "hidden_act": "gelu", "layer_norm_eps": 1e-05, "rope_scaling": None,
                          "rotary_emb_base": 10000, "rotary_pct": 0.25, "use_parallel_residual": True,
                          "tie_word_embeddings": False}
PIGGEN_DROPOUT_KEYS = ("hidden_dropout", "attention_dropout")
#: Known-defective shipped metadata (0 is ``<PAD>``, 2 is the residue R): asserted so that an upstream fix is noticed, never used.
PIGGEN_SENTINEL_DEFECT = {"bos_token_id": 0, "eos_token_id": 2}

PAD_TOKEN, START_TOKEN, END_TOKEN = "<PAD>", "1", "2"
VOCABULARY_SIZE = 26
#: The audited vocabulary of the pinned revision (reference/evidence/piggen-release-audit-2026-09-14.json).
PIGGEN_AUDITED_VOCABULARY = {
    "<PAD>": 0, "A": 1, "R": 2, "N": 3, "D": 4, "B": 5, "C": 6, "E": 7, "Q": 8, "Z": 9, "G": 10, "H": 11, "I": 12, "L": 13,
    "K": 14, "M": 15, "F": 16, "P": 17, "S": 18, "T": 19, "W": 20, "Y": 21, "V": 22, "1": 23, "2": 24, "3": 25,
}
_REQUIRED_IDS = {PAD_TOKEN: 0, "R": 2, START_TOKEN: 23, END_TOKEN: 24}

#: Weight or adapter files that could be loaded INSTEAD of (or merged with) the verified ``model.safetensors``. Matched on the
#: lower-cased name; the one permitted name is the exact, case-sensitive ``model.safetensors``.
_COMPETING_WEIGHT_PATTERNS = (
    "*.safetensors", "*.safetensors.index.json", "*.bin", "*.bin.index.json", "*.pt", "*.pth",
    "tf_model*.h5", "tf_model*.h5.index.json",
    "flax_model*.msgpack", "flax_model*.msgpack.index.json",
    "adapter_config.json", "adapter_model.*",
)

SAMPLING_METHOD = "piggen_teacher_forced/v1"
CHECKPOINT_FORMAT = "piggen-policy/1"
PROVENANCE_SCHEMA = "piggen-release/1"
SCORE_DETAIL = ("Full-sequence log P(VH [VL] 2 | 1), summed over all residue and terminal targets with the native 26-token "
                "softmax. edit_sites are annotations.")
_SENTINEL_NOTE = "the release config's bos/eos ids are known-defective metadata (0 is <PAD>, 2 is R): recorded, never used"
_CHECKPOINT_KEYS = ("format", "policy", "base_provenance", "lineage", "condition_vocabulary", "effective_config",
                    "effective_config_sha256", "state_sha256")
_DECLARED_KEYS = ("model_type", "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
                  "hidden_act", "attention_dropout", "hidden_dropout", "max_position_embeddings", "layer_norm_eps",
                  "use_parallel_residual", "attention_bias", "tie_word_embeddings")


class PinnedPIgGen(NamedTuple):
    """What :func:`load_pinned_piggen` returns: the native model, the validated vocabulary and the release provenance."""

    model: torch.nn.Module
    vocab: dict
    provenance: dict


# -- small strict helpers --------------------------------------------------------------------------------------------------------

def _plain(value):
    """``value`` as plain finite JSON data (detached from any live object), or a ``ValueError`` naming what could not be bound."""
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"the configuration must be finite JSON data: {error}") from None


def _json_equal(left, right) -> bool:
    try:
        return digest(left) == digest(right)
    except (TypeError, ValueError):
        return False


def _strict_json(data: bytes, what: str):
    """UTF-8 JSON with no repeated key and no non-finite number."""
    def pairs(items):
        keys = [key for key, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{what} repeats a key")
        return dict(items)

    def constant(token):
        raise ValueError(f"{what} holds the non-finite number {token}")

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{what} is not valid UTF-8 JSON: {error}") from None


def _checked_budget(label: str, value):
    if value is None:
        return None
    checked = _positive_int(value)
    if checked is None:
        raise ValueError(f"{label} must be None or a positive integer (not a bool, float or text), got {value!r}")
    return checked


def _checked_lineage(given) -> ModelLineage:
    """The caller's provenance for ``none`` / ``full``. This wrapper implements and verifies no adapter state, so a ``lora`` /
    ``reft`` claim, or a merged-from-LoRA one, is refused instead of recorded as something it cannot show."""
    lineage = ModelLineage() if given is None else given
    if not isinstance(lineage, ModelLineage):
        raise ValueError(f"lineage is a ModelLineage or None, got {type(lineage).__name__}")
    if lineage.adapter_kind in ("lora", "reft") or lineage.merged_from_lora:
        raise ValueError(f"the lineage says adapter_kind={lineage.adapter_kind!r}, merged_from_lora={lineage.merged_from_lora}, but this "
                         "wrapper has no adapter state to verify: only 'none' or 'full' can be recorded for it")
    return lineage


def _is_native_model(model) -> bool:
    """A ``transformers`` ``GPTNeoXForCausalLM`` (judged by class name, so no import is needed to ask)."""
    named = any(cls.__name__ == "GPTNeoXForCausalLM" and cls.__module__.startswith("transformers.") for cls in type(model).__mro__)
    return named and hasattr(model, "gpt_neox") and hasattr(model, "embed_out")


# -- vocabulary, tokenizer and config validation ----------------------------------------------------------------------------------

def validate_vocabulary(vocab, *, release: bool = False) -> dict:
    """The token map as an owned plain dict, or a ``ValueError``.

    Exactly 26 distinct integer ids covering ``0..25``, every one of the 20 canonical residues, and the exact assignments
    ``<PAD> = 0``, ``R = 2``, ``"1" = 23``, ``"2" = 24``. ``release=True`` additionally requires the audited map of the pinned revision."""
    if not isinstance(vocab, Mapping):
        raise ValueError(f"the vocabulary is a mapping of token to id, got {type(vocab).__name__}")
    items = {}
    for token, index in vocab.items():
        if not (isinstance(token, str) and token):
            raise ValueError(f"vocabulary token {token!r} is not nonempty text")
        if type(index) is not int:
            raise ValueError(f"vocabulary token {token!r} has id {index!r}: ids are integers")
        items[token] = index
    if len(items) != VOCABULARY_SIZE:
        raise ValueError(f"the vocabulary needs exactly {VOCABULARY_SIZE} tokens, found {len(items)}")
    if sorted(items.values()) != list(range(VOCABULARY_SIZE)):
        raise ValueError(f"the vocabulary ids must be {VOCABULARY_SIZE} distinct integers covering 0..{VOCABULARY_SIZE - 1}")
    missing = [residue for residue in CANONICAL if residue not in items]
    if missing:
        raise ValueError(f"the vocabulary lacks canonical residues {missing}")
    for token, expected in _REQUIRED_IDS.items():
        if items.get(token) != expected:
            raise ValueError(f"token {token!r} must have id {expected}, found {items.get(token)!r}")
    if release and items != PIGGEN_AUDITED_VOCABULARY:
        raise ValueError("the vocabulary is not the audited vocabulary of the pinned p-IgGen revision")
    return items


def validate_tokenizer_document(document, *, release: bool = False) -> dict:
    """Validate ``tokenizer.json`` directly and return its token map. The released tokenizer is a ByteLevel BPE with an EMPTY merge
    table, so it is character-level in fact; this adapter maps characters to ids itself and never goes through a tokenizer class."""
    model = document.get("model") if isinstance(document, Mapping) else None
    if not isinstance(model, Mapping):
        raise ValueError("tokenizer.json has no 'model' object")
    if model.get("type") != "BPE":
        raise ValueError(f"tokenizer.json model.type must be 'BPE', found {model.get('type')!r}")
    merges = model.get("merges")
    if not (isinstance(merges, list) and merges == []):
        raise ValueError("tokenizer.json model.merges must be an empty list: the released tokenizer is character-level, and merges "
                         "would make a character map wrong")
    return validate_vocabulary(model.get("vocab"), release=release)


def validate_config_document(raw, *, expect_architecture: bool) -> None:
    """Check the RAW ``config.json`` (before any model exists). The class, the vocabulary size and the known-defective sentinel metadata
    are always checked. ``expect_architecture`` adds the release dimensions, zero dropout, untied embeddings and the other pinned settings."""
    if not isinstance(raw, Mapping):
        raise ValueError("config.json is not a JSON object")
    if raw.get("model_type") != "gpt_neox":
        raise ValueError(f"config.json model_type must be 'gpt_neox', found {raw.get('model_type')!r}")
    if raw.get("architectures") != ["GPTNeoXForCausalLM"]:
        raise ValueError(f"config.json architectures must be ['GPTNeoXForCausalLM'], found {raw.get('architectures')!r}")
    for key, expected in PIGGEN_SENTINEL_DEFECT.items():
        if type(raw.get(key)) is not int or raw[key] != expected:
            raise ValueError(f"config.json {key} must be the shipped {expected} (known-defective metadata that this adapter never uses); "
                             f"found {raw.get(key)!r}: the release changed")
    if type(raw.get("vocab_size")) is not int or raw["vocab_size"] != VOCABULARY_SIZE:
        raise ValueError(f"config.json vocab_size must be {VOCABULARY_SIZE}, found {raw.get('vocab_size')!r}")
    if not expect_architecture:
        return
    for key, expected in PIGGEN_ARCHITECTURE.items():
        if type(raw.get(key)) is not int or raw[key] != expected:
            raise ValueError(f"config.json {key} must be {expected} for the pinned release, found {raw.get(key)!r}")
    for key in PIGGEN_DROPOUT_KEYS:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != 0:
            raise ValueError(f"config.json {key} must be 0.0 for the pinned release, found {value!r}")
    for key, expected in PIGGEN_PINNED_SETTINGS.items():
        value = raw.get(key)
        # ``True`` is not ``1``: a boolean setting must stay a boolean, and a number must not be a boolean.
        if isinstance(value, bool) != isinstance(expected, bool) or value != expected:
            raise ValueError(f"config.json {key} must be {expected!r} for the pinned release, found {value!r}")


# -- release verification ---------------------------------------------------------------------------------------------------------

def _load_release_pins() -> tuple:
    """``({file name: (size, sha256)}, sha256 of the manifest bytes)`` from the tracked manifest, which must pin the expected
    revision and exactly the seven release files."""
    path = Path(PIGGEN_MANIFEST_PATH)
    data = path.read_bytes()
    document = _strict_json(data, f"the release manifest {path}")
    if not isinstance(document, Mapping) or document.get("release_version") != PIGGEN_REVISION:
        found = document.get("release_version") if isinstance(document, Mapping) else None
        raise ValueError(f"the release manifest pins revision {found!r}, not {PIGGEN_REVISION}")
    entries = document.get("files")
    if not isinstance(entries, list):
        raise ValueError("the release manifest has no file list")
    pins = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError(f"a release manifest file entry is an object, got {entry!r}")
        relative, size, sha = entry.get("relative_path"), entry.get("size_bytes"), entry.get("sha256")
        prefix, _, name = relative.partition("/") if isinstance(relative, str) else ("", "", "")
        if prefix != "piggen" or name not in RELEASE_FILES or name in pins:
            raise ValueError(f"the release manifest lists {relative!r}; it must list each of piggen/{list(RELEASE_FILES)} exactly once")
        if type(size) is not int or size < 0:
            raise ValueError(f"the release manifest size for {name} is {size!r}, not a nonnegative integer")
        if not (isinstance(sha, str) and len(sha) == 64 and set(sha) <= set("0123456789abcdef")):
            raise ValueError(f"the release manifest sha256 for {name} is {sha!r}, not 64 lowercase hex digits")
        pins[name] = (size, sha)
    if set(pins) != set(RELEASE_FILES):
        raise ValueError(f"the release manifest lacks {sorted(set(RELEASE_FILES) - set(pins))}")
    return pins, digest(document)


def _read_release_file(directory: Path, name: str) -> bytes:
    try:
        return (directory / name).read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(f"{directory} has no {name}") from None


def _describe(data: bytes) -> dict:
    return {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _refuse_competing_weights(directory: Path) -> None:
    """Fail closed when any unpinned weight or adapter file sits beside ``model.safetensors``, with or without manifest verification.

    Matching is case-insensitive on the lower-cased name, so the answer does not depend on the filesystem's case rules; the only
    permitted weights name is the exact, case-sensitive ``model.safetensors``. Ordinary metadata files are allowed."""
    competing = sorted(entry.name for entry in directory.iterdir()
                       if entry.name != WEIGHTS_FILE
                       and any(fnmatch.fnmatchcase(entry.name.lower(), pattern) for pattern in _COMPETING_WEIGHT_PATTERNS))
    if competing:
        raise ValueError(f"{directory} contains unpinned weight or adapter file(s) {competing} beside {WEIGHTS_FILE}; refusing to load, "
                         "because they could be used (or merged) instead of the verified checkpoint")


# -- native model ---------------------------------------------------------------------------------------------------------------

def _build_native_model(raw: Mapping):
    """The native ``GPTNeoXForCausalLM`` for a validated raw config (``transformers`` is imported HERE, not at module import).
    The random initialisation is overwritten by the strict load and does not touch the caller's global RNG."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    config = GPTNeoXConfig.from_dict(copy.deepcopy(dict(raw)))
    if config.model_type != "gpt_neox":
        raise ValueError(f"the configuration resolved to model_type {config.model_type!r}")
    for key in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
                "max_position_embeddings"):
        if key in raw and getattr(config, key) != raw[key]:
            raise ValueError(f"transformers resolved {key} to {getattr(config, key)!r}, but config.json says {raw[key]!r}")
    with torch.random.fork_rng(devices=[]):
        model = GPTNeoXForCausalLM(config)
    return model.float()


def _read_state(data: bytes) -> dict:
    """The tensors of an in-memory safetensors file (``safetensors`` is imported HERE)."""
    from safetensors.torch import load
    try:
        return dict(load(data))
    except MemoryError:
        raise
    except Exception as error:                                   # the native reader's own exception type is not a ValueError
        raise ValueError(f"{WEIGHTS_FILE} cannot be deserialized: {error}") from error


def _preflight_state(model: torch.nn.Module, state: Mapping) -> None:
    """The complete native state schema, checked before a single tensor is copied: key set, shapes and float32 dtype."""
    expected = model.state_dict()
    missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(f"{WEIGHTS_FILE} does not match the native state: missing {missing[:6]}, unexpected {unexpected[:6]}")
    for name, tensor in expected.items():
        got = state[name]
        if not isinstance(got, torch.Tensor):
            raise ValueError(f"state entry {name} is {type(got).__name__}, not a tensor")
        if got.dtype != torch.float32:
            raise ValueError(f"state entry {name} has dtype {got.dtype}, expected torch.float32")
        if tuple(got.shape) != tuple(tensor.shape):
            raise ValueError(f"state entry {name} has shape {tuple(got.shape)}, the native model expects {tuple(tensor.shape)}")


def load_pinned_piggen(weights_dir, *, device="cpu", expect_architecture: bool = True, verify_manifest: bool = True) -> PinnedPIgGen:
    """Verify, then strictly load the pinned p-IgGen release from ``weights_dir`` (which directly holds ``config.json``,
    ``tokenizer.json`` and ``model.safetensors``). Never downloads, never random-initialises the returned weights.

    Order: competing weight or adapter files are refused (always) -> with ``verify_manifest`` all seven files are checked against
    the tracked manifest (revision, byte size, SHA-256), each file read ONCE so the bytes verified are the bytes used -> the
    tokenizer is validated as JSON -> the raw config is checked -> only then is the native model built, the state preflighted and
    loaded with ``strict=True``. ``expect_architecture=False`` relaxes the release dimensions and the parameter count (tiny fixtures);
    the vocabulary, sentinel, class and strict-state checks still apply. ``verify_manifest=False`` is an explicit bypass and yields
    provenance that says it is unverified."""
    if type(expect_architecture) is not bool or type(verify_manifest) is not bool:
        raise ValueError("expect_architecture and verify_manifest are True or False")
    directory = Path(weights_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory} is not a directory")
    target = torch.device(device)
    _refuse_competing_weights(directory)
    pins = manifest_sha = None
    contents, observed = {}, {}
    if verify_manifest:
        pins, manifest_sha = _load_release_pins()
        for name in RELEASE_FILES:
            data = _read_release_file(directory, name)
            description = _describe(data)
            size, sha = pins[name]
            if description["size_bytes"] != size:
                raise ValueError(f"{name} is {description['size_bytes']} bytes, the release pin says {size}")
            if description["sha256"] != sha:
                raise ValueError(f"{name} has sha256 {description['sha256']}, the release pin says {sha}")
            observed[name] = description
            if name in _LOADED_FILES:
                contents[name] = data
    else:
        for name in _LOADED_FILES:
            contents[name] = _read_release_file(directory, name)
            observed[name] = _describe(contents[name])
    raw = _strict_json(contents["config.json"], "config.json")
    vocab = validate_tokenizer_document(_strict_json(contents["tokenizer.json"], "tokenizer.json"), release=expect_architecture)
    validate_config_document(raw, expect_architecture=expect_architecture)
    model = _build_native_model(raw)
    total = int(sum(parameter.numel() for parameter in model.parameters()))
    if expect_architecture and total != PIGGEN_PARAMETERS:
        raise ValueError(f"the native model has {total} parameters, the pinned release has {PIGGEN_PARAMETERS}")
    state = _read_state(contents[WEIGHTS_FILE])
    _preflight_state(model, state)
    model.load_state_dict(state, strict=True)
    model.to(target)
    model.eval()
    provenance = {
        "schema": PROVENANCE_SCHEMA, "repo": PIGGEN_REPO, "verified": verify_manifest,
        "revision": PIGGEN_REVISION if verify_manifest else None, "manifest_sha256": manifest_sha, "files": observed,
        "weights_sha256": observed[WEIGHTS_FILE]["sha256"], "parameters": total, "expect_architecture": expect_architecture,
        "verification": ("every one of the seven release files matched the tracked pin" if verify_manifest else
                         "UNVERIFIED: manifest verification was explicitly disabled; the files are recorded as read and are not "
                         "known to be the pinned release"),
    }
    return PinnedPIgGen(model=model, vocab=vocab, provenance=provenance)


# -- live identity ---------------------------------------------------------------------------------------------------------------

def _is_derived_cache(name: str) -> bool:
    """A buffer a rotary implementation DERIVES lazily during a forward (``cos_cached``, ``cached_*``): incidental occupancy."""
    last = name.rsplit(".", 1)[-1]
    return last.startswith("cached_") or last.endswith("_cached")


def _byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Inclusive-exclusive byte interval ``[lo, hi)`` spanned by a non-empty dense tensor's elements."""
    lo = t.data_ptr()
    if t.ndim == 0:
        return lo, lo + t.element_size()
    max_elem_offset = sum((dim - 1) * stride for dim, stride in zip(t.shape, t.stride()) if dim > 0)
    return lo, lo + (max_elem_offset + 1) * t.element_size()


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two dense tensors are the same object OR overlap in live element memory (distinguishing true aliases
    from disjoint slices of a shared flat buffer such as ``torch.nn.utils.vector_to_parameters``)."""
    if a is b:
        return True
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return False
    a_lo, a_hi = _byte_span(a)
    b_lo, b_hi = _byte_span(b)
    return a_lo < b_hi and b_lo < a_hi


def _require_causal(model) -> None:
    """Refuse bidirectional attention: EXACT_AR scoring requires strictly causal attention in outer config, backbone config, and every layer."""
    if not bool(getattr(model.config, "is_causal", True)):
        raise ValueError("p-IgGen EXACT_AR requires causal attention (config.is_causal=True), found is_causal=False")
    backbone_cfg = getattr(model.gpt_neox, "config", None)
    if backbone_cfg is not None and not bool(getattr(backbone_cfg, "is_causal", True)):
        raise ValueError("p-IgGen EXACT_AR requires causal attention (gpt_neox.config.is_causal=True), found is_causal=False")
    for index, layer in enumerate(model.gpt_neox.layers):
        attention = layer.attention
        if not bool(getattr(attention, "is_causal", True)):
            raise ValueError(f"layer {index} attention has is_causal=False; p-IgGen EXACT_AR requires strictly causal attention")


def _executed_architecture(model) -> dict:
    """What the modules that actually RUN say about themselves, checked against what the config declares. A value the live modules
    contradict is a ``ValueError``: the identity would otherwise describe a configuration the scorer does not read."""
    config, backbone = model.config, model.gpt_neox
    _require_causal(model)
    declared = {key: value for key, value in config.to_dict().items() if key in _DECLARED_KEYS}
    declared["is_causal"] = bool(getattr(config, "is_causal", True))
    layers = list(backbone.layers)
    if not layers:
        raise ValueError("the model has no transformer layers")
    hidden = int(backbone.embed_in.embedding_dim)
    live = {"num_hidden_layers": len(layers), "hidden_size": hidden, "vocab_size": int(backbone.embed_in.num_embeddings),
            "intermediate_size": int(layers[0].mlp.dense_h_to_4h.out_features)}
    for key, value in live.items():
        if declared.get(key) != value:
            raise ValueError(f"the live modules have {key}={value}, the config declares {declared.get(key)!r}")
    if int(model.embed_out.in_features) != hidden or int(model.embed_out.out_features) != live["vocab_size"]:
        raise ValueError("the output projection does not match the embedding table")
    tied = _shares_storage(model.embed_out.weight, backbone.embed_in.weight)
    if bool(declared.get("tie_word_embeddings", False)) != tied:
        raise ValueError(f"the config declares tie_word_embeddings={declared.get('tie_word_embeddings')!r}, the live output projection "
                         f"{'shares storage with' if tied else 'is distinct from'} the input embedding")
    heads = int(declared["num_attention_heads"])
    per_layer = []
    for index, layer in enumerate(layers):
        attention = layer.attention
        head_size = getattr(attention, "head_size", None)
        if head_size is not None and int(head_size) * heads != hidden:
            raise ValueError(f"layer {index} has head size {head_size}; {heads} heads of that width do not make hidden size {hidden}")
        parallel = getattr(layer, "use_parallel_residual", None)
        if parallel is not None and bool(parallel) != bool(declared.get("use_parallel_residual")):
            raise ValueError(f"layer {index} runs use_parallel_residual={parallel}, the config declares {declared.get('use_parallel_residual')!r}")
        scaling = getattr(attention, "scaling", None)
        per_layer.append({"head_size": None if head_size is None else int(head_size),
                          "scaling": None if scaling is None else float(scaling),
                          "is_causal": bool(getattr(attention, "is_causal", True)),
                          "rotary_ndims": getattr(attention, "rotary_ndims", None),
                          "qkv_bias": attention.query_key_value.bias is not None, "parallel_residual": parallel})
    return _plain({
        "declared": declared, "live": live, "tied_embeddings": tied, "layers": per_layer,
        "dropout": {name: float(module.p) for name, module in model.named_modules() if isinstance(module, torch.nn.Dropout)},
        "layer_norm_eps": {name: float(module.eps) for name, module in model.named_modules() if isinstance(module, torch.nn.LayerNorm)},
        "activation": type(getattr(layers[0].mlp, "act", None)).__name__,
        "rotary": {name: {"rope_type": getattr(module, "rope_type", None), "attention_scaling": getattr(module, "attention_scaling", None)}
                   for name, module in model.named_modules() if "rotary" in type(module).__name__.lower()},
    })


class PIgGenPolicy(AntibodyPolicy):
    """The pinned p-IgGen causal LM as an unconditioned, paired, variable-length exact-likelihood policy."""

    name = "piggen"

    def __init__(self, model, vocab, *, max_positions: int | None = None, lineage: ModelLineage | None = None,
                 provenance: Mapping | None = None, score_batch_size: int | None = 64):
        if not _is_native_model(model):
            raise ValueError(f"a p-IgGen policy wraps a native transformers GPTNeoXForCausalLM, got {type(model).__name__}")
        self.vocab = validate_vocabulary(vocab)
        config = model.config
        limit = _positive_int(getattr(config, "max_position_embeddings", None))
        if limit is None:
            raise ValueError("the model declares no positive max_position_embeddings")
        size = int(config.vocab_size)
        if not (size == len(self.vocab) == int(model.gpt_neox.embed_in.num_embeddings) == int(model.embed_out.out_features)):
            raise ValueError(f"the model's vocabulary size does not match the {len(self.vocab)}-token map")
        self._lineage = _checked_lineage(lineage)
        if provenance is None:
            provenance = {"schema": PROVENANCE_SCHEMA, "repo": None, "verified": False, "revision": None, "manifest_sha256": None,
                          "files": {}, "weights_sha256": None, "parameters": int(sum(p.numel() for p in model.parameters())),
                          "expect_architecture": None,
                          "verification": "UNVERIFIED: an in-memory model was handed to the policy; its origin is not recorded"}
        elif not isinstance(provenance, Mapping):
            raise ValueError(f"provenance is a mapping or None, got {type(provenance).__name__}")
        self.provenance = _plain(dict(provenance))
        #: The position limit of the model, and the (possibly tighter) cap this policy enforces: nothing is silently truncated.
        self.position_limit = limit
        if max_positions is None:
            self.max_positions = limit
        else:
            budget = _positive_int(max_positions)
            if budget is None:
                raise ValueError(f"max_positions must be a positive integer (not a bool, float or text), got {max_positions!r}")
            if budget > limit:
                raise ValueError(f"max_positions {budget} is more than the model's {limit} positions: a caller may only tighten it")
            self.max_positions = budget
        #: At most this many sequences go through the model in one forward (``None``: the whole batch). A chunk size changes no score
        #: beyond float32 rounding, so it is not part of the identity.
        self.score_batch_size = _checked_budget("score_batch_size", score_batch_size)
        _require_causal(model)
        self.model = model

    @classmethod
    def from_pretrained_dir(cls, weights_dir, *, device="cpu", max_positions: int | None = None, lineage: ModelLineage | None = None,
                            score_batch_size: int | None = 64) -> "PIgGenPolicy":
        """The production factory: verified, offline loading of the pinned release (full architecture check, manifest verified).
        The cheap arguments are checked BEFORE the weights are read."""
        _checked_lineage(lineage), _checked_budget("max_positions", max_positions), _checked_budget("score_batch_size", score_batch_size)
        loaded = load_pinned_piggen(weights_dir, device=device)
        return cls(loaded.model, loaded.vocab, max_positions=max_positions, lineage=lineage, provenance=loaded.provenance,
                   score_batch_size=score_batch_size)

    # -- declared properties ------------------------------------------------------------------
    @property
    def capabilities(self) -> PolicyCapabilities:
        return PolicyCapabilities(
            family="ar_causal", default_scoring_mode=ScoringMode.EXACT_AR, supports_exact_logprob=True, supports_bf16=False,
            supports_conditions=False, supports_paired=True, supports_variable_length=True, supports_sampling=True,
            supports_representation=True)

    @property
    def lineage(self) -> ModelLineage:
        return self._lineage

    def condition_vocabulary(self) -> Mapping:
        return unconditioned_vocabulary()

    def _device(self) -> torch.device:
        return self.model.gpt_neox.embed_in.weight.device

    # -- identity -----------------------------------------------------------------------------------
    def state_sha256(self) -> str:
        """The FULL live state: every parameter and persistent buffer, the output head included. The hash of the release file is base
        provenance (``effective_config``), a separate field from the hash of the live tensors."""
        return state_tensors_digest(self.model.state_dict())

    def effective_config(self) -> dict:
        """Everything OTHER than the persistent tensors that decides what this policy scores or reads out, from the LIVE model.

        Excluded on purpose: the device, ``score_batch_size`` (a chunk size), transient training flags, and derived rotary caches
        (contents and counters). Included: the non-persistent buffers that ARE executed (rotary frequencies)."""
        model = self.model
        state = model.state_dict()
        scratch = {name: buffer for name, buffer in model.named_buffers() if name not in state and not _is_derived_cache(name)}
        config, vocab = model.config, self.vocab
        return _plain({
            "base_provenance": copy.deepcopy(self.provenance),
            "architecture": _executed_architecture(model),
            "token_map": dict(vocab),
            "sentinels": {"semantic": {"pad": vocab[PAD_TOKEN], "start": vocab[START_TOKEN], "end": vocab[END_TOKEN]},
                          "defective_metadata": {"bos_token_id": getattr(config, "bos_token_id", None),
                                                 "eos_token_id": getattr(config, "eos_token_id", None), "note": _SENTINEL_NOTE}},
            "serialization": {"layout": "1 + VH + VL + 2", "chain_separator": None, "truncation": None,
                              "heavy_only": "1 + VH + 2"},
            "position_limit": self.position_limit, "max_positions": self.max_positions,
            "scoring": {"mode": ScoringMode.EXACT_AR.value, "softmax_vocabulary": len(vocab), "length_normalised": False,
                        "rule": "sum over every residue and the terminal end token of the float32 log-softmax over ALL native "
                                "tokens, given the start token (which has no term); accumulated in float64"},
            "representation": {"capture": "final normalised GPT-NeoX hidden state (the input of the LM head), complete unmasked sequence",
                               "pooled": "mean over positions 0..L-1 of each row alone, both sentinels included",
                               "per_residue": "positions 1..L-2: VH then VL"},
            "buffers_sha256": state_tensors_digest(scratch)})

    def identity(self) -> dict:
        """The base identity (which includes the FULL state digest) plus the effective config and its digest, from ONE snapshot."""
        config = self.effective_config()
        return {**super().identity(), "effective_config": config, "effective_config_sha256": digest(config)}

    # -- requests ---------------------------------------------------------------------------------
    @staticmethod
    def _materialised(seqs) -> list:
        if isinstance(seqs, (str, bytes, Mapping)):
            raise ValueError(f"seqs is a sequence of AntibodySequence, not {type(seqs).__name__}")
        return list(seqs)

    def _prepare(self, seq) -> list:
        """One candidate's serialised row, with everything about it that can be refused refused BEFORE any forward."""
        if not isinstance(seq, AntibodySequence):
            raise ValueError(f"a p-IgGen policy scores AntibodySequence objects, got {type(seq).__name__}")
        if seq.condition is not None:
            raise UnsupportedCapability(f"{self.name} is unconditioned and cannot answer the request {seq.condition!r}")
        if seq.edit_spans:
            raise UnsupportedCapability(f"{self.name} reads whole sequences; edit_spans are not supported yet")
        vocab = self.vocab
        row = [vocab[START_TOKEN]] + [vocab[residue] for residue in seq.heavy] + [vocab[residue] for residue in (seq.light or "")] \
            + [vocab[END_TOKEN]]
        if len(row) > self.max_positions:
            raise ValueError(f"The serialised sequence needs {len(row)} positions (2 sentinels and {len(row) - 2} residues), "
                             f"budget {self.max_positions}")
        return row

    def _padded(self, rows: Sequence[list]):
        """Right-padded ids and the matching 0/1 attention mask, on the model's device."""
        pad, width = self.vocab[PAD_TOKEN], max(len(row) for row in rows)
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for position, row in enumerate(rows):
            ids[position, :len(row)] = torch.tensor(row, dtype=torch.long)
            mask[position, :len(row)] = 1
        device = self._device()
        return ids.to(device), mask.to(device)

    def _chunks(self, rows: list):
        size = self.score_batch_size or len(rows)
        for start in range(0, len(rows), size):
            yield rows[start:start + size]

    # -- scoring ------------------------------------------------------------------------------------
    def _logits(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``(B, T, 26)`` next-token logits of ``ids``. The model's ``return_dict`` setting is restored on every exit."""
        prev_return_dict = self.model.config.return_dict
        self.model.config.return_dict = True
        try:
            logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).logits
        finally:
            self.model.config.return_dict = prev_return_dict
        if tuple(logits.shape) != (*ids.shape, len(self.vocab)):
            raise ValueError(f"the model returned logits of shape {tuple(logits.shape)}, expected {(*ids.shape, len(self.vocab))}")
        return logits

    def _score_chunk(self, rows: list) -> list:
        ids, mask = self._padded(rows)
        logits = self._logits(ids, mask)
        log_probs = torch.log_softmax(logits[:, :-1, :].to(torch.float32), dim=-1)            # over ALL native tokens
        picked = log_probs.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)                    # the next token's own log probability
        masked = torch.where(mask[:, 1:].bool(), picked, torch.zeros_like(picked))
        # Apple MPS does not support float64; accumulate on CPU there so Mac scoring matches CPU/CUDA precision.
        accum = masked.cpu() if masked.device.type == "mps" else masked
        total = accum.to(torch.float64).sum(dim=-1)
        return [float(value) for value in total.tolist()]

    def score_sequences(self, seqs: Sequence[AntibodySequence], *, mode: ScoringMode | None = None) -> ScoredSequences:
        # The mode is judged before the batch is even read, so a bad one is refused on an empty batch too.
        self._resolve_scoring_mode(mode, supported=(ScoringMode.EXACT_AR,))
        _require_causal(self.model)
        rows = [self._prepare(seq) for seq in self._materialised(seqs)]       # every refusal happens here: no forward has run yet
        values: list = []
        if rows:
            with inference_scope(self.model):
                for chunk in self._chunks(rows):
                    values.extend(self._score_chunk(chunk))
        return ScoredSequences(values=tuple(values), mode=ScoringMode.EXACT_AR, direction=ScoreDirection.HIGHER_IS_BETTER,
                               detail=SCORE_DETAIL, calls=len(values))

    # -- sampling -----------------------------------------------------------------------------------
    def sample(self, template: AntibodySequence, *, n_samples: int = 1, temperature: float = 1.0, top_p: float = 1.0,
               seed: "int | torch.Generator | None" = None, steps: int | None = None,
               allowed_residues_by_site: dict | None = None, batch_size: int = 32) -> SampledSequences:
        """``n_samples`` teacher-forced draws of the residues at ``template.edit_sites``; every other residue is the template's.

        The sites are visited in ascending serialised position. At each, the model reads the prefix before it (fixed residues and
        earlier draws) and the residue is drawn from the 20-way distribution that ``allowed_residues_by_site``, ``temperature`` and
        ``top_p`` define (``base.canonical_categorical``). ``proposal_log_probs`` is the exact log probability of each sequence under
        that proposal; ``log_probs`` is its :meth:`score_sequences` value (exact, 26-way softmax, terminal token included). ``steps``
        is a diffusion setting and is refused. ``batch_size`` bounds every forward pass, scoring included. An integer ``seed``
        or ``None`` uses a private generator; a ``torch.Generator`` is advanced in place. Every request is checked before any forward
        pass or random draw."""
        request = checked_sample_request(template, n_samples=n_samples, temperature=temperature, top_p=top_p, seed=seed,
                                         batch_size=batch_size, allowed_residues_by_site=allowed_residues_by_site)
        if steps is not None:
            if type(steps) is not int:
                raise TypeError(f"steps is None or an int, got {type(steps).__name__}")
            if steps < 1:
                raise ValueError(f"steps is at least 1, got {steps}")
            raise UnsupportedCapability(f"{self.name} is autoregressive (one draw per site, in order); steps={steps} is a diffusion setting")
        _require_causal(self.model)
        ids = self._prepare(template)                         # a request or edit_spans is refused here, and the position budget
        device = self._device()
        generator = sampling_generator(request.seed, device)  # the last preflight step: nothing above has drawn anything
        offsets = {HEAVY: 1, LIGHT: 1 + len(template.heavy)}  # serialised: 1 VH VL 2
        positions = {site: offsets[site[0]] + site[1] for site in template.edit_sites}
        order = sorted(template.edit_sites, key=positions.__getitem__)          # ascending position, whatever order edit_sites lists
        canonical_ids = torch.tensor([self.vocab[residue] for residue in CANONICAL], dtype=torch.long, device=device)
        residue_of = {self.vocab[residue]: residue for residue in CANONICAL}
        masks = {site: allowed_mask(request.allowed[site], device) for site in order}
        template_ids = torch.tensor(ids, dtype=torch.long, device=device)
        sequences: list = []
        proposal: list = []
        values: list = []
        with inference_scope(self.model):
            for start in range(0, request.n_samples, request.batch_size):
                size = min(request.batch_size, request.n_samples - start)
                tokens = template_ids.repeat(size, 1)                             # (size, L): the template, once per draw
                log_q = torch.zeros(size, dtype=torch.float64)
                for site in order:
                    position = positions[site]
                    prefix = tokens[:, :position]                                 # fixed residues and earlier draws only
                    logits = self._logits(prefix, torch.ones_like(prefix))[:, -1, :]
                    probs, log_probs = canonical_categorical(logits[:, canonical_ids], masks[site],
                                                             temperature=request.temperature, top_p=request.top_p)
                    drawn = draw_categorical(probs, generator)
                    log_q += log_probs.gather(1, drawn.unsqueeze(1)).squeeze(1).to("cpu", torch.float64)
                    tokens[:, position] = canonical_ids[drawn]
                proposal.extend(float(value) for value in log_q.tolist())
                for row in tokens.tolist():
                    sequences.append(substitute_sites(template, {site: residue_of[row[positions[site]]] for site in template.edit_sites}))
            rows = [self._prepare(seq) for seq in sequences]
            for start in range(0, len(rows), request.batch_size):                 # batch_size bounds the scoring forwards too
                values.extend(self._score_chunk(rows[start:start + request.batch_size]))
        require_preserved(template, sequences, request.allowed)
        return SampledSequences(sequences=tuple(sequences), log_probs=tuple(values), proposal_log_probs=tuple(proposal),
                                scoring_mode=ScoringMode.EXACT_AR, sampling_method=SAMPLING_METHOD)

    # -- representation ---------------------------------------------------------------------------
    def representation(self, seqs: Sequence[AntibodySequence], *, per_residue: bool = False):
        """The final normalised hidden state of the complete unmasked sequence.

        ``per_residue=False``: ``(B, hidden_size)`` on the model's device, the mean over positions ``0 .. L-1`` of each row alone
        (both sentinels included). ``per_residue=True``: a list of ``B`` tensors, each ``(len(VH) + len(VL), hidden_size)``
        (positions ``1 .. L-2``, heavy then light). An empty batch is ``(0, hidden_size)`` or ``[]`` and runs no forward. No gradient,
        eval mode, every module's own training flag restored afterwards."""
        if type(per_residue) is not bool:
            raise ValueError(f"per_residue is True or False, got {per_residue!r}")
        _require_causal(self.model)
        rows = [self._prepare(seq) for seq in self._materialised(seqs)]       # every refusal happens here: no forward has run yet
        model, device, pad = self.model, self._device(), self.vocab[PAD_TOKEN]
        hidden = int(model.config.hidden_size)
        dtype = model.gpt_neox.embed_in.weight.dtype
        if not rows:
            return [] if per_residue else torch.zeros((0, hidden), device=device, dtype=dtype)

        def forward(tokens, indices):
            tokens = tokens.to(device)
            out = model.gpt_neox(
                input_ids=tokens, attention_mask=tokens.ne(pad).long(), use_cache=False, return_dict=True
            )
            return out[0] if isinstance(out, tuple) else out.last_hidden_state

        parts = []
        with inference_scope(model):
            for chunk in self._chunks(rows):
                parts.append(batched_readout(chunk, [None] * len(chunk), [list(range(1, len(row) - 1)) for row in chunk], pad_id=pad,
                                             hidden_size=hidden, device=device, dtype=dtype, per_residue=per_residue, forward=forward))
        return [tensor for part in parts for tensor in part] if per_residue else torch.cat(parts, dim=0)

    # -- reference ----------------------------------------------------------------------------------
    def frozen_reference(self) -> "PIgGenPolicy":
        """A policy around an independent deep copy of the model: its own parameters, buffers, vocabulary, config and provenance, in
        eval mode with every parameter's ``requires_grad`` off. Equal identity and scores at the moment of the call; later mutations to
        either policy leave the other untouched."""
        model = copy.deepcopy(self.model)
        if bool(getattr(model.config, "tie_word_embeddings", False)):
            model.tie_weights()
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        return PIgGenPolicy(model, copy.deepcopy(self.vocab), max_positions=self.max_positions, lineage=self._lineage,
                            provenance=copy.deepcopy(self.provenance), score_batch_size=self.score_batch_size)

    # -- checkpoints ----------------------------------------------------------------------------------
    def checkpoint_state(self):
        """``(tensors, metadata)``: an independent CPU snapshot of the full state and everything that must match to load it."""
        tensors = {name: tensor.detach().cpu().clone() for name, tensor in self.model.state_dict().items()}
        config = self.effective_config()
        meta = {"format": CHECKPOINT_FORMAT, "policy": self.name, "base_provenance": copy.deepcopy(self.provenance),
                "lineage": self.lineage.document(), "condition_vocabulary": self.condition_vocabulary(), "effective_config": config,
                "effective_config_sha256": digest(config), "state_sha256": state_tensors_digest(tensors)}
        return tensors, meta

    def _preflight_checkpoint(self, state, meta) -> None:
        """Every refusal, BEFORE any receiver tensor is touched: the metadata against this receiver, then the incoming tensors."""
        if not isinstance(meta, Mapping):
            raise ValueError(f"the checkpoint metadata is a mapping, got {type(meta).__name__}")
        if set(meta) != set(_CHECKPOINT_KEYS):
            raise ValueError(f"the checkpoint metadata has fields {sorted(map(str, meta))}, expected {sorted(_CHECKPOINT_KEYS)}")
        if meta["format"] != CHECKPOINT_FORMAT:
            raise ValueError(f"the checkpoint format is {meta['format']!r}, expected {CHECKPOINT_FORMAT!r}")
        if meta["policy"] != self.name:
            raise ValueError(f"the checkpoint is for policy {meta['policy']!r}, this is {self.name!r}")
        if not _json_equal(meta["base_provenance"], self.provenance):
            raise ValueError("the checkpoint's base provenance is not this policy's: it was made from a different release or loader path")
        if not _json_equal(meta["lineage"], self.lineage.document()):
            raise ValueError("the checkpoint's lineage is not this policy's: build the receiver with the lineage the checkpoint records")
        if not _json_equal(meta["condition_vocabulary"], self.condition_vocabulary()):
            raise ValueError("the checkpoint's condition vocabulary is not this policy's (an unconditioned vocabulary)")
        try:
            recorded_config_digest = digest(meta["effective_config"])
        except (TypeError, ValueError):
            recorded_config_digest = None
        if recorded_config_digest is None or meta["effective_config_sha256"] != recorded_config_digest:
            raise ValueError("the checkpoint's effective config does not match its recorded digest")
        if not _json_equal(meta["effective_config"], self.effective_config()):
            raise ValueError("the checkpoint's effective config is not this policy's (architecture, token map, position cap, "
                             "serialization or scoring rule differs)")
        if not isinstance(state, Mapping):
            raise ValueError(f"the checkpoint tensors are a mapping, got {type(state).__name__}")
        expected = self.model.state_dict()
        missing, unexpected = sorted(set(expected) - set(state)), sorted(map(str, set(state) - set(expected)))
        if missing or unexpected:
            raise ValueError(f"the checkpoint tensors do not match the native state: missing {missing[:6]}, unexpected {unexpected[:6]}")
        for name, tensor in expected.items():
            got = state[name]
            if not isinstance(got, torch.Tensor):
                raise ValueError(f"checkpoint entry {name} is {type(got).__name__}, not a tensor")
            if tuple(got.shape) != tuple(tensor.shape):
                raise ValueError(f"checkpoint entry {name} has shape {tuple(got.shape)}, expected {tuple(tensor.shape)}")
            if got.dtype != tensor.dtype:
                raise ValueError(f"checkpoint entry {name} has dtype {got.dtype}, expected {tensor.dtype}")
            if got.is_floating_point() and not bool(torch.isfinite(got).all()):
                raise ValueError(f"checkpoint entry {name} holds a non-finite value")
        if _shares_storage(self.model.embed_out.weight, self.model.gpt_neox.embed_in.weight):
            in_w = state["gpt_neox.embed_in.weight"]
            out_w = state["embed_out.weight"]
            if not bool(torch.equal(in_w, out_w)):
                raise ValueError(
                    "the receiver ties embed_in.weight and embed_out.weight (same storage), so a checkpoint whose "
                    "incoming embed_in.weight and embed_out.weight tensors disagree cannot be represented faithfully"
                )
        if state_tensors_digest(state) != meta["state_sha256"]:
            raise ValueError("the checkpoint tensors do not match the payload digest (state_sha256) its metadata records")

    def load_checkpoint_state(self, state, meta):
        """Restore :meth:`checkpoint_state`. The format, provenance, lineage, vocabulary, config and digests are checked against this
        receiver and the tensors against the payload digest and the complete key/type/shape/dtype schema BEFORE any tensor is copied;
        a mismatch leaves every receiver tensor untouched. Returns a copy of the validated metadata."""
        self._preflight_checkpoint(state, meta)
        snapshot = {name: tensor.detach().clone() for name, tensor in self.model.state_dict().items()}
        try:
            self.model.load_state_dict(dict(state), strict=True)
            if self.state_sha256() != meta["state_sha256"]:
                raise ValueError("the restored live tensors do not match the checkpoint state_sha256 (aliased receiver storage)")
        except BaseException:
            self.model.load_state_dict(snapshot, strict=True)                  # keep restore all-or-nothing
            raise
        return copy.deepcopy(dict(meta))
