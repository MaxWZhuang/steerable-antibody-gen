"""Native DPLM-150M / DPLM-650M: a pure-torch ESM-2 encoder, LoRA, conditions, diffusion.

Why this is not ``EsmForDPLM``
------------------------------
The upstream class (ByteDance DPLM, Apache-2.0, ``byprot/models/dplm/modules/
dplm_modeling_esm.py``) subclasses ``EsmSelfAttention`` and calls
``transpose_for_scores`` and per-layer ``rotary_embeddings``; the installed
``transformers`` 5.12.1 has neither (rotary is one model-level module whose cos/sin are
passed in). ``EsmForDPLM.__init__`` also calls ``AutoTokenizer.from_pretrained`` on
``facebook/esm2_*``, which is a network fetch, and imports ``byprot``. So this module
re-implements the encoder the released weights describe, with **the upstream/HF state-dict
key names**, and needs neither ``transformers`` nor ``byprot`` at import time.

Sources of the derived math, kept beside the code that uses them:

* encoder layer order, query pre-scaling by ``head_dim ** -0.5`` *before* rotary with SDPA
  ``scale=1.0``, pre-attention and pre-FFN LayerNorms, ``emb_layer_norm_after``, ESM's
  erf-form GELU, and the token-dropout rescale ``(1 - 0.12) / (1 - observed)``:
  ``transformers.models.esm.modeling_esm`` and DPLM's ``ModifiedEsm*`` classes (the latter
  force ``attention_mask = input_ids.ne(pad_id)``, which is what is done here);
* diffusion corruption ``q_sample`` (mask probability ``t / T`` over the non-special,
  maskable positions), the constant/linear weights, ``get_non_special_symbol_mask``,
  ``topk_masking`` and the ``reparam-<cond>-<topk>-<schedule>`` decoder with
  ``partial_masks``: ``byprot/models/dplm/dplm.py`` and ``byprot/models/utils.py``.

Where this differs from upstream, on purpose, and where it is unverified
-----------------------------------------------------------------------
* **Sampling support is exactly the twenty canonical residues.** Upstream removes only
  ``<mask>``, ``X``, pad, cls and eos from the logits, so ``B U Z O . -``, ``<unk>`` and
  ``<null_1>`` remain samplable. Here every other id is set to ``-inf`` before sampling.
* **Chain delimiters are specials.** The pipeline's paired layout ``<VH>|<VL>`` is
  translated at ONE boundary (the PUBLIC methods) to ``<cls> VH <eos> <eos> <cls> VL <eos>``
  (heavy-only: ``<cls> VH <eos> <eos>``): the ``legacy_double_eos`` layout, and the one every checkpoint
  trained through those methods was trained on. The Track A layout, ``single_eos``
  (``<cls> VH <eos> <cls> VL <eos>``), is a separate, REQUIRED ``token_layout`` (see ``TOKEN_LAYOUTS``): the
  native-id builders, the model, its checkpoints, the policy identity and the parity record all state which
  one they mean, and nothing converts silently between them. There is no upstream precedent for a paired
  antibody layout; the choice is declared, and it has one property that matters: upstream's
  ``get_non_special_symbol_mask`` excludes pad, cls and eos from corruption, so a chain
  delimiter can neither be corrupted nor generated. Legacy positions are 1:1 with the pipeline's.
* **Nothing here has been compared with the pretrained weights.** A tiny random model is
  cross-checked against the installed ``transformers`` ESM implementation in the tests;
  a numerical equivalence claim for the pretrained checkpoints needs the real files.
* **Diffusion scores are not normalized log probabilities.** The reparameterized decoder
  scores tokens by the argmax of Gumbel-perturbed log-softmax; nothing in a trajectory is a
  density. The decode result says so instead of reporting one.
* **The reconstruction loss is canonical-restricted.** The upstream task module that turns
  ``compute_loss``'s tuple into a scalar is not part of the pinned sources, so the scalar
  here is declared: the sum over corrupted positions of ``weight(t)`` times the negative
  log probability of the true residue (renormalised over the twenty canonical residues --
  the same functional the scoring path uses), divided by the number of corrupted positions.

Precision policy
----------------
Frozen base tensors may be *stored* in fp16 (650M on GPU) and are up-cast operation by
operation, so **all arithmetic is fp32** and the only fp16 objects are resting weights.
LoRA factors, condition tables and heads are fp32 and trainable. ``.to(device)`` keeps
dtypes; :meth:`ConditionedDPLM.load_checkpoint_state` asserts they are unchanged.
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import inspect
import json
import math
import numbers
import re
import struct
import weakref
from collections.abc import Iterator, Mapping, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F

from ..experiments import her2_routes_dplm_pins as pins_lib
from ..experiments.her2_data import CANONICAL
from ..experiments.her2_routes_serial import (
    ABLANG_END_ID,
    ABLANG_MASK_ID,
    ABLANG_PAD_ID,
    ABLANG_RESIDUE_IDS,
    ABLANG_SEP_ID,
    ABLANG_START_ID,
    ABLANG_VOCAB_SIZE,
    HEAVY,
    LIGHT,
    canonical_index,
)
from ..experiments.her2_runtime import require
from ..experiments.her2_routes_conditions import (  # noqa: E402
    unconditioned_vocabulary,
    vocabulary_difference as _vocabulary_difference,
)

# ---------------------------------------------------------------------------
# vocabulary and the public <-> native boundary
# ---------------------------------------------------------------------------

#: The 33-entry vocabulary of the pinned ``vocab.txt``, in id order. A test compares it
#: with the pinned file and the loader refuses a file that disagrees.
DPLM_VOCAB = ("<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T",
              "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z",
              "O", ".", "-", "<null_1>", "<mask>")
DPLM_VOCAB_SIZE = 33
DPLM_CLS_ID = 0
DPLM_PAD_ID = 1
DPLM_EOS_ID = 2
DPLM_UNK_ID = 3
DPLM_X_ID = 24
DPLM_MASK_ID = 32
#: Native ids of the twenty canonical residues in ``her2_data.CANONICAL`` order
#: (``ACDEFGHIKLMNPQRSTVWY``). Written out, not derived, so a changed vocabulary fails a
#: test instead of silently re-indexing every weight row.
DPLM_CANONICAL_IDS = (5, 23, 13, 9, 18, 6, 21, 12, 15, 4, 20, 17, 14, 16, 10, 8, 11, 7, 22, 19)
DPLM_RESIDUE_IDS = dict(zip(CANONICAL, DPLM_CANONICAL_IDS))


def parse_vocab(text):
    """The token list of a ``vocab.txt``: one token per line, no blanks."""
    tokens = [line.strip() for line in str(text).splitlines() if line.strip()]
    return tuple(tokens)


def _public_to_native_table():
    table = [-1] * ABLANG_VOCAB_SIZE
    table[ABLANG_START_ID] = DPLM_CLS_ID
    table[ABLANG_END_ID] = DPLM_EOS_ID
    table[ABLANG_SEP_ID] = DPLM_EOS_ID
    table[ABLANG_PAD_ID] = DPLM_PAD_ID
    table[ABLANG_MASK_ID] = DPLM_MASK_ID
    for residue, public in ABLANG_RESIDUE_IDS.items():
        table[public] = DPLM_RESIDUE_IDS[residue]
    return tuple(table)


#: Public (AbLang) id -> native id. ``-1`` marks an id with no native meaning (the AbLang
#: unknown token 24), which the boundary refuses rather than guesses.
PUBLIC_TO_NATIVE = _public_to_native_table()


def _native_to_canonical_table():
    table = [-1] * DPLM_VOCAB_SIZE
    for index, native in enumerate(DPLM_CANONICAL_IDS):
        table[native] = index
    return tuple(table)


NATIVE_TO_CANONICAL = _native_to_canonical_table()


def ablang_to_dplm(tokens, *, table=None):
    """Translate public (AbLang-id) tokens to native DPLM ids. **The** boundary conversion.

    Called exactly once per public call, inside :class:`ConditionedDPLM`. Pad ``21`` becomes
    ``<pad>`` ``1`` and never ``<mask>``; ``<`` becomes ``<cls>``; ``>`` and ``|`` both become
    ``<eos>``; the AbLang unknown id, and anything outside the AbLang vocabulary, is refused.
    """
    tokens = torch.as_tensor(tokens, dtype=torch.long)
    if tokens.numel():
        require(int(tokens.min()) >= 0 and int(tokens.max()) < ABLANG_VOCAB_SIZE,
                f"Public token ids must lie in [0, {ABLANG_VOCAB_SIZE}); saw "
                f"[{int(tokens.min())}, {int(tokens.max())}]")
    if table is None:
        table = torch.tensor(PUBLIC_TO_NATIVE, dtype=torch.long, device=tokens.device)
    native = table[tokens]
    require(bool((native >= 0).all()),
            "A public token has no native DPLM meaning (the AbLang unknown id 24). Nothing is "
            "silently mapped to <unk> or X.")
    return native


#: How a construct is laid out in native ids. ONE definition: tokens and positions below are derived together, so they cannot
#: disagree, and every consumer states which layout it means (there is no default to flip silently).
#:
#: * ``single_eos`` -- the Track A layout: one ``<eos>`` closes each chain. Paired ``<cls> VH <eos> <cls> VL <eos>``
#:   (``len(H) + len(L) + 4``), heavy-only ``<cls> VH <eos>`` (``len(H) + 2``).
#: * ``legacy_double_eos`` -- what the PUBLIC AbLang-id boundary (:func:`ablang_to_dplm`) produces, because ``>`` and ``|`` both
#:   become ``<eos>``: paired ``<cls> VH <eos> <eos> <cls> VL <eos>`` (``+ 5``), heavy-only ``<cls> VH <eos> <eos>`` (``+ 3``).
#:   The training objectives (``diffusion_loss`` on public ids, ``diffusion_loss_native_ids`` on native ids of the model's own layout)
#:   enforce this row structure; the other public methods score or embed rows and accept any row, so the recorded ``token_layout`` is a
#:   DECLARATION about the public boundary and those objectives, not a proof about every row a caller could back-propagate through.
TOKEN_LAYOUTS = ("single_eos", "legacy_double_eos")
LEGACY_TOKEN_LAYOUT = "legacy_double_eos"
_EXTRA_EOS = {"single_eos": 0, "legacy_double_eos": 1}      # ``<eos>`` tokens beyond the one that closes the heavy block


def require_token_layout(token_layout):
    """``token_layout`` if it is one of :data:`TOKEN_LAYOUTS`, else a ``ValueError`` (nothing is guessed or defaulted)."""
    require(isinstance(token_layout, str) and token_layout in _EXTRA_EOS,
            f"token_layout must be one of {TOKEN_LAYOUTS}, got {token_layout!r}")
    return token_layout


def _native_layout(construct, token_layout, masked_sites=()):
    """``(tokens, {site: position})`` for one construct: the single statement of every layout."""
    extra = _EXTRA_EOS[require_token_layout(token_layout)]
    masked = set(masked_sites)

    def residues(chain, sequence):
        return [DPLM_MASK_ID if (chain, i) in masked else DPLM_RESIDUE_IDS[r] for i, r in enumerate(sequence)]

    heavy = residues(HEAVY, construct.heavy)
    tokens = [DPLM_CLS_ID, *heavy, *([DPLM_EOS_ID] * (1 + extra))]
    positions = {(HEAVY, i): 1 + i for i in range(len(heavy))}
    if not construct.is_heavy_only:
        first_light = len(tokens) + 1                                     # after the light block's own <cls>
        positions.update({(LIGHT, j): first_light + j for j in range(len(construct.light))})
        tokens += [DPLM_CLS_ID, *residues(LIGHT, construct.light), DPLM_EOS_ID]
    return tuple(tokens), positions


def dplm_token_ids(construct, *, token_layout, masked_sites=()):
    """Native ids for one construct, built directly from the DPLM table in the stated ``token_layout``.

    Independent of :func:`ablang_to_dplm` on purpose: a test asserts the two agree token for token under
    ``legacy_double_eos``, which is what makes the boundary conversion a checked claim.
    """
    return _native_layout(construct, token_layout, masked_sites)[0]


def dplm_positions(construct, *, token_layout):
    """``{site: position}`` in the stated layout. Under ``legacy_double_eos`` this equals ``ablang_positions`` (the light block
    starts at ``len(H) + 4``); under ``single_eos`` it starts at ``len(H) + 3``. Heavy-only records have no light block."""
    positions = _native_layout(construct, token_layout)[1]
    return {site: positions[site] for site in construct.sites}      # ``Construct`` has already refused a site outside its chains


@dataclass(frozen=True)
class NativeSerialization:
    tokens: tuple
    query_slots: tuple
    targets: tuple
    order: tuple
    token_layout: str


def _positive_int(value):
    """``value`` as a Python int, or ``None`` when it is not a positive integer (a bool is not one, nor is a NumPy time delta)."""
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, numbers.Integral):    # NumPy integers register as Integral
        return None
    return int(value) if int(value) > 0 else None


def dplm_serialization(construct, *, token_layout, masked_sites=None, order=None, max_positions=None):
    """Native tokens plus query slots. Every queried slot must hold ``<mask>``.

    Validated in the order :func:`her2_routes_serial.ablang_serialization` validates: a nonempty query
    order of unique sites, every masked site inside the construct's edit map (an immutable residue is
    never masked), every queried site masked. ``max_positions`` is the encoder's supported length: the
    FULL serialised input, special tokens included, must fit it. Equality succeeds and one position
    over raises, and nothing is truncated. Every failure is raised before a view exists. ``token_layout`` is required: it
    decides every length and position, so a caller must say which layout it means.
    """
    if max_positions is not None:
        budget = _positive_int(max_positions)
        require(budget is not None, f"max_positions must be a positive integer, got {max_positions!r}")
    order = tuple(order) if order is not None else tuple(construct.sites)
    masked = tuple(masked_sites) if masked_sites is not None else tuple(construct.sites)
    require(order, "A native view needs at least one queried site; a construct with no edit sites is "
                   "measurement-only and has no generation view")
    require(len(set(order)) == len(order), "The query order repeats an edit site")
    require(set(masked) <= set(construct.sites), "Mask requested outside the declared edit map")
    require(set(order) <= set(masked),
            "Every queried site must be masked in the input; an unmasked query reads its answer")
    tokens = dplm_token_ids(construct, token_layout=token_layout, masked_sites=masked)
    if max_positions is not None:
        require(len(tokens) <= budget,
                f"The serialised construct needs {len(tokens)} positions, budget {budget}")
    positions = dplm_positions(construct, token_layout=token_layout)
    for site in order:
        require(tokens[positions[site]] == DPLM_MASK_ID,
                f"Site {site} maps to position {positions[site]}, which does not hold <mask>")
    return NativeSerialization(
        tokens=tokens, query_slots=tuple(positions[site] for site in order),
        targets=tuple(canonical_index(construct.residue_at(site)) for site in order),
        order=order, token_layout=token_layout)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

#: Keys of the pinned ``config.json`` whose value is fixed by this implementation. A file
#: that disagrees describes a different architecture and is refused, not adapted to.
_FIXED_CONFIG = {"architectures": ["EsmForDPLM"], "dplm_type": "dplm_esm",
                 "emb_layer_norm_before": False, "hidden_act": "gelu",
                 "position_embedding_type": "rotary", "is_folding_model": False,
                 "esmfold_config": None, "vocab_list": None, "model_type": "esm",
                 "attention_probs_dropout_prob": 0.0, "classifier_dropout": None,
                 "token_dropout": True, "vocab_size": DPLM_VOCAB_SIZE,
                 "mask_token_id": DPLM_MASK_ID, "pad_token_id": DPLM_PAD_ID}
_VARIABLE_CONFIG = ("hidden_size", "num_hidden_layers", "num_attention_heads",
                    "intermediate_size", "max_position_embeddings", "layer_norm_eps",
                    "hidden_dropout_prob")
#: Descriptive keys that carry no architecture.
_IGNORED_CONFIG = ("_name_or_path", "initializer_range", "torch_dtype", "transformers_version",
                   "use_cache")
#: ESM training hard-codes this masking ratio in the token-dropout rescale.
TOKEN_DROPOUT_MASK_RATIO_TRAIN = 0.15 * 0.8


@dataclass(frozen=True)
class DPLMConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    vocab_size: int = DPLM_VOCAB_SIZE
    layer_norm_eps: float = 1e-5
    hidden_dropout_prob: float = 0.1
    max_position_embeddings: int = 1026
    mask_token_id: int = DPLM_MASK_ID
    pad_token_id: int = DPLM_PAD_ID
    token_dropout: bool = True
    rope_theta: float = 10000.0
    initializer_range: float = 0.02

    def __post_init__(self):
        require(self.hidden_size % self.num_attention_heads == 0,
                f"hidden_size {self.hidden_size} is not a multiple of {self.num_attention_heads} "
                "heads")
        require((self.hidden_size // self.num_attention_heads) % 2 == 0,
                "Rotary embeddings need an even head dimension")
        require(self.vocab_size == DPLM_VOCAB_SIZE and self.mask_token_id == DPLM_MASK_ID
                and self.pad_token_id == DPLM_PAD_ID,
                "This implementation is bound to the 33-entry DPLM vocabulary")
        require(0.0 <= float(self.hidden_dropout_prob) < 1.0, "hidden dropout must be in [0, 1)")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_document(cls, document, *, rope_theta=10000.0, dropout=None):
        document = dict(document)
        unknown = sorted(set(document) - set(_FIXED_CONFIG) - set(_VARIABLE_CONFIG)
                         - set(_IGNORED_CONFIG))
        require(not unknown,
                f"config.json carries unrecognised key(s) {unknown}. A released setting this "
                "loader does not understand is not silently discarded.")
        for key, expected in _FIXED_CONFIG.items():
            require(key in document, f"config.json is missing {key!r}")
            require(document[key] == expected,
                    f"config.json declares {key}={document[key]!r}; this implementation is "
                    f"defined for {expected!r} and will not adapt to another value")
        missing = [key for key in _VARIABLE_CONFIG if key not in document]
        require(not missing, f"config.json is missing {missing}")
        return cls(hidden_size=int(document["hidden_size"]),
                   num_hidden_layers=int(document["num_hidden_layers"]),
                   num_attention_heads=int(document["num_attention_heads"]),
                   intermediate_size=int(document["intermediate_size"]),
                   layer_norm_eps=float(document["layer_norm_eps"]),
                   hidden_dropout_prob=float(document["hidden_dropout_prob"]
                                             if dropout is None else dropout),
                   max_position_embeddings=int(document["max_position_embeddings"]),
                   rope_theta=float(rope_theta),
                   initializer_range=float(document.get("initializer_range", 0.02)))

    def document(self):
        return {"hidden_size": self.hidden_size, "num_hidden_layers": self.num_hidden_layers,
                "num_attention_heads": self.num_attention_heads,
                "intermediate_size": self.intermediate_size, "vocab_size": self.vocab_size,
                "layer_norm_eps": self.layer_norm_eps,
                "hidden_dropout_prob": self.hidden_dropout_prob,
                "max_position_embeddings": self.max_position_embeddings,
                "rope_theta": self.rope_theta, "token_dropout": self.token_dropout}


def check_architecture(config, pinned):
    """The parsed config must agree with the pins' architecture block. Refuses, never adapts."""
    observed = {**config.document()}
    for key, value in pinned.items():
        require(key in observed and observed[key] == value,
                f"config.json gives {key}={observed.get(key)!r} and the pins say {value!r}")
    return True


# ---------------------------------------------------------------------------
# layers (state-dict key names equal the upstream / HF names)
# ---------------------------------------------------------------------------

def esm_gelu(x):
    """ESM's own GELU. ``F.gelu`` is subtly different and the released weights want this."""
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rotary_inv_freq(head_dim, theta):
    """The analytical inverse frequencies, fp32. Legacy checkpoint ``inv_freq`` is compared to this."""
    exponent = torch.arange(0, int(head_dim), 2, dtype=torch.int64).float() / float(head_dim)
    return 1.0 / (float(theta) ** exponent)


def rotary_cos_sin(length, head_dim, theta, device, inv_freq=None):
    """``(1, 1, L, D)`` cos and sin in fp32. Positions are ``arange(L)`` for every row, so
    right-padded rows agree with their unpadded selves.

    ``inv_freq`` is the model's own (possibly checkpoint-saved) frequency buffer; when absent
    the analytical value is used.
    """
    if inv_freq is None:
        inv_freq = rotary_inv_freq(head_dim, theta)
    inv_freq = inv_freq.to(device=device, dtype=torch.float32)
    positions = torch.arange(int(length), device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None], emb.sin()[None, None]


class DPLMLinear(nn.Linear):
    """A linear layer over storage-dtype weights, computed in the activation dtype.

    Carries an optional LoRA branch **inside** the same module, so wrapping never renames
    a base key: the base tensors stay ``...query.weight`` and the adapters are the extra
    ``...query.lora_A`` / ``...query.lora_B``. B is zero-initialised, so a freshly attached
    adapter is an exact no-op.
    """

    def __init__(self, in_features, out_features, *, bias=True, dtype=None):
        super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        self.register_parameter("lora_A", None)
        self.register_parameter("lora_B", None)
        self.lora_scaling = 0.0
        self.lora_dropout = None
        self.lora_enabled = True

    def attach_lora(self, *, rank, alpha, dropout):
        require(self.lora_A is None, "This linear layer already carries a LoRA adapter")
        device = self.weight.device
        a = torch.empty(int(rank), self.in_features, dtype=torch.float32, device=device)
        if device.type != "meta":
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_A = nn.Parameter(a)
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, int(rank), dtype=torch.float32,
                                               device=device))
        self.lora_scaling = float(alpha) / float(rank)
        self.lora_dropout = nn.Dropout(float(dropout))

    def forward(self, x):
        # Let AMP cast the stored weight directly to its kernel dtype.
        autocast = torch.is_autocast_enabled(x.device.type)
        weight = self.weight if autocast else self.weight.to(x.dtype)
        bias = self.bias if autocast or self.bias is None else self.bias.to(x.dtype)
        out = F.linear(x, weight, bias)
        if self.lora_A is not None and self.lora_enabled:
            branch = self.lora_dropout(x)
            a = self.lora_A if autocast else self.lora_A.to(x.dtype)
            b = self.lora_B if autocast else self.lora_B.to(x.dtype)
            branch = F.linear(F.linear(branch, a), b)
            out = out + branch * self.lora_scaling
        return out


class DPLMLayerNorm(nn.LayerNorm):
    """LayerNorm over storage-dtype parameters, computed in the activation dtype."""

    def forward(self, x):
        weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        bias = self.bias if self.bias.dtype == x.dtype else self.bias.to(x.dtype)
        return F.layer_norm(x, self.normalized_shape, weight, bias, self.eps)


class _SelfAttention(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        hidden = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.query = DPLMLinear(hidden, hidden, dtype=dtype)
        self.key = DPLMLinear(hidden, hidden, dtype=dtype)
        self.value = DPLMLinear(hidden, hidden, dtype=dtype)

    def forward(self, x, cos, sin, key_mask):
        batch, length, _ = x.shape

        def split(tensor):
            return tensor.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        query, key, value = split(self.query(x)), split(self.key(x)), split(self.value(x))
        # ESM scales the query BEFORE rotary and runs SDPA with scale=1.0; the two orders
        # differ once rotary is involved, so this is the released order.
        query = query * self.head_dim ** -0.5
        query = query * cos + rotate_half(query) * sin
        key = key * cos + rotate_half(key) * sin
        context = F.scaled_dot_product_attention(query, key, value, attn_mask=key_mask,
                                                 dropout_p=0.0, scale=1.0)
        return context.transpose(1, 2).reshape(batch, length, self.num_heads * self.head_dim)


class _SelfOutput(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.dense = DPLMLinear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)


class _Attention(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        setattr(self, "self", _SelfAttention(config, dtype))
        self.output = _SelfOutput(config, dtype)
        self.LayerNorm = DPLMLayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)


class _Intermediate(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.dense = DPLMLinear(config.hidden_size, config.intermediate_size, dtype=dtype)


class _Output(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.dense = DPLMLinear(config.intermediate_size, config.hidden_size, dtype=dtype)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)


class _Layer(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.attention = _Attention(config, dtype)
        self.intermediate = _Intermediate(config, dtype)
        self.output = _Output(config, dtype)
        self.LayerNorm = DPLMLayerNorm(config.hidden_size, eps=config.layer_norm_eps, dtype=dtype)

    def forward(self, x, cos, sin, key_mask):
        attention = self.attention
        context = getattr(attention, "self")(attention.LayerNorm(x), cos, sin, key_mask)
        x = x + attention.output.dropout(attention.output.dense(context))
        hidden = esm_gelu(self.intermediate.dense(self.LayerNorm(x)))
        return x + self.output.dropout(self.output.dense(hidden))


class _Embeddings(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size,
                                            padding_idx=config.pad_token_id, dtype=dtype)


class _Encoder(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.layer = nn.ModuleList([_Layer(config, dtype)
                                    for _ in range(config.num_hidden_layers)])
        self.emb_layer_norm_after = DPLMLayerNorm(config.hidden_size, eps=config.layer_norm_eps,
                                                  dtype=dtype)


class _Esm(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.embeddings = _Embeddings(config, dtype)
        self.encoder = _Encoder(config, dtype)


class _LMHead(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.dense = DPLMLinear(config.hidden_size, config.hidden_size, dtype=dtype)
        self.layer_norm = DPLMLayerNorm(config.hidden_size, eps=config.layer_norm_eps,
                                        dtype=dtype)
        self.decoder = DPLMLinear(config.hidden_size, config.vocab_size, bias=False, dtype=dtype)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size, dtype=dtype))

    def forward(self, features):
        x = self.layer_norm(esm_gelu(self.dense(features)))
        return self.decoder(x) + (self.bias if self.bias.dtype == x.dtype
                                  else self.bias.to(x.dtype))


#: The exact module paths inside one layer that carry LoRA: Q, K, V, attention output and
#: both FFN projections. Addressed by full path, never by an unanchored suffix -- a bare
#: ``output.dense`` would match the attention output as well and double-wrap it.
LORA_TARGETS = ("attention.self.query", "attention.self.key", "attention.self.value",
                "attention.output.dense", "intermediate.dense", "output.dense")


class DPLMEncoder(nn.Module):
    """The ESM-2 trunk plus the tied LM head, with the released state-dict key names.

    Compute is always fp32. ``storage_dtype`` is the dtype of the resting base tensors.
    """

    def __init__(self, config, *, storage_dtype=torch.float32, initialize=True):
        super().__init__()
        self.config = config
        self.storage_dtype = storage_dtype
        self.esm = _Esm(config, storage_dtype)
        self.lm_head = _LMHead(config, storage_dtype)
        # One shared, non-persistent fp32 rotary buffer (every released layer stores the same
        # values). Analytical by default; a pinned load replaces it with the saved frequencies.
        self.register_buffer("rotary_inv_freq",
                             rotary_inv_freq(config.head_dim, config.rope_theta), persistent=False)
        self.tie_weights()
        if initialize:
            self.initialize_weights()

    def set_rotary_inv_freq(self, values):
        """Carry saved frequencies into the forward. Shape-checked; kept fp32 on its device."""
        expected = (int(self.config.head_dim) // 2,)
        require(tuple(values.shape) == expected,
                f"rotary_inv_freq has shape {tuple(values.shape)}, expected {expected}")
        device = self.rotary_inv_freq.device
        if device.type == "meta":  # built on meta: materialize where the values already live
            device = values.device
        self._buffers["rotary_inv_freq"] = values.detach().to(device=device, dtype=torch.float32,
                                                              copy=True)

    def _apply(self, fn, *args, **kwargs):
        # ``.to(dtype)`` / ``.half()`` would round the frequencies to the storage dtype; they are
        # always fp32, so re-point the buffer at the exact saved values on the moved device.
        saved = self._buffers.get("rotary_inv_freq")
        result = super()._apply(fn, *args, **kwargs)
        if saved is not None:
            moved = self._buffers["rotary_inv_freq"]
            self._buffers["rotary_inv_freq"] = saved.to(device=moved.device, dtype=torch.float32)
        return result

    def tie_weights(self):
        """The output projection IS the input embedding, by object identity."""
        self.lm_head.decoder.weight = self.esm.embeddings.word_embeddings.weight

    @torch.no_grad()
    def initialize_weights(self, std=None):
        std = float(self.config.initializer_range if std is None else std)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # The embedding is initialised last: the tied output projection is the same tensor,
        # and its Linear initialisation above would otherwise re-randomise the padding row.
        embedding = self.esm.embeddings.word_embeddings
        nn.init.normal_(embedding.weight, mean=0.0, std=std)
        embedding.weight[embedding.padding_idx].zero_()
        nn.init.zeros_(self.lm_head.bias)

    def freeze_base(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def attach_lora(self, *, rank, alpha, dropout):
        """LoRA on exactly :data:`LORA_TARGETS` of every layer. Returns the wrapped names."""
        wrapped = []
        for index in range(self.config.num_hidden_layers):
            for target in LORA_TARGETS:
                name = f"esm.encoder.layer.{index}.{target}"
                module = self.get_submodule(name)
                require(isinstance(module, DPLMLinear), f"{name} is not a DPLMLinear")
                module.attach_lora(rank=rank, alpha=alpha, dropout=dropout)
                wrapped.append(name)
        return wrapped

    def lora_modules(self):
        return {name: module for name, module in self.named_modules()
                if isinstance(module, DPLMLinear) and module.lora_A is not None}

    def forward(self, input_ids, *, condition=None, activation_checkpointing=False):
        """Native ids ``(B, T)`` -> ``{"logits": (B, T, 33), "last_hidden_state": (B, T, H)}``.

        ``condition`` is an optional ``(B, 1, H)`` fp32 vector added to the embedding output,
        zeroed at padding. The attention mask is derived from the ids, as DPLM does.
        """
        ids = input_ids
        require(ids.dim() == 2, f"Native ids must be (B, T), got {tuple(ids.shape)}")
        length = int(ids.shape[1])
        limit = int(self.config.max_position_embeddings)
        require(length <= limit,
                f"A sequence of {length} tokens exceeds the model's {limit} positions. Nothing is "
                "truncated: a dropped light chain would leave the paired-context claim false.")
        attention = ids.ne(self.config.pad_token_id)
        require(bool(attention.any(dim=1).all()), "A row of only padding has no tokens to encode")
        embeddings = self.esm.embeddings.word_embeddings(ids).to(torch.float32)
        if self.config.token_dropout:
            is_mask = ids.eq(self.config.mask_token_id)
            embeddings = embeddings.masked_fill(is_mask.unsqueeze(-1), 0.0)
            observed = is_mask.sum(-1).float() / attention.sum(-1).float()
            # An all-masked row has zero residue embeddings. Keep that zero
            # finite, preserving upstream scaling at all other mask fractions.
            remaining = torch.where(observed == 1, 1.0, 1.0 - observed)
            embeddings = (embeddings * (1.0 - TOKEN_DROPOUT_MASK_RATIO_TRAIN)
                          / remaining[:, None, None])
        weight = attention.unsqueeze(-1).to(embeddings.dtype)
        hidden = embeddings * weight
        if condition is not None:
            hidden = hidden + condition.to(hidden.dtype) * weight
        cos, sin = rotary_cos_sin(length, self.config.head_dim, self.config.rope_theta,
                                  ids.device, inv_freq=self.rotary_inv_freq)
        key_mask = attention[:, None, None, :]
        for layer in self.esm.encoder.layer:
            if activation_checkpointing and self.training and torch.is_grad_enabled():
                hidden = torch.utils.checkpoint.checkpoint(
                    layer, hidden, cos, sin, key_mask, use_reentrant=False)
            else:
                hidden = layer(hidden, cos, sin, key_mask)
        hidden = self.esm.encoder.emb_layer_norm_after(hidden)
        return {"logits": self.lm_head(hidden), "last_hidden_state": hidden}


# ---------------------------------------------------------------------------
# the strict inventory
# ---------------------------------------------------------------------------

_LAYER_PARAMETERS = ("attention.LayerNorm", "attention.self.query", "attention.self.key",
                     "attention.self.value", "attention.output.dense", "intermediate.dense",
                     "output.dense", "LayerNorm")


def expected_state_shapes(config):
    """``{key: shape}`` of every learned tensor the config implies, derived from the config.

    Independent of the module tree; a test asserts it equals the constructed model's
    ``state_dict()``, which is the check that neither drifted.
    """
    h, i, v = config.hidden_size, config.intermediate_size, config.vocab_size
    shapes = {"esm.embeddings.word_embeddings.weight": (v, h)}
    dims = {"attention.LayerNorm": (h,), "attention.self.query": (h, h),
            "attention.self.key": (h, h), "attention.self.value": (h, h),
            "attention.output.dense": (h, h), "intermediate.dense": (i, h),
            "output.dense": (h, i), "LayerNorm": (h,)}
    for layer in range(config.num_hidden_layers):
        for name in _LAYER_PARAMETERS:
            shape = dims[name]
            prefix = f"esm.encoder.layer.{layer}.{name}"
            shapes[f"{prefix}.weight"] = shape
            shapes[f"{prefix}.bias"] = (shape[0],)
    shapes["esm.encoder.emb_layer_norm_after.weight"] = (h,)
    shapes["esm.encoder.emb_layer_norm_after.bias"] = (h,)
    shapes["lm_head.bias"] = (v,)
    shapes["lm_head.dense.weight"] = (h, h)
    shapes["lm_head.dense.bias"] = (h,)
    shapes["lm_head.layer_norm.weight"] = (h,)
    shapes["lm_head.layer_norm.bias"] = (h,)
    shapes["lm_head.decoder.weight"] = (v, h)
    return shapes


def legacy_inv_freq_keys(config):
    return [f"esm.encoder.layer.{layer}.attention.self.rotary_embeddings.inv_freq"
            for layer in range(config.num_hidden_layers)]


def contact_head_shapes(config):
    features = config.num_hidden_layers * config.num_attention_heads
    return {"esm.contact_head.regression.weight": (1, features),
            "esm.contact_head.regression.bias": (1,)}


POSITION_IDS_KEY = "esm.embeddings.position_ids"
#: The released HF ESM checkpoints keep a learned absolute-position table although the config
#: says ``position_embedding_type=rotary``: it is never read by a rotary forward. Accepted only
#: under this exact key and its exact native shape, then dropped.
POSITION_EMBEDDINGS_KEY = "esm.embeddings.position_embeddings.weight"

_TIED_OUTPUT_KEY = "native.lm_head.decoder.weight"
_TIED_INPUT_KEY = "native.esm.embeddings.word_embeddings.weight"


def validated_rotary_inv_freq(state, config, *, inv_freq_rtol=1e-5):
    """The legacy per-layer ``inv_freq`` buffers, validated. ``(fp32 tensor, record)``.

    ``(None, None)`` when the checkpoint carries none. Otherwise ALL layers must be present,
    each of the exact shape, each either analytical (within ``inv_freq_rtol``) or exactly the
    fp16-rounded analytical value (what the released ESM-2 files store, and what upstream's
    ``EsmModel.load_hook`` preserves rather than recomputes), and all layers identical.
    The saved values themselves are returned, never the recomputed ones.
    """
    legacy = legacy_inv_freq_keys(config)
    present = [key for key in legacy if key in state]
    if not present:
        return None, None
    require(len(present) == len(legacy),
            f"The checkpoint carries {len(present)} of {len(legacy)} per-layer inv_freq buffers; "
            "a partial set cannot be attributed to the shared rotary frequencies")
    analytical = rotary_inv_freq(config.head_dim, config.rope_theta)
    rounded = analytical.half().float()
    worst, encodings, first = 0.0, set(), None
    for key in present:
        stored = state[key].detach().float().cpu()
        require(tuple(stored.shape) == tuple(analytical.shape),
                f"{key} has shape {tuple(stored.shape)}, expected {tuple(analytical.shape)}")
        relative = float(((stored - analytical).abs() / analytical.abs()).max())
        worst = max(worst, relative)
        if bool(torch.equal(stored, rounded)):
            encodings.add("fp16-rounded-analytical")
        elif state[key].dtype == torch.bfloat16 and torch.equal(
                stored, analytical.to(torch.bfloat16).float()):
            encodings.add("bf16-rounded-analytical")
        elif relative <= float(inv_freq_rtol):
            encodings.add("analytical")
        else:
            raise ValueError(f"{key} disagrees with the analytical rotary frequencies by relative "
                             f"error {relative:.3e} and is not their fp16 rounding either; the "
                             f"released rope_theta is not {config.rope_theta}")
        if first is None:
            first = stored
        require(bool(torch.equal(stored, first)),
                f"{key} disagrees with the other layers' inv_freq; the released buffers are one "
                "shared vector")
    require(len(encodings) == 1, f"The per-layer inv_freq buffers mix encodings {sorted(encodings)}")
    return first.clone(), {
        "keys": len(present), "encoding": next(iter(encodings)),
        "max_relative_error_vs_analytical": worst, "rtol_for_analytical": float(inv_freq_rtol),
        "action": "validated, then carried into the forward as the shared fp32 rotary_inv_freq "
                  "buffer; the saved values are used, not recomputed"}


def split_checkpoint_state(state, config, *, inv_freq_rtol=1e-5):
    """Validate a raw checkpoint against the full inventory. ``(clean state, record)``.

    * every expected learned key must be present with its exact shape;
    * nothing outside the expected keys and the **exact** allowlist below is accepted:
      the legacy per-layer ``inv_freq`` buffers (validated by
      :func:`validated_rotary_inv_freq` and preserved, not dropped), the unused contact head (exact keys and shapes, then dropped) and
      ``esm.embeddings.position_ids`` (must equal ``arange(max_positions)``, then dropped);
    * the tied output projection must equal the input embedding.

    No prefix is skipped and no key is coerced.
    """
    require(isinstance(state, dict) and state
            and all(isinstance(value, torch.Tensor) for value in state.values()),
            "The checkpoint is not a flat mapping of tensors")
    expected = expected_state_shapes(config)
    legacy = legacy_inv_freq_keys(config)
    contact = contact_head_shapes(config)
    allowed = set(legacy) | set(contact) | {POSITION_IDS_KEY, POSITION_EMBEDDINGS_KEY}
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected) - allowed)
    require(not missing, f"The checkpoint is missing {len(missing)} expected key(s): {missing[:6]}")
    require(not unexpected,
            f"The checkpoint carries {len(unexpected)} key(s) outside the expected inventory and "
            f"the exact allowlist: {unexpected[:6]}. Nothing is skipped by prefix.")
    for key, shape in expected.items():
        require(tuple(state[key].shape) == tuple(shape),
                f"{key} has shape {tuple(state[key].shape)}, the config implies {tuple(shape)}")
        require(state[key].dtype.is_floating_point, f"{key} is not floating point")
    require(bool(torch.equal(state["lm_head.decoder.weight"],
                             state["esm.embeddings.word_embeddings.weight"])),
            "The tied output projection differs from the input embedding. A checkpoint whose two "
            "copies disagree would silently keep whichever loaded last.")
    dropped = {}
    preserved = {}
    _frequencies, rotary_record = validated_rotary_inv_freq(state, config,
                                                            inv_freq_rtol=inv_freq_rtol)
    if rotary_record is not None:
        preserved["rotary_inv_freq"] = rotary_record
    present_contact = [key for key in contact if key in state]
    if present_contact:
        require(set(present_contact) == set(contact),
                f"The contact head is partial: {present_contact}")
        for key, shape in contact.items():
            require(tuple(state[key].shape) == tuple(shape),
                    f"{key} has shape {tuple(state[key].shape)}, expected {tuple(shape)}")
        dropped["contact_head"] = {"keys": sorted(contact), "shapes": {k: list(v) for k, v
                                                                       in contact.items()},
                                   "action": "exact keys and shapes validated, then dropped: "
                                             "DPLM sets contact_head=None"}
    if POSITION_IDS_KEY in state:
        expected_ids = torch.arange(config.max_position_embeddings).expand(1, -1)
        stored = state[POSITION_IDS_KEY].detach().cpu()
        require(tuple(stored.shape) == tuple(expected_ids.shape)
                and bool(torch.equal(stored.long(), expected_ids)),
                f"{POSITION_IDS_KEY} is not arange({config.max_position_embeddings})")
        dropped["position_ids"] = {"action": "equal to arange(max_position_embeddings), then "
                                             "dropped: rotary positions are computed"}
    if POSITION_EMBEDDINGS_KEY in state:
        shape = (config.max_position_embeddings, config.hidden_size)
        stored = state[POSITION_EMBEDDINGS_KEY]
        require(tuple(stored.shape) == shape and stored.dtype.is_floating_point,
                f"{POSITION_EMBEDDINGS_KEY} has shape {tuple(stored.shape)} / dtype "
                f"{stored.dtype}, expected floating point {shape}")
        dropped["position_embeddings"] = {
            "shape": list(shape),
            "action": "exact key, shape and dtype validated, then dropped: the released config "
                      "is rotary, so this learned absolute table is never read by the forward"}
    clean = {key: state[key] for key in expected}
    record = {"expected_keys": len(expected), "checkpoint_keys": len(state),
              "dropped": dropped, "preserved": preserved, "tied_output_equals_embedding": True,
              "file_dtypes": sorted({str(state[key].dtype) for key in expected}),
              "strict": True}
    return clean, record


# ---------------------------------------------------------------------------
# a loaded native model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NativeDPLM:
    """A trunk plus the evidence of what it is. ``identity`` binds the base bytes."""

    model: object
    config: DPLMConfig
    identity: dict
    load_record: dict

    @property
    def hidden_size(self):
        return int(self.config.hidden_size)

    @classmethod
    def random_init(cls, config, *, seed=0, label="tiny-random", storage_dtype=torch.float32,
                    std=None):
        """A randomly initialised trunk for LOW-LEVEL tests. Never a production path.

        ``std`` widens the initialisation so a tiny model's logits are not all near zero
        (which would make every comparison against it weak).
        """
        seed_int = int(seed)

        def _build():
            built = DPLMEncoder(config, storage_dtype=torch.float32)
            if std is not None:
                built.initialize_weights(std)
            if storage_dtype != torch.float32:
                built = built.to(storage_dtype)
                built.tie_weights()
            return built

        # Probe the ACTUAL allocation device (works under PyTorch 2.4+ ``with torch.device(...)``,
        # ``torch.set_default_device(...)``, and legacy ``torch.set_default_tensor_type(...)``) without
        # touching CUDA/MPS when allocating on CPU or meta. Seed and restore ONLY the generator(s) used,
        # with every seed mutation inside the restoration scope so any seeding error rolls back cleanly.
        target_device = torch.empty(0).device
        if target_device.type in ("cpu", "meta"):
            generator_state = torch.random.get_rng_state()
            try:
                torch.default_generator.manual_seed(seed_int)
                model = _build()
            finally:
                torch.random.set_rng_state(generator_state)
        elif target_device.type == "cuda":
            with torch.random.fork_rng(devices=[target_device]):
                torch.default_generator.manual_seed(seed_int)
                torch.cuda.default_generators[target_device.index].manual_seed(seed_int)
                model = _build()
        elif target_device.type == "mps":
            cpu_state = torch.random.get_rng_state()
            mps_state = torch.mps.get_rng_state()
            try:
                torch.default_generator.manual_seed(seed_int)
                torch.mps.manual_seed(seed_int)
                model = _build()
            finally:
                torch.random.set_rng_state(cpu_state)
                torch.mps.set_rng_state(mps_state)
        else:
            backend = getattr(torch, target_device.type, None)
            if backend is None:
                raise RuntimeError(
                    f"NativeDPLM.random_init cannot reproducibly seed and restore accelerator backend "
                    f"{target_device.type!r}: torch has no registered module torch.{target_device.type}"
                )
            def _as_int_scalar(val):
                if isinstance(val, (bool, np.bool_, np.timedelta64)) or not isinstance(val, numbers.Integral):
                    return None
                return int(val)

            if target_device.index is not None:
                index = int(target_device.index)
            elif callable(getattr(backend, "current_device", None)):
                try:
                    raw_idx = backend.current_device()
                except (TypeError, NotImplementedError):
                    raw_idx = None
                index = _as_int_scalar(raw_idx)
            else:
                index = None
            default_gens = getattr(backend, "default_generators", None)

            def _schema_type_accepts(t, expected):
                kind = t.kind() if hasattr(t, "kind") else str(t)
                if kind == "OptionalType":
                    inner = t.containedTypes()
                    return bool(inner) and _schema_type_accepts(inner[0], expected)
                if kind == "UnionType":
                    return any(_schema_type_accepts(c, expected) for c in t.containedTypes())
                if kind == "AnyType":
                    return True
                if expected == "int":
                    return kind in ("IntType", "NumberType", "SymIntType")
                if expected == "tensor":
                    return kind == "TensorType"
                if expected == "state_list":
                    if kind != "ListType":
                        return False
                    inner = t.containedTypes()
                    return bool(inner) and _schema_type_accepts(inner[0], "tensor")
                return False

            def _lookup_packet_overload(packet, ov_name, schema):
                ov = getattr(packet, ov_name or "default", None)
                ov_schema = getattr(ov, "_schema", None)
                if isinstance(ov_schema, type(schema)) and ov_schema == schema:
                    return ov
                qname = getattr(packet, "_qualified_op_name", None)
                if qname is not None and hasattr(torch._C, "_get_operation_overload"):
                    try:
                        op_dk_tags = torch._C._get_operation_overload(qname, ov_name)
                    except RuntimeError:
                        return None
                    if op_dk_tags is not None:
                        op_, op_dk_, tags = op_dk_tags
                        built_ov = torch._ops.OpOverload(packet, op_, op_dk_, schema, tags)
                        built_schema = getattr(built_ov, "_schema", None)
                        if isinstance(built_schema, type(schema)) and built_schema == schema:
                            return built_ov
                return None

            def _resolve_schema_callable(fn, n_args, *, arg_kinds=None):
                candidates = []
                if isinstance(fn, torch._ops.OpOverloadPacket):
                    for ov_name, schema in fn._schemas.items():
                        if hasattr(schema, "arguments"):
                            ov = _lookup_packet_overload(fn, ov_name, schema)
                            if ov is not None:
                                candidates.append((ov, schema))
                elif isinstance(fn, torch._ops.OpOverload):
                    if hasattr(fn, "_schema") and hasattr(fn._schema, "arguments"):
                        candidates.append((fn, fn._schema))
                elif hasattr(fn, "_opoverload") and hasattr(fn._opoverload, "_schema") and hasattr(fn._opoverload._schema, "arguments"):
                    candidates.append((fn._opoverload, fn._opoverload._schema))
                elif hasattr(fn, "_schema") and hasattr(fn._schema, "arguments"):
                    candidates.append((fn, fn._schema))
                elif hasattr(fn, "_schemas") and isinstance(fn._schemas, dict):
                    for ov_name, schema in fn._schemas.items():
                        if hasattr(schema, "arguments"):
                            ov = _lookup_packet_overload(fn, ov_name, schema)
                            if ov is not None:
                                candidates.append((ov, schema))
                for callable_obj, schema in candidates:
                    if any(
                        getattr(a, "kwarg_only", False)
                        and not (a.has_default_value() if hasattr(a, "has_default_value") else (getattr(a, "default_value", None) is not None))
                        for a in schema.arguments
                    ):
                        continue
                    pos = [a for a in schema.arguments if not getattr(a, "kwarg_only", False)]
                    min_pos = sum(
                        1 for a in pos
                        if not (a.has_default_value() if hasattr(a, "has_default_value") else (getattr(a, "default_value", None) is not None))
                    )
                    if not (min_pos <= n_args <= len(pos)):
                        continue
                    if arg_kinds is not None and any(
                        not _schema_type_accepts(getattr(a, "real_type", a.type), expected)
                        for a, expected in zip(pos[:n_args], arg_kinds)
                    ):
                        continue
                    return callable_obj
                return None

            def _resolve_callable(obj, attr, n_args, *, arg_kinds=None):
                fn = getattr(obj, attr, None)
                if fn is None:
                    return None
                if isinstance(fn, (torch._ops.OpOverloadPacket, torch._ops.OpOverload)):
                    return _resolve_schema_callable(fn, n_args, arg_kinds=arg_kinds)
                try:
                    sig = inspect.signature(fn)
                except (TypeError, ValueError):
                    return _resolve_schema_callable(fn, n_args, arg_kinds=arg_kinds)
                explicit_pos = [
                    p for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
                if len(explicit_pos) < n_args or (n_args == 0 and has_var_pos and not explicit_pos):
                    return _resolve_schema_callable(fn, n_args, arg_kinds=arg_kinds)
                try:
                    sig.bind(*([None] * n_args))
                    return fn
                except TypeError:
                    return None

            bulk_get = _resolve_callable(backend, "get_rng_state_all", 0)
            bulk_set = _resolve_callable(backend, "set_rng_state_all", 1, arg_kinds=("state_list",))
            bulk_seed = _resolve_callable(backend, "manual_seed_all", 1, arg_kinds=("int",))
            doc_get = _resolve_callable(backend, "get_rng_state", 1, arg_kinds=("int",))
            doc_set = _resolve_callable(backend, "set_rng_state", 2, arg_kinds=("tensor", "int"))
            doc_seed = bulk_seed
            raw_count_fn = getattr(backend, "device_count", None)
            single_get = _resolve_callable(backend, "get_rng_state", 0)
            single_set = _resolve_callable(backend, "set_rng_state", 1, arg_kinds=("tensor",))
            single_seed = _resolve_callable(backend, "manual_seed", 1, arg_kinds=("int",))

            def _query_device_count():
                if not callable(raw_count_fn):
                    return None
                try:
                    raw_count = raw_count_fn()
                except (TypeError, NotImplementedError):
                    return None
                return _as_int_scalar(raw_count)

            if default_gens is not None and index is not None and 0 <= index < len(default_gens):
                dev_gen = default_gens[index]
                cpu_state = torch.random.get_rng_state()
                dev_state = dev_gen.get_state()
                try:
                    torch.default_generator.manual_seed(seed_int)
                    dev_gen.manual_seed(seed_int)
                    model = _build()
                finally:
                    torch.random.set_rng_state(cpu_state)
                    dev_gen.set_state(dev_state)
            elif bulk_get is not None and bulk_set is not None and bulk_seed is not None:
                cpu_state = torch.random.get_rng_state()
                all_states = bulk_get()
                try:
                    torch.default_generator.manual_seed(seed_int)
                    bulk_seed(seed_int)
                    model = _build()
                finally:
                    torch.random.set_rng_state(cpu_state)
                    bulk_set(all_states)
            elif doc_get is not None and doc_set is not None and doc_seed is not None and (count := _query_device_count()) is not None:
                if count <= 0 or (index is not None and not (0 <= index < count)):
                    raise RuntimeError(
                        f"NativeDPLM.random_init: allocated device index {index} incompatible with "
                        f"torch.{target_device.type}.device_count()={count}"
                    )
                all_devices = list(range(count))
                cpu_state = torch.random.get_rng_state()
                dev_states = [doc_get(dev) for dev in all_devices]
                try:
                    torch.default_generator.manual_seed(seed_int)
                    doc_seed(seed_int)
                    model = _build()
                finally:
                    torch.random.set_rng_state(cpu_state)
                    for dev, state in zip(all_devices, dev_states):
                        doc_set(state, dev)
            elif single_get is not None and single_set is not None and single_seed is not None and hasattr(backend, "device") and index is not None:
                if target_device.index is not None:
                    dev_arg = target_device
                elif isinstance(target_device, torch.device):
                    dev_arg = torch.device(target_device.type, index)
                else:
                    dev_arg = type(target_device)(target_device.type, index)
                with backend.device(dev_arg):
                    cpu_state = torch.random.get_rng_state()
                    dev_state = single_get()
                    try:
                        torch.default_generator.manual_seed(seed_int)
                        single_seed(seed_int)
                        model = _build()
                    finally:
                        torch.random.set_rng_state(cpu_state)
                        single_set(dev_state)
            elif single_get is not None and single_set is not None and single_seed is not None and index in (None, 0) and _query_device_count() == 1:
                cpu_state = torch.random.get_rng_state()
                dev_state = single_get()
                try:
                    torch.default_generator.manual_seed(seed_int)
                    single_seed(seed_int)
                    model = _build()
                finally:
                    torch.random.set_rng_state(cpu_state)
                    single_set(dev_state)
            else:
                raise RuntimeError(
                    f"NativeDPLM.random_init cannot reproducibly seed and restore accelerator backend {target_device.type!r}"
                )
        return cls(model=model, config=config,
                   identity={"variant": str(label), "pretrained": False, "seed": int(seed),
                             "config": config.document(),
                             "storage_dtype": str(storage_dtype),
                             "compute_dtype": "torch.float32"},
                   load_record={"pretrained": False, "label": str(label),
                                "note": "random initialisation; not a pretrained model"})


_STATE_CACHE_NOTE = "torch.load(weights_only=True) of a pickle-only pytorch_model.bin"


def _read_state(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except (RuntimeError, ValueError):
        return torch.load(str(path), map_location="cpu", weights_only=True)


def load_pinned_dplm(weights_dir, *, pins, variant, device="cpu", storage_dtype=torch.float32,
                     dropout=None):
    """Verify, then strictly load a pinned DPLM variant. Never downloads, never random-inits.

    Order: file digests against the pins -> architecture from the pinned ``config.json``
    -> vocabulary -> the full key inventory (:func:`split_checkpoint_state`) -> a strict
    ``load_state_dict`` into a meta-device model. Weights are cast to ``storage_dtype`` on
    the way in; the model computes in fp32 regardless.
    """
    pins_lib.validate_pins(pins, label="the DPLM pins")
    entry = pins_lib.variant_entry(pins, variant)
    directory = Path(weights_dir)
    files = pins_lib.verify_variant_files(directory, entry)
    config = DPLMConfig.from_document(
        _read_json(directory / "config.json"),
        rope_theta=entry["architecture"]["rope_theta"], dropout=dropout)
    check_architecture(config, entry["architecture"])
    vocabulary = parse_vocab((directory / "vocab.txt").read_text(encoding="utf-8"))
    require(vocabulary == DPLM_VOCAB,
            "vocab.txt does not list the 33 DPLM tokens in the pinned id order")
    state = _read_state(directory / "pytorch_model.bin")
    clean, inventory = split_checkpoint_state(state, config)
    saved_frequencies, _ = validated_rotary_inv_freq(state, config)
    converted = {key: value.detach().to(dtype=storage_dtype, copy=True)
                 for key, value in clean.items()}
    del state, clean
    with torch.device("meta"):
        model = DPLMEncoder(config, storage_dtype=storage_dtype, initialize=False)
    model.load_state_dict(converted, strict=True, assign=True)
    # the meta-built buffer is still meta: materialize it (saved values, else analytical) on CPU
    # BEFORE the device move so the forward uses the released frequencies
    model.set_rotary_inv_freq(saved_frequencies if saved_frequencies is not None
                              else rotary_inv_freq(config.head_dim, config.rope_theta))
    model.tie_weights()
    require(all(parameter.device.type != "meta" for parameter in model.parameters()),
            "A parameter is still on the meta device after the strict load")
    require(model.lm_head.decoder.weight is model.esm.embeddings.word_embeddings.weight,
            "The output projection is no longer the input embedding after loading")
    model.eval()
    total = int(sum(parameter.numel() for parameter in model.parameters()))
    identity = {"variant": str(variant), "pretrained": True, "repo": entry["repo"],
                "revision": entry["revision"],
                "weights_sha256": entry["files"]["pytorch_model.bin"].get("sha256"),
                "config_sha256": entry["files"]["config.json"].get("sha256"),
                "config_git_blob_sha1": entry["files"]["config.json"].get("git_blob_sha1"),
                "vocab_git_blob_sha1": entry["files"]["vocab.txt"].get("git_blob_sha1"),
                "vocab_sha256": entry["files"]["vocab.txt"].get("sha256"),
                "pins_sha256": pins_lib.pins_digest(pins),
                # the base bytes an adapter trained against include their resting precision
                "storage_dtype": str(storage_dtype), "compute_dtype": "torch.float32"}
    record = {"pretrained": True, "parameters": total, "strict": True, "weights_only": True,
              "rotary_inv_freq_source": (inventory["preserved"]["rotary_inv_freq"]["encoding"]
                                         if "rotary_inv_freq" in inventory["preserved"]
                                         else "analytical (checkpoint carried no inv_freq)"),
              "storage_dtype": str(storage_dtype), "compute_dtype": "torch.float32",
              "reader": _STATE_CACHE_NOTE, "files": files, "inventory": inventory,
              "config": config.document(),
              "numerical_equivalence_with_pretrained_reference": "NOT ESTABLISHED: no reference "
              "logits for the released weights were available to this build"}
    return NativeDPLM(model=model.to(device), config=config, identity=identity,
                      load_record=record)


def _read_json(path):
    import json
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# diffusion: corruption and iterative reparameterized decoding
# ---------------------------------------------------------------------------

_STRATEGY = re.compile(r"^reparam-(uncond|cond)-(deterministic|stochastic[0-9.]+)-(linear|cosine)$")
_WEIGHTINGS = ("constant", "linear")


@dataclass(frozen=True)
class DiffusionSettings:
    """The explicit diffusion settings of a route. Every one is written in the config."""

    num_timesteps: int = 500
    weighting: str = "constant"
    decode_steps: int = 20
    decoding_strategy: str = "reparam-uncond-deterministic-linear"

    def __post_init__(self):
        object.__setattr__(self, "num_timesteps", int(self.num_timesteps))       # one value, one spelling: the identity hashes these
        object.__setattr__(self, "decode_steps", int(self.decode_steps))
        require(int(self.num_timesteps) >= 1, "num_timesteps must be positive")
        require(self.weighting in _WEIGHTINGS, f"weighting must be one of {_WEIGHTINGS}")
        require(int(self.decode_steps) >= 1, "decode_steps must be positive")
        require(_STRATEGY.match(self.decoding_strategy) is not None,
                f"decoding_strategy {self.decoding_strategy!r} is not "
                "reparam-<uncond|cond>-<deterministic|stochasticN>-<linear|cosine>")

    @classmethod
    def from_block(cls, block):
        block = dict(block or {})
        unknown = sorted(set(block) - {"num_timesteps", "weighting", "decode_steps",
                                       "decoding_strategy"})
        require(not unknown, f"Unknown diffusion setting(s) {unknown}")
        return cls(**block)

    def document(self):
        return {"num_timesteps": int(self.num_timesteps), "weighting": self.weighting,
                "decode_steps": int(self.decode_steps),
                "decoding_strategy": self.decoding_strategy,
                "sampling": "gumbel_argmax (noise scale 1.0), canonical residues only"}


def non_special_mask(tokens, *, immutable=None):
    """Upstream ``get_non_special_symbol_mask``: not pad, not cls, not eos, not ``immutable``."""
    mask = (tokens.ne(DPLM_PAD_ID) & tokens.ne(DPLM_CLS_ID) & tokens.ne(DPLM_EOS_ID))
    if immutable is not None:
        mask = mask & ~immutable
    return mask


def q_sample(x0, t, maskable, uniform, *, num_timesteps, mask_id=DPLM_MASK_ID):
    """Absorbing-state corruption: mask each maskable position with probability ``t / T``.

    ``uniform`` is a ``(B, T)`` tensor of ``U[0, 1)`` draws supplied by the caller, so a
    training step's corruption is reproducible from the checkpointed mask generator.
    """
    threshold = (t.to(torch.float32) / float(num_timesteps))[:, None]
    mask = (uniform < threshold) & maskable
    return {"x_t": x0.masked_fill(mask, int(mask_id)), "t": t, "mask_mask": mask}


def diffusion_weights(t, *, num_timesteps, weighting):
    """Per-row loss weight: constant 1, or ``(T - (t - 1)) / T`` (upstream's ``linear``)."""
    t = t.to(torch.float32)
    if weighting == "constant":
        return torch.ones_like(t)
    require(weighting == "linear", f"Unknown weighting {weighting!r}")
    return (float(num_timesteps) - (t - 1.0)) / float(num_timesteps)


def _gumbel(shape, device, generator):
    uniform = torch.rand(shape, generator=generator, device=device)
    return -torch.log(-torch.log(uniform + 1e-8) + 1e-8)


def topk_masking(scores, cutoff_len, *, stochastic=False, temperature=1.0, generator=None):
    """Upstream ``topk_masking``: True on the ``cutoff_len`` lowest scores of each row."""
    adjusted = scores
    if stochastic:
        adjusted = scores + float(temperature) * _gumbel(scores.shape, scores.device, generator)
    ordered = adjusted.sort(-1)[0]
    cutoff = ordered.gather(dim=-1, index=cutoff_len)
    return adjusted < cutoff


#: How the sites to re-mask are chosen. ``upstream_threshold`` is the reference: strictly below the
#: k-th smallest score, so a tie at the cutoff re-masks FEWER than k sites (none, when all are tied).
#: ``exact_count_stable_rank_v1`` re-masks exactly the scheduled number, ties broken toward the lower
#: position, and exists because ``<=`` is not the fix: it re-masks every tied site at every step.
SELECTION_UPSTREAM = "upstream_threshold"
SELECTION_EXACT = "exact_count_stable_rank_v1"
TIE_RULE = {SELECTION_UPSTREAM: "strictly-below-cutoff: tied sites at the cutoff are never selected",
            SELECTION_EXACT: "stable ascending sort: among equal scores the lower position is re-masked first"}


def topk_masking_exact(scores, cutoff_len, *, eligible=None, stochastic=False, temperature=1.0,
                       generator=None):
    """True on exactly ``cutoff_len`` ELIGIBLE sites of each row: the lowest scores, ties to the lower index.

    Selection is by stable-``argsort`` rank (``rank < k``), not by comparing a score to a cutoff, so the
    count is exact however many scores tie. ``cutoff_len`` is ``(B, 1)`` and must lie in
    ``[0, eligible sites of that row]`` (zero re-masks nothing; the row's full count re-masks every
    eligible site). Ineligible sites (pads, specials, immutable scaffold) are never selected, and the
    stochastic mode draws its Gumbel noise exactly as the upstream helper does, so the RNG advances
    identically in both modes.
    """
    adjusted = scores
    if stochastic:
        adjusted = scores + float(temperature) * _gumbel(scores.shape, scores.device, generator)
    if eligible is None:
        eligible = torch.ones_like(scores, dtype=torch.bool)
    cutoff = cutoff_len.to(torch.long)
    available = eligible.sum(1, keepdim=True)
    require(bool(((cutoff >= 0) & (cutoff <= available)).all()),
            f"A re-mask count lies outside [0, eligible sites]: counts {cutoff.flatten().tolist()}, "
            f"eligible {available.flatten().tolist()}")
    require(not bool(torch.isnan(adjusted[eligible]).any()), "An eligible score is NaN; it has no rank")
    # Ineligible sites are keyed +inf so they rank last. An eligible +inf would TIE with them, and the
    # stable order could then hand its rank to an ineligible site at a lower position.
    require(not bool(torch.isposinf(adjusted[eligible]).any()), "An eligible score is +inf; it would tie with "
                                                              "the ineligible sentinel")
    keyed = adjusted.masked_fill(~eligible, math.inf)        # ineligible sites rank last, whatever they hold
    order = keyed.argsort(dim=-1, stable=True)
    ranks = order.argsort(dim=-1, stable=True)
    return (ranks < cutoff) & eligible


def _reparam_step(output_tokens, output_scores, cur_tokens, cur_scores, *, strategy,
                  xt_neq_x0, non_special, t, max_step, generator, selection=SELECTION_UPSTREAM):
    """One ``_reparam_decoding`` update (upstream ``dplm.py``). Returns the new state."""
    require(selection in (SELECTION_UPSTREAM, SELECTION_EXACT), f"Unknown remasking selection {selection!r}")
    _, condition, topk_mode, schedule = strategy.split("-")
    rate = 1.0 - t / max_step if schedule == "linear" else math.cos(t / max_step * math.pi * 0.5)
    eligible_count = non_special.sum(1, keepdim=True)
    if selection == SELECTION_EXACT and schedule == "linear":
        # floor(n * (T - t) / T) in integers: ``n * (1 - t/T)`` in floats can land one below an integer
        # (7 * (1 - 3/7) is 3.9999999999999996) and silently under-mask.
        cutoff_len = (eligible_count * (int(max_step) - int(t))) // int(max_step)
    else:
        cutoff_len = (eligible_count.to(output_scores.dtype) * rate).long()
    scores_for_topk = cur_scores.masked_fill(~non_special, 1000.0)
    stochastic = topk_mode.startswith("stochastic")
    noise_scale = float(topk_mode.replace("stochastic", "")) if stochastic else 0.0
    if selection == SELECTION_EXACT:
        lowest_k = topk_masking_exact(cur_scores, cutoff_len, eligible=non_special, stochastic=stochastic,
                                      temperature=noise_scale * rate, generator=generator)
    elif stochastic:
        lowest_k = topk_masking(scores_for_topk, cutoff_len, stochastic=True,
                                temperature=noise_scale * rate, generator=generator)
    else:
        lowest_k = topk_masking(scores_for_topk, cutoff_len, stochastic=False)
    if condition == "cond":
        not_v1_t = (cur_tokens == output_tokens) & (cur_scores < output_scores) & lowest_k
    else:
        not_v1_t = lowest_k
    not_v2_t = lowest_k
    masked_to_noise = (~xt_neq_x0 & not_v1_t) | (xt_neq_x0 & not_v2_t)
    output_tokens = output_tokens.masked_fill(masked_to_noise, DPLM_MASK_ID)
    output_scores = output_scores.masked_fill(masked_to_noise, -math.inf)
    masked_to_x0 = xt_neq_x0 & ~not_v2_t
    output_tokens = torch.where(masked_to_x0, cur_tokens, output_tokens)
    output_scores = torch.where(masked_to_x0, cur_scores, output_scores)
    new_xt_neq_x0 = (xt_neq_x0 | not_v1_t) & not_v2_t
    return new_xt_neq_x0, output_tokens, output_scores


@dataclass
class DecodeResult:
    """A decode: native tokens, the canonical residue at each design slot, and its honesty."""

    native_tokens: object
    canonical: object
    design: object
    forward_calls: int
    steps: int
    strategy: str
    history: list = field(default_factory=list)
    temperature: float = 1.0
    confidence: str = "upstream"
    selection: str = SELECTION_UPSTREAM

    def document(self):
        return {"strategy": self.strategy, "steps": int(self.steps),
                "temperature": self.temperature, "remasking_confidence": self.confidence,
                "remasking_selection": self.selection, "remasking_tie_rule": TIE_RULE[self.selection],
                "denoiser_forward_calls": int(self.forward_calls),
                "canonical_only": True, "immutable_scaffold_verified": True,
                "trajectory_logprob": None,
                "trajectory_logprob_note": (
                    "None on purpose. The reparameterized trajectory scores tokens by the argmax "
                    "of Gumbel-perturbed log-softmax and re-masks by those scores; nothing in it is "
                    "a normalized log probability, so none is reported.")}


@torch.no_grad()
def iterative_reparam_decode(logits_fn, tokens, immutable, *, steps, strategy, generator=None,
                             canonical_ids, keep_history=False, temperature=1.0,
                             confidence="upstream"):
    """Upstream ``generate`` with ``partial_masks``, restricted to the canonical residues.

    ``tokens`` are native ids whose scaffold positions hold real residues; ``immutable`` is
    ``True`` there (upstream's ``partial_masks``). Design positions start as ``<mask>`` and
    are the only positions that ever change; the result is asserted to leave every other
    position byte-identical and to contain no ``<mask>`` and no non-canonical token.
    """
    require(_STRATEGY.match(strategy) is not None, f"Unsupported decoding strategy {strategy!r}")
    require(int(steps) >= 1, "Decoding needs at least one step")
    require(math.isfinite(temperature) and temperature > 0, "Temperature must be positive and finite")
    require(confidence in ("upstream", "model"), "Unknown remasking confidence")
    # The upstream perturbed-logit confidence stays the reference default and keeps the upstream
    # threshold selection (ties included). Model confidence is this repository's own mode, so it is the
    # one that re-masks exactly the scheduled number; the departure is recorded in the result.
    selection = SELECTION_EXACT if confidence == "model" else SELECTION_UPSTREAM
    design = non_special_mask(tokens, immutable=immutable)
    require(bool(design.any(dim=1).all()), "A row has no design position to decode")
    vocabulary = tokens.new_zeros(DPLM_VOCAB_SIZE, dtype=torch.bool)
    vocabulary[canonical_ids.to(tokens.device)] = True
    prev_tokens = tokens.masked_fill(design, DPLM_MASK_ID)
    prev_scores = torch.zeros(tokens.shape, dtype=torch.float32, device=tokens.device)
    prev_masks = design.clone()
    history, forwards = [], 0
    for step in range(int(steps)):
        logits = logits_fn(prev_tokens).to(torch.float32)
        forwards += 1
        logits = logits.masked_fill(~vocabulary, -math.inf)
        noisy = logits + temperature * _gumbel(logits.shape, logits.device, generator)
        cur_scores, cur_tokens = torch.log_softmax(noisy, dim=-1).max(dim=-1)
        if confidence == "model":
            cur_scores = logits.log_softmax(dim=-1).gather(-1, cur_tokens.unsqueeze(-1)).squeeze(-1)
        new_tokens = torch.where(design, cur_tokens, prev_tokens)
        new_scores = torch.where(design, cur_scores, prev_scores)
        prev_masks, prev_tokens, prev_scores = _reparam_step(
            prev_tokens.clone(), prev_scores.clone(), new_tokens, new_scores, strategy=strategy,
            xt_neq_x0=prev_masks, non_special=design, t=step + 1, max_step=int(steps),
            generator=generator, selection=selection)
        if keep_history:
            history.append(prev_tokens.clone())
    require(bool(torch.equal(prev_tokens[~design], tokens[~design])),
            "Decoding changed a scaffold position. The non-design residues are immutable.")
    final = prev_tokens[design]
    require(bool(vocabulary[final].all()),
            "Decoding left a <mask> or a non-canonical token in a design position")
    return DecodeResult(native_tokens=prev_tokens, canonical=None, design=design,
                        forward_calls=forwards, steps=int(steps), strategy=strategy,
                        history=history, temperature=float(temperature), confidence=confidence,
                        selection=selection)


# ---------------------------------------------------------------------------
# the conditioned wrapper the route services use
# ---------------------------------------------------------------------------

# /2 records the ordered family, bin and assay vocabularies (and whether the model is conditioned
# at all). /1 recorded none of that, so a /1 file's table rows have no stated meaning: the
# identifiers stay readable, with their historical semantics, but a /1 file that carries
# condition tables is usable for named requests only through ``migrate_legacy_checkpoint``.
FORMAT_FULL_V1 = "dplm-full/1"
FORMAT_ADAPTER_V1 = "dplm-adapter-only/1"
FORMAT_FULL = "dplm-full/2"
FORMAT_ADAPTER = "dplm-adapter-only/2"
LEGACY_FORMATS = {FORMAT_FULL_V1: FORMAT_FULL, FORMAT_ADAPTER_V1: FORMAT_ADAPTER}
MAPPING_EVIDENCE_SCHEMA = "dplm-condition-mapping-evidence/1"
MIGRATION_RECORD_SCHEMA = "dplm-checkpoint-migration/1"
_EXPORT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
#: The merge statuses ``checkpoint_state`` actually emits.
MERGE_STATUSES = ("not_merged", "merged", "adapters_dropped")
_CONDITION_TABLE_KEYS = ("condition_family.weight", "condition_bin.weight", "condition_assay.weight")
_VOCABULARY_NAMES = ("families", "bins", "assays")


class LegacyConditionMappingUnsupported(ValueError):
    """A legacy checkpoint's condition rows have no established meaning.

    Loading it would answer named requests from rows that may mean something else. It is a
    ``ValueError`` so every existing refusal handler still catches it.
    """


def _is_lossless_cast(source, target):
    """Whether every value of ``source`` is exactly representable in ``target`` (same dtype, or strictly wider)."""
    if source == target:
        return True
    if not (source.is_floating_point and target.is_floating_point):   # properties, not methods
        return False
    s, t = torch.finfo(source), torch.finfo(target)
    return t.eps <= s.eps and t.max >= s.max and t.tiny <= s.tiny


def state_tensors_digest(state):
    """SHA-256 over a flat tensor mapping: names, dtypes, shapes and raw bytes, order-independent."""
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()) if tensor.numel() else b"")      # no per-tensor copy
    return digest.hexdigest()


def _canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _well_formed_vocabulary(vocabulary):
    """``None`` when ``vocabulary`` is a complete conditioned vocabulary, else the defect."""
    if not isinstance(vocabulary, dict) or vocabulary.get("conditioned") is not True:
        return "it does not describe a conditioned model"
    for name in _VOCABULARY_NAMES:
        entries = vocabulary.get(name)
        if (not isinstance(entries, list) or not entries
                or not all(isinstance(e, str) and e for e in entries) or len(set(entries)) != len(entries)):
            return f"{name!r} is not a nonempty list of distinct names"
    if vocabulary["bins"][-1] != "null" or vocabulary["assays"][-1] != "null":
        return "the dropped-condition entry 'null' must be the last bin and the last assay"
    return None


def qualify_legacy_checkpoint(state, meta, *, evidence=None):
    """Classify a checkpoint for named-request use WITHOUT changing or loading anything.

    Returns ``{"status": ..., "reason": ...}`` with status one of ``current`` (a /2 file),
    ``unconditioned_empty_tables`` (a /1 file whose three condition tables demonstrably hold no
    rows, so there is nothing to misread), ``migratable`` (a /1 conditioned file whose mapping
    ``evidence`` establishes and binds to these exact tensors), or
    ``unsupported_for_named_requests`` (a /1 conditioned file whose mapping is unknown or whose
    evidence does not bind to it).
    """
    unsupported = lambda why: {"status": "unsupported_for_named_requests", "reason": why}  # noqa: E731
    if not isinstance(meta, dict) or "format" not in meta:
        return unsupported("the checkpoint carries no format block")
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        return unsupported("the checkpoint state is not a flat mapping of tensors")
    # Only the identifiers this module writes are current. An unrecognised one is not "current by
    # default": nothing says what its condition rows mean.
    if meta["format"] in (FORMAT_FULL, FORMAT_ADAPTER):
        return {"status": "current", "reason": f"{meta['format']!r} records its own vocabulary"}
    if meta["format"] not in LEGACY_FORMATS:
        return unsupported(f"{meta['format']!r} is not a format this reader supports")
    if meta.get("token_layout", LEGACY_TOKEN_LAYOUT) != LEGACY_TOKEN_LAYOUT:
        return unsupported(f"{meta['format']!r} predates the token_layout field yet claims token_layout "
                           f"{meta['token_layout']!r}: a file trained through the public boundary is the legacy layout, and "
                           "migration must not copy a claim the format cannot make")
    malformed = [key for key in _CONDITION_TABLE_KEYS if key in state and state[key].dim() < 1]
    if malformed:
        return unsupported(f"the condition table(s) {malformed} are not at least one-dimensional")
    rows = {key: int(state[key].shape[0]) for key in _CONDITION_TABLE_KEYS if key in state}
    if len(rows) == len(_CONDITION_TABLE_KEYS) and not any(rows.values()):
        return {"status": "unconditioned_empty_tables",
                "reason": "all three condition tables hold zero rows, so no request can be misread"}
    if evidence is None:
        return unsupported(f"{meta['format']!r} predates recorded vocabularies and no independently "
                           "frozen mapping evidence was supplied")
    if not isinstance(evidence, dict) or evidence.get("schema") != MAPPING_EVIDENCE_SCHEMA:
        return unsupported(f"the evidence is not a {MAPPING_EVIDENCE_SCHEMA!r} record")
    if not isinstance(evidence.get("source"), str) or not evidence["source"].strip():
        return unsupported("the evidence does not say where the mapping was independently frozen")
    if evidence.get("checkpoint_state_sha256") != state_tensors_digest(state):
        return unsupported("the evidence is not bound to this checkpoint: its tensor digest differs")
    vocabulary = evidence.get("condition_vocabulary")
    defect = _well_formed_vocabulary(vocabulary)
    if defect:
        return unsupported(f"the evidence vocabulary is malformed: {defect}")
    for key, name in zip(_CONDITION_TABLE_KEYS, _VOCABULARY_NAMES):
        if key not in rows or rows[key] != len(vocabulary[name]):
            return unsupported(f"the evidence lists {len(vocabulary[name])} {name} but the checkpoint's "
                               f"{key} has {rows.get(key)} rows")
    return {"status": "migratable", "reason": "the evidence is frozen, bound to these tensors and sized to its tables"}


def migrate_legacy_checkpoint(state, meta, *, evidence):
    """Re-label a legacy conditioned checkpoint as /2, given evidence of its original mapping.

    Returns ``(state, new_meta, record)``. The tensors are not touched, and neither is the
    legacy file: ``new_meta`` is a new document. ``record`` is the separate artifact that keeps
    the evidence and the old and new digests, so the claim "these rows mean this" stays
    inspectable and reversible. Anything the evidence does not establish raises
    :class:`LegacyConditionMappingUnsupported`.
    """
    verdict = qualify_legacy_checkpoint(state, meta, evidence=evidence)
    if verdict["status"] != "migratable":
        raise LegacyConditionMappingUnsupported(
            f"This checkpoint cannot be migrated for named-request use ({verdict['status']}): "
            f"{verdict['reason']}")
    vocabulary = {"conditioned": True, **{name: list(evidence["condition_vocabulary"][name])
                                           for name in _VOCABULARY_NAMES}}
    state_digest = state_tensors_digest(state)
    new_meta = {**meta, "format": LEGACY_FORMATS[meta["format"]], "condition_vocabulary": vocabulary,
                "condition_dropout": evidence.get("condition_dropout"),
                # A /1 file predates export blocks. The migrated file's is derived from its tensors
                # alone (an unmerged state), so it is verifiable like any native /2 file.
                "export": meta.get("export") or {
                    "merge_status": "not_merged", "source_adapter": None, "export_dtype": None,
                    "tensor_dtypes": sorted({str(tensor.dtype) for tensor in state.values()}),
                    "state_sha256": state_digest},
                "migrated_from": {"format": meta["format"], "meta_sha256": _canonical_digest(meta),
                                  "evidence_sha256": _canonical_digest(evidence)}}
    record = {"schema": MIGRATION_RECORD_SCHEMA, "evidence": evidence,
              "old": {"format": meta["format"], "state_sha256": state_digest,
                      "meta_sha256": _canonical_digest(meta)},
              "new": {"format": new_meta["format"], "state_sha256": state_digest,
                      "meta_sha256": _canonical_digest(new_meta)},
              "tensors_changed": False}
    return state, new_meta, record


@dataclass(frozen=True)
class LoraSettings:
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.1

    def __post_init__(self):
        object.__setattr__(self, "rank", int(self.rank))                           # ``alpha=8`` and ``alpha=8.0`` are one setting
        object.__setattr__(self, "alpha", float(self.alpha))
        object.__setattr__(self, "dropout", float(self.dropout))
        require(int(self.rank) >= 1, "LoRA rank must be positive")
        require(float(self.alpha) > 0, "LoRA alpha must be positive")
        require(0.0 <= float(self.dropout) < 1.0, "LoRA dropout must be in [0, 1)")

    @classmethod
    def from_block(cls, block):
        block = dict(block)
        unknown = sorted(set(block) - {"rank", "alpha", "dropout"})
        require(not unknown, f"Unknown LoRA setting(s) {unknown}")
        return cls(**block)

    def document(self):
        return {"rank": int(self.rank), "alpha": float(self.alpha),
                "dropout": float(self.dropout), "targets": list(LORA_TARGETS),
                "target_rule": "exact module paths inside every layer; each wrapped exactly once"}


_ROW_SHAPE = re.compile(r"<R+>\|(<R+>)?")


def _require_legacy_public_rows(tokens):
    """Training rows must be the legacy public layout: ``<VH>|<VL>`` or ``<VH>|`` (heavy-only), then padding only.

    A checkpoint's ``token_layout`` is a DECLARATION: it says which layout this model's public methods assume. The training entry
    point is where that becomes true, so a row that is anything else (a separator removed, a chain's ``<`` dropped, padding in the
    middle) is refused here, instead of being translated into the OTHER layout's native row and trained on while the checkpoint
    still says legacy."""
    specials = {ABLANG_START_ID: "<", ABLANG_END_ID: ">", ABLANG_SEP_ID: "|", ABLANG_PAD_ID: "p"}
    for index, row in enumerate(torch.as_tensor(tokens, dtype=torch.long).tolist()):
        shape = "".join(specials.get(token, "R") for token in row).rstrip("p")
        require(_ROW_SHAPE.fullmatch(shape) is not None,
                f"Row {index} is not the legacy_double_eos public layout '<VH>|<VL>' (or '<VH>|' heavy-only, then padding), so "
                "training on it would put a different layout under a checkpoint that says legacy")


#: One symbol per native id class, so a row's STRUCTURE is one string a regular expression can fully match: ``<`` is ``<cls>``,
#: ``>`` is ``<eos>``, ``p`` is ``<pad>``, ``R`` is one of the twenty canonical residues, and every other id (``<unk>``, ``X``, ``B``,
#: ``U``, ``Z``, ``O``, ``.``, ``-``, ``<null_1>``, ``<mask>``, anything outside ``[0, 33)``) is ``x``, which no grammar contains.
_NATIVE_ROW_SYMBOLS = {DPLM_CLS_ID: "<", DPLM_EOS_ID: ">", DPLM_PAD_ID: "p", **{native: "R" for native in DPLM_CANONICAL_IDS}}
#: The complete CLEAN native row of each layout (a light block is optional, so paired and heavy-only rows share a batch; only a
#: contiguous trailing ``<pad>`` suffix may be skipped). ``(description for the error message, compiled grammar)``.
_NATIVE_ROW_GRAMMARS = {
    "single_eos": ("<cls> R+ <eos> (<cls> R+ <eos>)? <pad>*", re.compile(r"<R+>(<R+>)?p*")),
    "legacy_double_eos": ("<cls> R+ <eos> <eos> (<cls> R+ <eos>)? <pad>*", re.compile(r"<R+>>(<R+>)?p*")),
}
#: Integer torch dtypes the native boundary accepts (a name is skipped on a torch that lacks it). Not ``bool``, not a float.
_NATIVE_INTEGER_DTYPES = tuple(getattr(torch, name) for name in ("uint8", "int8", "int16", "int32", "int64", "uint16", "uint32", "uint64")
                               if hasattr(torch, name))
#: ``memoryview`` formats that are ONE integer: a single ``struct`` integer code, optionally led by exactly one byte-order prefix
#: (``@ = < > !``; NumPy exports ``>i`` for a big-endian array and ctypes exports ``<i``). Not ``?`` (bool), ``c`` (a byte character), a
#: float (``e``, ``f``, ``d``), ``P`` (a pointer), a multi-field or structured format, or a doubled prefix.
_NATIVE_MEMORYVIEW_INTEGER_FORMAT = re.compile(r"[@=<>!]?[bBhHiIlLqQnN]")
#: The prefixes ``memoryview.tolist`` cannot decode (it reads a lone native code, or ``@`` + code, and nothing else).
_EXPLICIT_BYTE_ORDER_PREFIXES = ("=", "<", ">", "!")


def _is_integer_id(value):
    """Whether ``value`` is an integer id: any ``numbers.Integral`` (Python int, NumPy integer, ``sympy.Integer``, ...),
    and not a bool, ``np.bool_`` or NumPy time delta (which NumPy registers as a signed integer). A float is never one,
    even when it is integral-valued (``0.0``)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_, np.timedelta64))


def _memoryview_as_int_lists(view, *, row_index=None, layout=None):
    """A 1-D or 2-D integer ``memoryview`` (format and ndim already validated) as Python ints.

    ``memoryview.tolist`` decodes only the native format, and ``np.asarray`` raises ``BufferError`` on valid indirect buffers
    (non-negative ``suboffsets``). ``view.tobytes()`` copies every element in logical C order across arbitrary strides and suboffsets,
    and ``struct.iter_unpack`` decodes every single-integer struct format (``>i``, ``<q``, ``=l``, ``!H``, ...) into exact Python ints."""
    prefix = (
        f"Row {row_index} (declared layout {layout!r}) "
        if row_index is not None
        else (f"(declared layout {layout!r}) " if layout is not None else "")
    )
    try:
        mv_format = view.format
        mv_ndim = view.ndim
        mv_shape = tuple(view.shape)
        if not mv_format.startswith(_EXPLICIT_BYTE_ORDER_PREFIXES):
            return view.tolist()
        raw = view.tobytes()
        flat = [item[0] for item in struct.iter_unpack(mv_format, raw)]
    except (ValueError, TypeError, BufferError, struct.error) as error:
        raise ValueError(
            f"Native token ids: {prefix}cannot decode integer memoryview: {error}"
        ) from error
    if mv_ndim == 1:
        width = mv_shape[0]
        require(len(flat) == width,
                f"Native token ids: {prefix}integer memoryview of shape {mv_shape} decoded {len(flat)} entries, expected {width}")
        return flat
    batch, width = mv_shape
    require(len(flat) == batch * width,
            f"Native token ids: {prefix}integer memoryview of shape {mv_shape} decoded {len(flat)} entries, expected {batch * width}")
    return [flat[i * width:(i + 1) * width] for i in range(batch)]


def _snapshot_numpy_array(arr, *, expected_ndim, layout, row_index=None, expected_width=None, max_positions=None):
    """Atomically snapshot a mutable ``np.ndarray`` into an unshared private copy and validate THAT copy before ``tolist()``.

    Checking ``arr`` before copying avoids allocating on an already-invalid or oversized array; re-checking ``snap.ndim``,
    ``snap.dtype`` and ``snap.shape`` on the private unshared copy closes TOCTOU mutations (such as changing ``arr.dtype``
    to ``timedelta64[ns]`` or resizing ``arr``) between validation and ``tolist()``."""
    prefix = f"Row {row_index} (declared layout {layout!r})" if row_index is not None else f"(declared layout {layout!r})"
    try:
        if np.ma.isMaskedArray(arr) and np.ma.is_masked(arr):
            raise ValueError(f"Native token ids must be integers; {prefix} is a masked numpy array with missing entries")
        arr_ndim = arr.ndim
        arr_dtype = arr.dtype
        arr_shape = tuple(arr.shape)
    except ReferenceError as error:
        raise ValueError(f"Native token ids: {prefix} is a dead weakref proxy: {error}") from error
    require(arr_dtype.kind in "iu",
            f"Native token ids must be an integer array; {prefix} got non-integer dtype {arr_dtype} "
            "(a bool, float, time-delta or object array is refused)")
    require(arr_ndim == expected_ndim,
            f"Native token ids must be a 2-D (B, L) batch: {prefix} is a {arr_ndim}-D numpy array, expected {expected_ndim}-D")
    if expected_ndim == 2:
        require(arr_shape[0] > 0 and arr_shape[1] > 0,
                f"Native token ids must be a 2-D (B, L) batch with B > 0 and L > 0, got shape {arr_shape}")
        _require_width_within_limit(arr_shape[1], max_positions=max_positions, layout=layout)
    elif expected_width is not None:
        require(arr_shape == (expected_width,),
                f"Native token rows changed length while reading (declared layout {layout!r}): "
                f"Row {row_index} now has shape {arr_shape}, expected ({expected_width},)")
    try:
        snap = np.array(arr, copy=True, subok=False)
    except ReferenceError as error:
        raise ValueError(f"Native token ids: {prefix} became a dead weakref proxy while reading: {error}") from error
    require(snap.dtype.kind in "iu",
            f"Native token ids must be an integer array; {prefix} changed to non-integer numpy dtype {snap.dtype} while reading")
    require(snap.ndim == expected_ndim,
            f"Native token ids must be a 2-D (B, L) batch: {prefix} changed to a {snap.ndim}-D numpy array while reading")
    if expected_ndim == 2:
        require(snap.shape[0] > 0 and snap.shape[1] > 0,
                f"Native token ids must be a 2-D (B, L) batch with B > 0 and L > 0, got shape {snap.shape}")
        _require_width_within_limit(snap.shape[1], max_positions=max_positions, layout=layout)
    elif expected_width is not None:
        require(snap.shape == (expected_width,),
                f"Native token rows changed length while reading (declared layout {layout!r}): "
                f"Row {row_index} now has shape {snap.shape}, expected ({expected_width},)")
    return snap.tolist()


def _sparse_as_int_lists(tensor, shape, *, layout):
    """A sparse integer tensor whose ``shape`` is already a valid ``(B, L)`` as nested Python ints, or a ``ValueError``.

    All 2-D sparse layouts (COO with ``sparse_dim`` in 0/1/2, plus compressed CSR/CSC/BSR/BSC) are validated and read directly
    from their raw index/offset/value buffers in exact Python ints without calling ``to_dense()``:
    * ``to_dense`` and ``coalesce`` lack CPU kernels for ``uint16``/``uint32``/``uint64`` and add duplicate COO entries in
      modular arithmetic (so ``2**64 + 5`` would read as ``5``).
    * Reading compressed CSR/CSC/BSR/BSC directly validates offsets, bounds, and block dimensions before any expansion and
      reports row-and-layout diagnostics independently of PyTorch's backend invariant checks."""
    batch, width = shape
    rows = [[0] * width for _ in range(batch)]
    if tensor.layout == torch.sparse_coo and tensor.sparse_dim() in (0, 1, 2):
        sdim = tensor.sparse_dim()
        raw_indices = tensor._indices()
        raw_values = tensor._values()
        require(raw_indices.dtype in (torch.int32, torch.int64) and raw_indices.ndim == 2 and raw_indices.shape[0] == sdim,
                f"Native token ids (declared layout {layout!r}): COO indices must be a ({sdim}, nnz) int32/int64 tensor, got {raw_indices.dtype} {tuple(raw_indices.shape)}")
        nnz = int(raw_indices.shape[1])
        expected_val_shape = (nnz,) if sdim == 2 else ((nnz, width) if sdim == 1 else (nnz, batch, width))
        require(tuple(raw_values.shape) == expected_val_shape,
                f"Native token ids (declared layout {layout!r}): COO values must have shape {expected_val_shape}, got {tuple(raw_values.shape)}")
        coalesced = bool(tensor.is_coalesced())
        values = raw_values.tolist()                                                      # raw storage: valid whether or not coalesced
        if sdim == 0:
            if coalesced:
                require(nnz <= 1,
                        f"Native token ids (declared layout {layout!r}): 0-sparse COO tensor marked coalesced has {nnz} entries (at most 1 allowed)")
            for matrix in values:
                for row_index, row_values in enumerate(matrix):
                    target = rows[row_index]
                    for column, value in enumerate(row_values):
                        target[column] += value
        elif sdim == 1:
            indices = raw_indices.tolist()
            prev_row = -1
            for row, row_values in zip(indices[0], values):
                require(0 <= row < batch,
                        f"Native token ids (declared layout {layout!r}): Row {row} of a hybrid COO tensor is outside batch size {batch}")
                if coalesced:
                    require(row > prev_row,
                            f"Native token ids (declared layout {layout!r}): Row {row} breaks coalesced hybrid COO ordering after Row {prev_row}")
                    prev_row = row
                target = rows[row]
                for column, value in enumerate(row_values):
                    target[column] += value
        else:
            indices = raw_indices.tolist()
            prev_coord = (-1, -1)
            for row, column, value in zip(indices[0], indices[1], values):
                require(0 <= row < batch and 0 <= column < width,
                        f"Native token ids (declared layout {layout!r}): Row {row} has a sparse entry at ({row}, {column}) outside shape {shape}")
                if coalesced:
                    require((row, column) > prev_coord,
                            f"Native token ids (declared layout {layout!r}): Row {row} coordinate ({row}, {column}) breaks coalesced COO ordering after {prev_coord}")
                    prev_coord = (row, column)
                rows[row][column] += value
        return rows

    def _require_compressed_index_buffers(comp_t, plain_t, kind_name):
        require(
            comp_t.ndim == 1 and plain_t.ndim == 1
            and comp_t.dtype in (torch.int32, torch.int64) and plain_t.dtype == comp_t.dtype
            and comp_t.stride(0) == 1 and plain_t.stride(0) == 1,
            f"Native token ids (declared layout {layout!r}): {kind_name} index buffers must be 1-D with matching int32/int64 dtypes "
            f"and unit stride, got {comp_t.dtype} {tuple(comp_t.shape)} stride={comp_t.stride()} and "
            f"{plain_t.dtype} {tuple(plain_t.shape)} stride={plain_t.stride()}",
        )
        return comp_t.tolist(), plain_t.tolist()

    if tensor.layout == torch.sparse_csr:
        crow, col = _require_compressed_index_buffers(tensor.crow_indices(), tensor.col_indices(), "CSR")
        nnz = len(col)
        vals_t = tensor.values()
        require(vals_t.ndim == 1 and vals_t.shape[0] == nnz,
                f"Native token ids (declared layout {layout!r}): CSR values must have shape ({nnz},), got {tuple(vals_t.shape)}")
        vals = vals_t.tolist()
        require(len(crow) == batch + 1,
                f"Native token ids (declared layout {layout!r}): malformed CSR offsets length {len(crow)} for shape {shape}")
        require(crow[0] == 0, f"Native token ids (declared layout {layout!r}): Row 0 CSR start offset must be 0, got {crow[0]}")
        for row in range(batch):
            start, end = crow[row], crow[row + 1]
            require(0 <= start <= end <= nnz,
                    f"Native token ids (declared layout {layout!r}): Row {row} has invalid CSR offset range [{start}, {end}) for nnz={nnz}")
            prev = -1
            for idx in range(start, end):
                column = col[idx]
                require(0 <= column < width,
                        f"Native token ids (declared layout {layout!r}): Row {row} has a CSR entry at ({row}, {column}) outside shape {shape}")
                require(column > prev,
                        f"Native token ids (declared layout {layout!r}): Row {row} has unsorted or duplicate CSR column index {column} after {prev}")
                prev = column
                rows[row][column] = vals[idx]
        require(crow[-1] == nnz,
                f"Native token ids (declared layout {layout!r}): Row {batch - 1} terminal CSR offset {crow[-1]} != nnz {nnz}")
        return rows
    if tensor.layout == torch.sparse_csc:
        ccol, row_idx = _require_compressed_index_buffers(tensor.ccol_indices(), tensor.row_indices(), "CSC")
        nnz = len(row_idx)
        vals_t = tensor.values()
        require(vals_t.ndim == 1 and vals_t.shape[0] == nnz,
                f"Native token ids (declared layout {layout!r}): CSC values must have shape ({nnz},), got {tuple(vals_t.shape)}")
        vals = vals_t.tolist()
        require(len(ccol) == width + 1,
                f"Native token ids (declared layout {layout!r}): malformed CSC offsets length {len(ccol)} for shape {shape}")
        require(ccol[0] == 0, f"Native token ids (declared layout {layout!r}): column 0 CSC start offset must be 0, got {ccol[0]}")
        for column in range(width):
            start, end = ccol[column], ccol[column + 1]
            require(0 <= start <= end <= nnz,
                    f"Native token ids (declared layout {layout!r}): column {column} has invalid CSC offset range [{start}, {end}) for nnz={nnz}")
            prev = -1
            for idx in range(start, end):
                row = row_idx[idx]
                require(0 <= row < batch,
                        f"Native token ids (declared layout {layout!r}): Row {row} has a CSC entry at ({row}, {column}) outside shape {shape}")
                require(row > prev,
                        f"Native token ids (declared layout {layout!r}): Row {row} has unsorted or duplicate CSC row index {row} after {prev} at column {column}")
                prev = row
                rows[row][column] = vals[idx]
        require(ccol[-1] == nnz,
                f"Native token ids (declared layout {layout!r}): column {width - 1} terminal CSC offset {ccol[-1]} != nnz {nnz}")
        return rows
    if tensor.layout == getattr(torch, "sparse_bsr", None):
        crow, col = _require_compressed_index_buffers(tensor.crow_indices(), tensor.col_indices(), "BSR")
        vals_t = tensor.values()
        require(vals_t.ndim == 3 and vals_t.shape[0] == len(col) and vals_t.shape[1] > 0 and vals_t.shape[2] > 0,
                f"Native token ids (declared layout {layout!r}): malformed BSR values shape {tuple(vals_t.shape)} for shape {shape}")
        br, bc = int(vals_t.shape[1]), int(vals_t.shape[2])
        require(batch % br == 0 and width % bc == 0,
                f"Native token ids (declared layout {layout!r}): BSR block ({br}, {bc}) does not divide shape {shape}")
        nb_rows, nb_cols, nnz = batch // br, width // bc, len(col)
        require(len(crow) == nb_rows + 1,
                f"Native token ids (declared layout {layout!r}): malformed BSR offsets length for shape {shape}")
        require(crow[0] == 0, f"Native token ids (declared layout {layout!r}): Row 0 BSR start offset must be 0, got {crow[0]}")
        vals = vals_t.tolist()
        for brow in range(nb_rows):
            start, end = crow[brow], crow[brow + 1]
            require(0 <= start <= end <= nnz,
                    f"Native token ids (declared layout {layout!r}): Row {brow * br} has invalid BSR offset range [{start}, {end})")
            prev = -1
            for idx in range(start, end):
                bcol = col[idx]
                require(0 <= bcol < nb_cols,
                        f"Native token ids (declared layout {layout!r}): Row {brow * br} has BSR block ({brow}, {bcol}) outside ({nb_rows}, {nb_cols})")
                require(bcol > prev,
                        f"Native token ids (declared layout {layout!r}): Row {brow * br} has unsorted or duplicate BSR block column {bcol} after {prev}")
                prev = bcol
                block = vals[idx]
                for dr in range(br):
                    for dc in range(bc):
                        rows[brow * br + dr][bcol * bc + dc] = block[dr][dc]
        require(crow[-1] == nnz,
                f"Native token ids (declared layout {layout!r}): Row {(nb_rows - 1) * br} terminal BSR offset {crow[-1]} != nnz {nnz}")
        return rows
    if tensor.layout == getattr(torch, "sparse_bsc", None):
        ccol, row_idx = _require_compressed_index_buffers(tensor.ccol_indices(), tensor.row_indices(), "BSC")
        vals_t = tensor.values()
        require(vals_t.ndim == 3 and vals_t.shape[0] == len(row_idx) and vals_t.shape[1] > 0 and vals_t.shape[2] > 0,
                f"Native token ids (declared layout {layout!r}): malformed BSC values shape {tuple(vals_t.shape)} for shape {shape}")
        br, bc = int(vals_t.shape[1]), int(vals_t.shape[2])
        require(batch % br == 0 and width % bc == 0,
                f"Native token ids (declared layout {layout!r}): BSC block ({br}, {bc}) does not divide shape {shape}")
        nb_rows, nb_cols, nnz = batch // br, width // bc, len(row_idx)
        require(len(ccol) == nb_cols + 1,
                f"Native token ids (declared layout {layout!r}): malformed BSC offsets length for shape {shape}")
        require(ccol[0] == 0, f"Native token ids (declared layout {layout!r}): block column 0 BSC start offset must be 0, got {ccol[0]}")
        vals = vals_t.tolist()
        for bcol in range(nb_cols):
            start, end = ccol[bcol], ccol[bcol + 1]
            require(0 <= start <= end <= nnz,
                    f"Native token ids (declared layout {layout!r}): block column {bcol} has invalid BSC offset range [{start}, {end})")
            prev = -1
            for idx in range(start, end):
                brow = row_idx[idx]
                require(0 <= brow < nb_rows,
                        f"Native token ids (declared layout {layout!r}): Row {brow * br} has BSC block ({brow}, {bcol}) outside ({nb_rows}, {nb_cols})")
                require(brow > prev,
                        f"Native token ids (declared layout {layout!r}): Row {brow * br} has unsorted or duplicate BSC block row {brow} after {prev} at block column {bcol}")
                prev = brow
                block = vals[idx]
                for dr in range(br):
                    for dc in range(bc):
                        rows[brow * br + dr][bcol * bc + dc] = block[dr][dc]
        require(ccol[-1] == nnz,
                f"Native token ids (declared layout {layout!r}): block column {nb_cols - 1} terminal BSC offset {ccol[-1]} != nnz {nnz}")
        return rows
    raise ValueError(
        f"Native token ids (declared layout {layout!r}): unsupported sparse layout {tensor.layout} of dtype {tensor.dtype}"
    )


def _require_width_within_limit(width, *, max_positions, layout):
    """Enforce ``width <= max_positions`` from metadata BEFORE expanding sparse tensors or decoding row buffers."""
    if max_positions is not None:
        limit = int(max_positions)
        require(width <= limit,
                f"A padded batch of {width} positions exceeds the model's {limit} positions (declared token_layout "
                f"{layout!r}). Nothing is truncated: a dropped light chain would leave the paired-context claim false, "
                "and nothing has been drawn from rng or run through the model.")


def _native_rows_as_int_lists(native_tokens, *, layout, max_positions=None):
    """``native_tokens`` as a rectangular ``list[list[int]]`` of Python ints, or a ``ValueError``.

    The input TYPE is established first and nothing is cast to ``torch.long`` until it is known to hold integers: ``torch.as_tensor``
    would turn ``True`` into ``1``, ``0.0`` into ``0`` and a time delta into a count, and each of those would then pass for a token id.
    ``layout`` is the model's declared token layout; it only names the batch in the row-specific errors (a ragged or non-integer row).
    When ``max_positions`` is supplied, the declared width is checked BEFORE expanding sparse tensors or decoding row buffers.

    Accepted: an integer ``torch.Tensor`` (strided, or sparse, which is read only after its shape is known to be a valid ``(B, L)``, in
    exact Python ints; never nested or meta), an integer numpy array, a 2-D ``memoryview`` of a single integer format (native, or with
    one byte-order prefix such as ``>i``), or a rectangular sequence of integer ids (including 1-D integer ``numpy.ndarray``,
    1-D integer ``memoryview``, ``bytes``, and ``bytearray`` rows)."""
    if type(native_tokens) in weakref.ProxyTypes:
        try:
            _ = native_tokens.__class__
        except ReferenceError as error:
            raise ValueError(
                f"Native token ids (declared layout {layout!r}) contain a dead weakref proxy: {error}"
            ) from error
    if isinstance(native_tokens, torch.Tensor):
        require(not native_tokens.is_nested and not native_tokens.is_meta,
                "Native token ids must be a materialized integer tensor: a nested or meta tensor holds no readable ids")
        require(native_tokens.dtype in _NATIVE_INTEGER_DTYPES,
                f"Native token ids must be an integer tensor, got dtype {native_tokens.dtype} (a bool or float tensor is refused, "
                "including integral-valued floats)")
        shape = tuple(native_tokens.shape)
    elif isinstance(native_tokens, np.ndarray):
        return _snapshot_numpy_array(
            native_tokens, expected_ndim=2, layout=layout, max_positions=max_positions
        )
    elif isinstance(native_tokens, memoryview):                  # BEFORE the Sequence branch: a memoryview is one, but ``list()`` of a 2-D one fails
        try:
            mv_format = native_tokens.format
            shape = tuple(native_tokens.shape)
        except ValueError as error:
            raise ValueError(
                f"Native token ids: memoryview (declared layout {layout!r}) is released or unreadable: {error}"
            ) from error
        require(_NATIVE_MEMORYVIEW_INTEGER_FORMAT.fullmatch(mv_format) is not None,
                f"Native token ids must be an integer memoryview, got format {mv_format!r} (a bool, float or character "
                "buffer is refused)")
    else:
        def _effective_class(obj, *, row_index=None):
            if type(obj) in weakref.ProxyTypes:
                try:
                    return obj.__class__
                except ReferenceError as error:
                    if row_index is not None:
                        raise ValueError(
                            f"Native token ids: Row {row_index} (declared layout {layout!r}) is a dead weakref proxy: {error}"
                        ) from error
                    raise ValueError(
                        f"Native token ids (declared layout {layout!r}) contain a dead weakref proxy: {error}"
                    ) from error
            return type(obj)

        def _is_labeled_table(obj, *, row_index=None):
            obj_type = _effective_class(obj, row_index=row_index)
            return hasattr(obj_type, "columns") and hasattr(obj_type, "iloc")

        def _is_iterator(obj, *, row_index=None):
            return issubclass(_effective_class(obj, row_index=row_index), Iterator)

        def _is_duck_sequence(obj, *, allow_bytes, row_index=None):
            if (
                isinstance(obj, (str, torch.Tensor, np.ndarray, np.generic, Mapping, Set, ctypes.Array))
                or _is_iterator(obj, row_index=row_index)
                or _is_labeled_table(obj, row_index=row_index)
            ):
                return False
            if not allow_bytes and isinstance(obj, (bytes, bytearray)):
                return False
            if isinstance(obj, Sequence):
                return True
            obj_type = _effective_class(obj, row_index=row_index)
            return callable(getattr(obj_type, "__len__", None)) and callable(getattr(obj_type, "__getitem__", None))

        def _synchronized_ctypes_array(obj):
            if isinstance(obj, (Sequence, torch.Tensor, np.ndarray, np.generic)):
                return None
            get_obj = getattr(obj, "get_obj", None)
            get_lock = getattr(obj, "get_lock", None)
            if callable(get_obj) and callable(get_lock):
                inner = get_obj()
                if isinstance(inner, ctypes.Array):
                    return inner
            return None

        # Top-level 2-D SynchronizedArray (e.g. multiprocessing.Array((c_int * L) * B)):
        # validate metadata BEFORE locking/allocating, then decode the whole 2-D array atomically under its lock.
        top_sync_arr = _synchronized_ctypes_array(native_tokens)
        if top_sync_arr is not None:
            top_meta = memoryview(top_sync_arr)
            try:
                mv_format = top_meta.format
                sync_shape = tuple(top_meta.shape)
            finally:
                top_meta.release()
            require(_NATIVE_MEMORYVIEW_INTEGER_FORMAT.fullmatch(mv_format) is not None,
                    f"Native token ids must be an integer memoryview, got format {mv_format!r} (a bool, float or character "
                    "buffer is refused)")
            require(len(sync_shape) == 2, f"Native token ids must be a 2-D (B, L) batch, got shape {sync_shape}")
            require(sync_shape[0] > 0 and sync_shape[1] > 0,
                    f"Native token ids must be a 2-D (B, L) batch with B > 0 and L > 0, got shape {sync_shape}")
            _require_width_within_limit(sync_shape[1], max_positions=max_positions, layout=layout)
            with native_tokens.get_lock():
                locked_view = memoryview(top_sync_arr)
                try:
                    return _memoryview_as_int_lists(locked_view, layout=layout)
                finally:
                    locked_view.release()

        if not isinstance(native_tokens, (Sequence, np.generic)):
            try:
                top_view = memoryview(native_tokens)
            except TypeError:
                top_view = None
            if top_view is not None:
                try:
                    return _native_rows_as_int_lists(top_view, layout=layout, max_positions=max_positions)
                finally:
                    top_view.release()
        require(_is_duck_sequence(native_tokens, allow_bytes=False),
                "Native token ids must be an integer torch.Tensor, an integer numpy array, a 2-D integer memoryview, or a rectangular "
                f"sequence of integer ids, got {type(native_tokens).__name__}")
        try:
            raw_rows = list(native_tokens)
        except (RuntimeError, ReferenceError) as error:
            raise ValueError(
                f"Native token batch mutated or became invalid while reading (declared layout {layout!r}): {error}"
            ) from error
        require(len(raw_rows) > 0, "Native token ids must be a 2-D (B, L) batch with B > 0, got no rows")
        rows = []
        owned_views = []
        sync_rows = {}
        try:
            for index, row in enumerate(raw_rows):
                try:
                    if type(row) in weakref.ProxyTypes:
                        _ = _effective_class(row, row_index=index)
                    if isinstance(row, np.ndarray):
                        if np.ma.isMaskedArray(row) and np.ma.is_masked(row):
                            raise ValueError(
                                f"Native token ids must be integers; Row {index} (declared layout {layout!r}) is a masked numpy array "
                                "with missing entries"
                            )
                        require(row.ndim == 1,
                                f"Native token ids must be a 2-D (B, L) batch: Row {index} of the {layout!r} batch is a "
                                f"{row.ndim}-D numpy array, expected 1-D")
                        require(row.dtype.kind in "iu",
                                f"Native token ids must be integers; Row {index} (declared layout {layout!r}) is a numpy array "
                                f"with non-integer dtype {row.dtype} (a bool, float, time-delta or object array is refused)")
                        rows.append(row)
                        continue
                    sync_arr = _synchronized_ctypes_array(row)
                    if sync_arr is not None:
                        meta_view = memoryview(sync_arr)
                        try:
                            row_ndim = meta_view.ndim
                            row_format = meta_view.format
                            row_shape = tuple(meta_view.shape)
                        finally:
                            meta_view.release()
                        require(row_ndim == 1,
                                f"Native token ids must be a 2-D (B, L) batch: Row {index} of the {layout!r} batch is a "
                                f"{row_ndim}-D memoryview, expected 1-D")
                        require(_NATIVE_MEMORYVIEW_INTEGER_FORMAT.fullmatch(row_format) is not None,
                                f"Native token ids must be integers; Row {index} (declared layout {layout!r}) is a memoryview "
                                f"with non-integer format {row_format!r} (a bool, float, character or pointer buffer is refused)")
                        sync_rows[index] = (row, sync_arr, row_shape[0])
                        rows.append(row)
                        continue
                    if not isinstance(row, (Sequence, torch.Tensor, np.generic)) and not _is_labeled_table(row, row_index=index):
                        try:
                            row_view = memoryview(row)
                        except TypeError:
                            row_view = None
                        if row_view is not None:
                            owned_views.append(row_view)
                            row = row_view
                    require(_is_duck_sequence(row, allow_bytes=True, row_index=index),
                            "Native token ids must be a 2-D (B, L) batch: every row must itself be a sequence of ids, "
                            f"but Row {index} of the {layout!r} batch is a {type(row).__name__}")
                    if isinstance(row, memoryview):
                        try:
                            row_ndim = row.ndim
                            row_format = row.format
                            _ = row.shape
                        except ValueError as error:
                            raise ValueError(
                                f"Native token ids: Row {index} (declared layout {layout!r}) is a released or unreadable memoryview: {error}"
                            ) from error
                        require(row_ndim == 1,
                                f"Native token ids must be a 2-D (B, L) batch: Row {index} of the {layout!r} batch is a "
                                f"{row_ndim}-D memoryview, expected 1-D")
                        require(_NATIVE_MEMORYVIEW_INTEGER_FORMAT.fullmatch(row_format) is not None,
                                f"Native token ids must be integers; Row {index} (declared layout {layout!r}) is a memoryview "
                                f"with non-integer format {row_format!r} (a bool, float, character or pointer buffer is refused)")
                    rows.append(row)
                except ReferenceError as error:
                    raise ValueError(
                        f"Native token ids: Row {index} (declared layout {layout!r}) is a dead weakref proxy: {error}"
                    ) from error

            def _row_length(row, index):
                if index in sync_rows:
                    return sync_rows[index][2]
                if isinstance(row, np.ndarray):
                    try:
                        r_ndim = row.ndim
                        r_dtype = row.dtype
                        r_shape = tuple(row.shape)
                    except ReferenceError as error:
                        raise ValueError(
                            f"Native token ids: Row {index} (declared layout {layout!r}) is a dead weakref proxy: {error}"
                        ) from error
                    require(r_ndim == 1,
                            f"Native token ids must be a 2-D (B, L) batch: Row {index} of the {layout!r} batch changed to a "
                            f"{r_ndim}-D numpy array while reading")
                    require(r_dtype.kind in "iu",
                            f"Native token ids must be integers; Row {index} (declared layout {layout!r}) changed to non-integer "
                            f"numpy dtype {r_dtype} while reading")
                    return r_shape[0]
                if isinstance(row, memoryview):
                    try:
                        return len(row)
                    except ValueError as error:
                        raise ValueError(
                            f"Native token ids: Row {index} (declared layout {layout!r}) is a released or unreadable memoryview: {error}"
                        ) from error
                try:
                    return len(row)
                except (RuntimeError, ReferenceError) as error:
                    raise ValueError(
                        f"Native token rows became invalid while reading (declared layout {layout!r}): Row {index}: {error}"
                    ) from error

            width = _row_length(rows[0], 0)
            require(width > 0, f"Native token ids must be a 2-D (B, L) batch with L > 0, got an empty Row 0 (declared layout {layout!r})")
            for index, row in enumerate(rows[1:], start=1):
                row_len = _row_length(row, index)
                require(row_len == width,
                        f"Native token rows are ragged for the declared layout {layout!r}: Row {index} has {row_len} ids but the first "
                        f"row has {width}; pad the batch explicitly")
            _require_width_within_limit(width, max_positions=max_positions, layout=layout)
            decoded = []
            for index, row in enumerate(rows):
                try:
                    if isinstance(row, np.ndarray):
                        decoded.append(_snapshot_numpy_array(
                            row, expected_ndim=1, layout=layout, row_index=index, expected_width=width
                        ))
                    elif index in sync_rows:
                        sync_owner, sync_arr, _ = sync_rows[index]
                        with sync_owner.get_lock():
                            locked_view = memoryview(sync_arr)
                            try:
                                decoded.append(_memoryview_as_int_lists(locked_view, row_index=index, layout=layout))
                            finally:
                                locked_view.release()
                    elif isinstance(row, memoryview):
                        decoded.append(_memoryview_as_int_lists(row, row_index=index, layout=layout))
                    else:
                        values = []
                        for position, value in enumerate(row):
                            if position >= width:
                                raise ValueError(
                                    f"Native token rows changed length while reading (declared layout {layout!r}): "
                                    f"Row {index} grew past width {width}"
                                )
                            if not _is_integer_id(value):
                                raise ValueError(
                                    f"Native token ids must be integers; Row {index} position {position} (declared layout {layout!r}) "
                                    f"has non-integer type {type(value).__name__}"
                                )
                            values.append(int(value))
                        require(len(values) == width,
                                f"Native token rows changed length while reading (declared layout {layout!r}): "
                                f"Row {index} yielded {len(values)} ids, expected {width}")
                        decoded.append(values)
                except (RuntimeError, ReferenceError) as error:
                    raise ValueError(
                        f"Native token rows mutated or became invalid while reading (declared layout {layout!r}): "
                        f"Row {index}: {error}"
                    ) from error
            return decoded
        finally:
            for view in owned_views:
                view.release()
    require(len(shape) == 2, f"Native token ids must be a 2-D (B, L) batch, got shape {shape}")
    require(shape[0] > 0 and shape[1] > 0, f"Native token ids must be a 2-D (B, L) batch with B > 0 and L > 0, got shape {shape}")
    _require_width_within_limit(shape[1], max_positions=max_positions, layout=layout)
    if isinstance(native_tokens, torch.Tensor) and native_tokens.layout == getattr(torch, "_mkldnn", None):
        return native_tokens.to_dense().tolist()
    if isinstance(native_tokens, torch.Tensor) and native_tokens.layout != torch.strided:
        return _sparse_as_int_lists(native_tokens, shape, layout=layout)  # a sparse integer tensor: its value is the dense (B, L) it stands for
    if isinstance(native_tokens, memoryview):
        return _memoryview_as_int_lists(native_tokens, layout=layout)
    return native_tokens.tolist()


def _require_native_layout_rows(native_tokens, *, token_layout, max_positions=None):
    """Validated CLEAN native rows as a ``torch.long`` ``(B, L)`` tensor (CPU: the caller moves it), or a ``ValueError``.

    The native training entry point's counterpart of :func:`_require_legacy_public_rows`. Here every row must fully match the declared
    layout's grammar (see ``_NATIVE_ROW_GRAMMARS``): the residues are exactly the twenty canonical ids, so ``<mask>`` (the corruption
    adds it; a clean row never holds it), ``<unk>``, ``X`` and the rest are refused, as are empty chains, a third chain, an all-pad row,
    an interior ``<pad>``, a missing or extra delimiter and the OTHER layout's row. Nothing is translated, so the check is on the very
    ids the loss will corrupt. Everything is validated before the caller draws from an RNG, indexes a lookup table or runs the trunk."""
    layout = require_token_layout(token_layout)
    rows = _native_rows_as_int_lists(native_tokens, layout=layout, max_positions=max_positions)
    require(len(rows) > 0 and len(rows[0]) > 0,
            f"Native token ids must be a 2-D (B, L) batch with B > 0 and L > 0 (declared layout {layout!r})")
    final_width = len(rows[0])
    for index, row in enumerate(rows[1:], start=1):
        require(len(row) == final_width,
                f"Native token rows are ragged for the declared layout {layout!r}: Row {index} has {len(row)} ids but the first "
                f"row has {final_width}; pad the batch explicitly")
    _require_width_within_limit(final_width, max_positions=max_positions, layout=layout)
    description, grammar = _NATIVE_ROW_GRAMMARS[layout]
    for index, row in enumerate(rows):
        for position, token in enumerate(row):
            if type(token) is not int:
                raise ValueError(
                    f"Native token ids must be integers; Row {index} position {position} (declared layout {layout!r}) "
                    f"decoded to non-integer type {type(token).__name__}"
                )
        shape = "".join(_NATIVE_ROW_SYMBOLS.get(token, "x") for token in row)
        require(grammar.fullmatch(shape) is not None,
                f"Row {index} is not a complete {layout!r} native row ({description}, where R is one of the twenty canonical residue ids), "
                "so training on it would corrupt a row that does not have the layout this model is declared to use")
    return torch.tensor(rows, dtype=torch.long, device="cpu")


class ConditionedDPLM(nn.Module):
    """The trunk plus zero-initialised condition tables, optionally with LoRA.

    Public methods take and return the **pipeline's** token ids (AbLang ids, pad 21, mask
    23) and translate once, at the boundary. The ``*_native_ids`` methods speak DPLM ids and
    are never called by the services.

    ``token_layout`` (required) is the layout of the native ids this model is trained and scored on. The public methods
    produce ``legacy_double_eos`` (``>`` and ``|`` both become ``<eos>``), so they REFUSE a model declared ``single_eos``:
    feeding them would silently run it off its layout. The layout is written into every checkpoint's metadata, and a
    checkpoint with no such key was written before it existed, which means ``legacy_double_eos``.
    """

    def __init__(self, native, condition_spec=None, *, token_layout, lora=None, activation_checkpointing=False,
                 diffusion=None):
        super().__init__()
        self._token_layout = require_token_layout(token_layout)
        self.native = native.model
        self.config = native.config
        self.base_identity = dict(native.identity)
        self.load_record = dict(native.load_record)
        self.condition_spec = condition_spec
        self.activation_checkpointing = bool(activation_checkpointing)
        self.diffusion = diffusion if isinstance(diffusion, DiffusionSettings) \
            else DiffusionSettings.from_block(diffusion)
        self._base_parameters = int(sum(p.numel() for p in self.native.parameters()))
        self.lora_settings = None
        if lora is not None:
            self.lora_settings = lora if isinstance(lora, LoraSettings) \
                else LoraSettings.from_block(lora)
            self.native.freeze_base()
            self.lora_names = self.native.attach_lora(
                rank=self.lora_settings.rank, alpha=self.lora_settings.alpha,
                dropout=self.lora_settings.dropout)
        else:
            self.lora_names = []
        hidden = int(self.config.hidden_size)
        sizes = (condition_spec.sizes if condition_spec is not None else
                 {"family": 0, "bin": 0, "assay": 0})
        device = self.native.esm.embeddings.word_embeddings.weight.device
        self.condition_family = nn.Embedding(sizes["family"], hidden, dtype=torch.float32,
                                             device=device)
        self.condition_bin = nn.Embedding(sizes["bin"], hidden, dtype=torch.float32,
                                          device=device)
        self.condition_assay = nn.Embedding(sizes["assay"], hidden, dtype=torch.float32,
                                            device=device)
        for table in self._tables():
            nn.init.zeros_(table.weight)
        self.use_conditions = condition_spec is not None
        #: Set by :meth:`merge_lora` / :meth:`export_adapters_dropped`: how THIS model's tensors came to
        #: be what they are. ``base_identity`` stays the identity of the pretrained weights; this is the
        #: separate description of the exported representation.
        self.export_record = None
        self.register_buffer("_translation", torch.tensor(PUBLIC_TO_NATIVE, device=device),
                             persistent=False)
        self.register_buffer("_canonical_native",
                             torch.tensor(DPLM_CANONICAL_IDS, dtype=torch.long, device=device),
                             persistent=False)
        self.register_buffer("_native_to_canonical",
                             torch.tensor(NATIVE_TO_CANONICAL, dtype=torch.long, device=device),
                             persistent=False)

    @property
    def token_layout(self):
        """The layout this model is trained and scored on. Read-only: it is set once, at construction, or by loading a checkpoint that
        says the same; reassigning it would change every score, the policy identity and the next checkpoint with no weights moved."""
        return self._token_layout

    # -- small helpers -----------------------------------------------------
    def _tables(self):
        return (self.condition_family, self.condition_bin, self.condition_assay)

    @property
    def hidden_size(self):
        return int(self.config.hidden_size)

    @property
    def is_lora(self):
        return self.lora_settings is not None

    def _device(self):
        return self.condition_family.weight.device

    def condition_vocabulary(self):
        """The ordered meaning of every condition-table row, or ``conditioned: False``.

        An unconditioned model is a distinct case, not an empty vocabulary that happens to match
        another empty one: it carries no tables, so it can never answer a named request.
        """
        if self.condition_spec is None:
            return unconditioned_vocabulary()
        return self.condition_spec.checkpoint_vocabulary()

    def condition_dropout(self):
        """Training-time dropout rates (``None`` when unconditioned). Not part of any row's meaning."""
        return None if self.condition_spec is None else self.condition_spec.dropout()

    def condition_vector(self, condition_indices):
        """``(B, 1, H)`` fp32 additive conditioning, or ``None`` when none is requested."""
        if condition_indices is None:
            return None
        require(self.use_conditions,
                "Conditions were requested but conditioning is disabled on this model; silently "
                "ignoring them would report an unconditioned model as a conditioned one.")
        indices = torch.as_tensor(condition_indices, dtype=torch.long, device=self._device())
        require(indices.dim() == 2 and indices.shape[1] == 3,
                f"Condition indices must be (B, 3), got {tuple(indices.shape)}")
        total = (self.condition_family(indices[:, 0]) + self.condition_bin(indices[:, 1])
                 + self.condition_assay(indices[:, 2]))
        return total.unsqueeze(1)

    # -- native-id methods (never called by the services) -----------------
    def forward_native_ids(self, native_tokens, *, condition_indices=None):
        tokens = torch.as_tensor(native_tokens, dtype=torch.long, device=self._device())
        return self.native(tokens, condition=self.condition_vector(condition_indices),
                           activation_checkpointing=self.activation_checkpointing)

    def logits_native_ids(self, native_tokens, *, condition_indices=None):
        return self.forward_native_ids(native_tokens,
                                       condition_indices=condition_indices)["logits"]

    # -- public methods: the ONE boundary translation ----------------------
    def _public(self, tokens):
        require(self.token_layout == LEGACY_TOKEN_LAYOUT,
                f"The public AbLang-id methods speak the {LEGACY_TOKEN_LAYOUT!r} layout, and this model is declared "
                f"{self.token_layout!r}: feeding it public ids would silently run it off its own layout. Use the native-id "
                "methods (for training, use diffusion_loss_native_ids).")
        tokens = torch.as_tensor(tokens, dtype=torch.long, device=self._device())
        require(tokens.dim() == 2, f"Tokens must be (B, T), got {tuple(tokens.shape)}")
        return ablang_to_dplm(tokens, table=self._translation)

    def canonical_log_probs(self, tokens, query_slots, *, condition_indices=None):
        """``(B, k, 20)`` log probabilities over the canonical residues at the queries."""
        native = self._public(tokens)   # a fresh tensor: table[tokens] never aliases the caller
        slots = torch.as_tensor(query_slots, dtype=torch.long, device=native.device)
        require(slots.dim() == 2 and slots.shape[0] == native.shape[0],
                f"Query slots {tuple(slots.shape)} do not correspond to a batch of "
                f"{native.shape[0]}")
        require(int(slots.min()) >= 0 and int(slots.max()) < native.shape[1],
                "A query slot lies outside the sequence")
        if not (self.activation_checkpointing and self.training and torch.is_grad_enabled()):
            return self._score_native(native, slots, condition_indices)
        # Recompute the WHOLE scoring call (condition lookup + trunk + head) in backward instead
        # of retaining its graph: a caller that scores several times before one backward
        # otherwise holds every call's non-layer activations. The per-layer checkpoints stay, so
        # the single recomputed forward is still bounded. Non-reentrant, so parameters reach the
        # graph through the closure and the RNG state (dropout) is replayed. The checkpoint holds
        # its inputs by reference, and as_tensor aliases numpy/same-device tensors, so the slots
        # and condition indices are copied here; the autoregressive/reveal code reuses buffers.
        slots = slots.clone()
        indices = None if condition_indices is None else torch.as_tensor(
            condition_indices, dtype=torch.long, device=self._device()).clone()
        if indices is None:
            return torch.utils.checkpoint.checkpoint(
                lambda ids, query: self._score_native(ids, query, None), native, slots,
                use_reentrant=False, preserve_rng_state=True)
        return torch.utils.checkpoint.checkpoint(
            self._score_native, native, slots, indices,
            use_reentrant=False, preserve_rng_state=True)

    def _score_native(self, native, slots, condition_indices):
        """The uncheckpointed-at-this-level scoring reference (layer checkpoints still apply)."""
        logits = self.logits_native_ids(native, condition_indices=condition_indices)
        gathered = logits.gather(1, slots.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))
        canonical = gathered[..., self._canonical_native]
        return torch.log_softmax(canonical.float(), dim=-1)

    def representation(self, tokens, *, attention_mask=None, condition_indices=None):
        """``(B, hidden)`` masked mean of the final hidden state. The heads' input."""
        native = self._public(tokens)
        state = self.forward_native_ids(native, condition_indices=condition_indices)[
            "last_hidden_state"]
        real = native.ne(DPLM_PAD_ID)
        if attention_mask is not None:
            supplied = torch.as_tensor(attention_mask, device=state.device).bool()
            require(bool(torch.equal(supplied, real)),
                    "The supplied attention mask disagrees with the padding in the tokens. DPLM "
                    "derives its mask from the ids, and a caller's different mask would be ignored.")
        weights = real.to(state.dtype).unsqueeze(-1)
        return (state * weights).sum(dim=1) / torch.clamp(weights.sum(dim=1), min=1.0)

    def diffusion_loss(self, tokens, *, rng, condition_indices=None):
        """Timestep-sampled corruption + weighted canonical NLL. ``(loss, diagnostics)``.

        ``tokens`` are UNMASKED public rows. The timesteps and the uniform draws come from
        ``rng`` (a numpy ``Generator``), which is the checkpointed mask generator, so a
        resumed run corrupts identically.
        """
        native = self._public(tokens)
        _require_legacy_public_rows(tokens)                  # on the ORIGINAL ids: ``>`` and ``|`` both translate to <eos>
        require(not bool(native.eq(DPLM_MASK_ID).any()),
                "The diffusion loss corrupts an unmasked row; the input already holds <mask>")
        return self._diffusion_loss_from_native(native, rng=rng, condition_indices=condition_indices)

    def diffusion_loss_native_ids(self, native_tokens, *, rng, condition_indices=None):
        """The same objective as :meth:`diffusion_loss`, on CLEAN NATIVE ids in this model's own ``token_layout``. ``(loss, diagnostics)``.

        ``native_tokens`` is a rectangular integer ``torch.Tensor`` (dense or sparse) / numpy array / 2-D ``memoryview`` / list of integer ids,
        ``(B, L)``, padded with ``<pad>``. Every row must fully match the declared layout (:func:`_require_native_layout_rows`):
        ``single_eos`` is ``<cls> R+ <eos> (<cls> R+ <eos>)? <pad>*`` and ``legacy_double_eos`` has a second ``<eos>`` after the heavy block,
        with ``R`` one of the twenty canonical residues. A row that is anything else (another layout, a ``<mask>``, an ``X``, a third chain)
        is refused with a ``ValueError`` naming the row and the layout, before ``rng`` is drawn from and before any forward. So is a padded
        width beyond the encoder's ``max_position_embeddings`` (nothing is truncated): that is checked here too, because the encoder would
        otherwise only raise AFTER the timesteps and uniforms were drawn, and a retry would then corrupt differently.
        The public method keeps its own, earlier guard on the original AbLang ids; both then run one shared implementation, so the two
        objectives cannot drift apart. Corrupted rows are still accepted by :meth:`forward_native_ids` / :meth:`logits_native_ids`: only
        this training entry point is strict.
        """
        native = _require_native_layout_rows(
            native_tokens,
            token_layout=self.token_layout,
            max_positions=int(self.config.max_position_embeddings),
        )
        return self._diffusion_loss_from_native(native.to(self._device()), rng=rng, condition_indices=condition_indices)

    def _diffusion_loss_from_native(self, native, *, rng, condition_indices=None):
        """The ONE implementation of the objective. ``native`` is a validated clean ``(B, L)`` ``torch.long`` tensor on the model device.

        Operation order is part of the contract (a resumed run must corrupt identically): ``rng.integers`` once, then ``rng.random`` once
        for the whole ``(B, L)`` grid (specials and padding included), then corruption, then ONE forward."""
        with torch.device(native.device):
            batch, length = native.shape
            settings = self.diffusion
            t = torch.as_tensor(rng.integers(1, int(settings.num_timesteps) + 1, size=batch),
                                dtype=torch.long, device=native.device)
            uniform = torch.as_tensor(rng.random((batch, length)), dtype=torch.float32,
                                      device=native.device)
            eligible = non_special_mask(native)
            corrupted = q_sample(native, t, eligible, uniform,
                                 num_timesteps=settings.num_timesteps)
            logits = self.logits_native_ids(corrupted["x_t"], condition_indices=condition_indices)
            mask = corrupted["mask_mask"]
            log_probs = torch.log_softmax(logits[..., self._canonical_native].float(), dim=-1)
            targets = self._native_to_canonical[native]
            require(bool((targets[mask] >= 0).all()), "A corrupted position holds a non-residue")
            picked = log_probs.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            weight = diffusion_weights(t, num_timesteps=settings.num_timesteps,
                                       weighting=settings.weighting)[:, None]
            active = int(mask.sum())
            if active == 0:
                loss = logits.sum() * 0.0
            else:
                loss = -(picked * weight * mask.to(picked.dtype)).sum() / float(active)
            return loss, {"active_targets": active, "corrupted_fraction": (
                active / max(1, int(eligible.sum()))),
                "mean_timestep": float(t.float().mean()), "num_timesteps": int(settings.num_timesteps),
                "weighting": settings.weighting,
                "objective": ("sum over corrupted positions of weight(t) x the negative log "
                              "probability of the true residue (renormalised over the twenty "
                              "canonical residues), divided by the corrupted-position count")}

    @torch.no_grad()
    def iterative_decode(self, tokens, query_slots, *, condition_indices=None, generator=None,
                         steps=None, strategy=None, keep_history=False, temperature=1.0,
                         confidence="upstream"):
        """Reparameterized iterative decoding of the query slots; every other position fixed.

        ``tokens`` are public ids with ``<mask>`` (23) at the design slots. Returns a
        :class:`DecodeResult` whose ``canonical`` holds the canonical residue index at each
        slot, in slot order.
        """
        native = self._public(tokens)
        slots = torch.as_tensor(query_slots, dtype=torch.long, device=native.device)
        batch, length = native.shape
        require(slots.dim() == 2 and slots.shape[0] == batch, "Query slots do not match the batch")
        require(int(slots.min()) >= 0 and int(slots.max()) < length,
                "A query slot lies outside the sequence")
        rows = torch.arange(batch, device=native.device)[:, None].expand_as(slots)
        require(bool((native[rows, slots] == DPLM_MASK_ID).all()),
                "Every design slot must hold <mask> in the input; a slot holding a residue would "
                "let the decoder read the answer it is generating")
        immutable = torch.ones_like(native, dtype=torch.bool)
        immutable[rows, slots] = False
        condition = self.condition_vector(condition_indices)

        def logits_fn(current):
            return self.native(current, condition=condition, activation_checkpointing=False)[
                "logits"]
        # Decoding is a sampling procedure, not a training step: dropout is off for its whole
        # duration and EVERY module's own train/eval flag is restored afterwards. ``self.train(flag)``
        # would write the root's flag into all descendants and homogenise a deliberately mixed
        # model (a frozen child held in eval inside a training root, or the inverse).
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            result = iterative_reparam_decode(
                logits_fn, native, immutable, steps=self.diffusion.decode_steps if steps is None else steps,
                strategy=strategy or self.diffusion.decoding_strategy, generator=generator,
                canonical_ids=self._canonical_native, keep_history=keep_history,
                temperature=temperature, confidence=confidence)
        finally:
            for module, flag in modes:
                module.training = flag
        canonical = self._native_to_canonical[result.native_tokens[rows, slots]]
        require(bool((canonical >= 0).all()), "A decoded slot is not a canonical residue")
        result.canonical = canonical
        return result

    # -- evidence ----------------------------------------------------------
    @torch.no_grad()
    def native_parity(self, tokens, *, condition_indices=None):
        """The conditioned forward against the same trunk with no condition at all."""
        native = self._public(tokens)
        if condition_indices is None:
            condition_indices = torch.zeros(native.shape[0], 3, dtype=torch.long)
        conditioned = self.logits_native_ids(native, condition_indices=condition_indices)
        plain = self.native(native, condition=None,
                            activation_checkpointing=False)["logits"]
        difference = (conditioned.double() - plain.double()).abs()
        tables_zero = all(bool(torch.all(table.weight == 0)) for table in self._tables())
        return {"max_abs_difference": float(difference.max()),
                "bit_identical": bool(float(difference.max()) == 0.0),
                "tables_zero_initialised": bool(tables_zero),
                "claim": ("with zero tables the added vector is exactly 0.0 and the fp32 sum is "
                          "exact, so bit identity is asserted, not approximated")}

    @contextmanager
    def lora_disabled(self):
        """Run with every adapter off, then put back each module's OWN prior flag.

        The flag is restored per module rather than set to ``True``: an inner exit inside an
        outer ``lora_disabled`` must leave the outer context disabled, and a module that was
        deliberately switched off before entry stays off after it.
        """
        previous = [(module, module.lora_enabled)
                    for module in self.native.lora_modules().values()]
        for module, _flag in previous:
            module.lora_enabled = False
        try:
            yield
        finally:
            for module, flag in previous:
                module.lora_enabled = flag

    @torch.no_grad()
    def lora_noop_parity(self, tokens, *, condition_indices=None):
        """A freshly attached adapter (B = 0) must not move the logits at all."""
        require(self.is_lora, "This model carries no LoRA adapter")
        native = self._public(tokens)
        with_adapter = self.logits_native_ids(native, condition_indices=condition_indices)
        with self.lora_disabled():
            without = self.logits_native_ids(native, condition_indices=condition_indices)
        difference = float((with_adapter.double() - without.double()).abs().max())
        b_all_zero = all(bool(torch.all(m.lora_B == 0)) for m in self.native.lora_modules().values())
        return {"max_abs_difference": difference, "lora_B_all_zero": bool(b_all_zero),
                "meaningful": bool(b_all_zero)}

    def frozen_reference(self):
        """An eval-mode, non-trainable copy that cannot move with the original.

        A full-tune model is deep-copied outright: its weights train, so the reference needs
        its own. A LoRA model's frozen base never changes, so the reference shares that
        storage (saving a second copy of the base) through its **own** ``Parameter`` wrappers
        over the detached tensors; moving or casting the reference re-points only its
        wrappers. Adapters, condition tables and buffers are always cloned.
        """
        memo = {}
        if self.is_lora:
            for name, parameter in self.native.named_parameters():
                if not parameter.requires_grad and "lora_" not in name \
                        and id(parameter) not in memo:
                    memo[id(parameter)] = nn.Parameter(parameter.detach(), requires_grad=False)
        reference = copy.deepcopy(self, memo)
        reference.eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        return reference

    def _source_adapter_record(self):
        """What a merged or adapter-free export must say about the adapter it came from."""
        adapter_state, _ = self.checkpoint_state()
        return {"lora": self.lora_settings.document(), "adapter_keys": len(adapter_state),
                "adapter_state_sha256": state_tensors_digest(adapter_state),
                "source_storage_dtype": self.base_identity.get("storage_dtype")}

    @torch.no_grad()
    def merge_lora(self):
        """Return an independent fp32 inference model with the adapters folded into the base weights.

        Refused unless EVERY adapter is enabled: a merge asked for while adapters are off would fold
        in nothing and hand back the un-adapted base under the name of the adapted model. That is a
        different operation, :meth:`export_adapters_dropped`, and it is spelled differently on purpose.
        The source model is untouched, and tied input/output weights stay tied in the result.
        The result carries an ``export_record`` (merge status, source-adapter identity and settings,
        export dtype) that :meth:`checkpoint_state` writes beside the pretrained ``base_identity``.
        """
        require(self.is_lora, "Only a LoRA model has adapters to merge")
        flags = [layer.lora_enabled for layer in self.native.lora_modules().values()]
        require(all(flags),
                f"{sum(1 for flag in flags if not flag)} of {len(flags)} adapters are disabled; merging would "
                "silently drop them and return the un-adapted base. Enable them, or call "
                "export_adapters_dropped() to export the model without its adapters on purpose")
        record = {"merge_status": "merged", "source_adapter": self._source_adapter_record(),
                  "export_dtype": str(torch.float32)}
        merged = copy.deepcopy(self).float().eval()
        for layer in merged.native.lora_modules().values():
            layer.weight.addmm_(layer.lora_B, layer.lora_A, alpha=layer.lora_scaling)
            layer.lora_A = layer.lora_B = None
            layer.lora_dropout = None
        merged.lora_settings = None
        merged.lora_names = []
        merged.export_record = record
        return merged.requires_grad_(False)

    @torch.no_grad()
    def export_adapters_dropped(self):
        """An fp32 model with the adapters REMOVED, not applied: the un-adapted base plus the condition tables.

        The explicit counterpart of :meth:`merge_lora` for a model whose adapters are off or unwanted.
        It records ``merge_status: "adapters_dropped"``, so no artifact can pass for a merge it is not.
        """
        require(self.is_lora, "Only a LoRA model has adapters to drop")
        record = {"merge_status": "adapters_dropped", "source_adapter": self._source_adapter_record(),
                  "export_dtype": str(torch.float32)}
        dropped = copy.deepcopy(self).float().eval()
        for layer in dropped.native.lora_modules().values():
            layer.lora_A = layer.lora_B = None
            layer.lora_dropout = None
        dropped.lora_settings = None
        dropped.lora_names = []
        dropped.export_record = record
        return dropped.requires_grad_(False)

    def adopt_export_dtype(self, meta):
        """Allocate this (fresh) receiver at the dtype a checkpoint declares, so its tensors fit without loss.

        A receiver built from the pretrained weights rests at the pretrained storage dtype (fp16 here),
        while a merged export is fp32. Loading one into the other would round every merged tensor, so
        the loader refuses; this is the step that makes the receiver the right shape for the export,
        driven by the metadata the export wrote rather than by the caller editing it.

        The target must be a supported floating dtype, and EVERY floating parameter and buffer is
        checked for a lossless move before any is moved: a receiver is never left half-converted by a
        refusal. Integral buffers keep their dtype (``Module.to`` leaves them alone), the native
        ``storage_dtype`` follows the resting tensors, and ``base_identity`` -- which names the
        pretrained weights, not this artifact -- is not rewritten.
        """
        export = meta.get("export") if isinstance(meta, dict) else None
        require(isinstance(export, dict) and export.get("tensor_dtypes"),
                "The checkpoint declares no export dtype to allocate")
        dtypes = export["tensor_dtypes"]
        require(isinstance(dtypes, (list, tuple)) and len(dtypes) == 1,
                f"Cannot allocate a single dtype for an export holding {dtypes}")
        name = str(dtypes[0])
        target = getattr(torch, name[6:], None) if name.startswith("torch.") else None
        require(target in _EXPORT_DTYPES,
                f"{name!r} is not a supported export dtype {[str(d) for d in _EXPORT_DTYPES]}")
        for label, tensor in [*self.named_parameters(), *self.named_buffers()]:
            if tensor.is_floating_point():
                require(_is_lossless_cast(tensor.dtype, target),
                        f"Allocating the receiver at {name} would silently round {label} "
                        f"({tensor.dtype}); nothing was moved")
        self.to(dtype=target)
        self.native.storage_dtype = target
        return self

    @torch.no_grad()
    def reference_parity(self, other, tokens, *, condition_indices=None, tolerance=0.0):
        mine = self.logits_native_ids(self._public(tokens), condition_indices=condition_indices)
        theirs = other.logits_native_ids(other._public(tokens),
                                         condition_indices=condition_indices)
        difference = float((mine.double() - theirs.double()).abs().max())
        require(difference <= float(tolerance),
                f"A reference built from this model disagrees by {difference} logits")
        tables_zero = all(bool(torch.all(table.weight == 0)) for table in self._tables())
        return {"max_abs_difference": difference, "tolerance": float(tolerance),
                "condition_tables_all_zero": bool(tables_zero), "meaningful": not tables_zero}

    def assert_device_consistency(self, *, label="ConditionedDPLM"):
        devices = sorted({str(p.device) for p in self.parameters()}
                         | {str(b.device) for b in self.buffers()})
        require(len(devices) == 1, f"{label}: parameters and buffers span {devices}")
        return {"device": devices[0], "parameters": int(sum(1 for _ in self.parameters()))}

    def dtype_policy(self):
        """Resting dtypes by role. Compared before and after every restore."""
        base, trainable = set(), set()
        for name, parameter in self.named_parameters():
            (trainable if parameter.requires_grad else base).add(str(parameter.dtype))
        return {"frozen_or_base_storage": sorted(base), "trainable": sorted(trainable),
                "compute": "torch.float32",
                "note": ("frozen base tensors may rest in fp16 and are up-cast per operation; "
                         "LoRA factors, conditions and heads are fp32")}

    def parameter_report(self):
        added = sum(int(table.weight.numel()) for table in self._tables())
        lora = int(sum(m.lora_A.numel() + m.lora_B.numel()
                       for m in self.native.lora_modules().values()))
        total = int(sum(p.numel() for p in self.parameters()))
        trainable = int(sum(p.numel() for p in self.parameters() if p.requires_grad))
        require(total == self._base_parameters + added + lora,
                f"The model holds {total} parameters; base {self._base_parameters} + tables "
                f"{added} + LoRA {lora} does not match")
        return {"base": self._base_parameters, "condition_tables": added, "lora": lora,
                "total": total, "trainable": trainable,
                "frozen": total - trainable, "lora_rank": (None if not self.is_lora
                                                          else int(self.lora_settings.rank))}

    # -- checkpoint protocol (explicit; state_dict itself is untouched) ----
    def base_state_keys(self):
        return sorted(f"native.{key}" for key in self.native.state_dict()
                      if "lora_" not in key.rsplit(".", 1)[-1])

    def adapter_state_keys(self):
        """Exactly the keys an adapter-only checkpoint holds: LoRA factors + condition tables."""
        base = set(self.base_state_keys())
        return sorted(key for key in self.state_dict() if key not in base)

    def checkpoint_state(self):
        """``(state, meta)``. Full for a full-tune route, adapter-only for a LoRA route.

        ``meta`` owns its data: every nested value is a copy, so editing the returned metadata (or the file it is
        saved to) can never reach this model's own identity, export record or settings.

        ``meta`` records the ordered condition vocabulary, so a receiver can tell whether row
        ``i`` of each table means the same request it means here before any tensor is copied,
        and the dropout rates, which an exact training resume needs and an inference load does not.
        """
        state = self.state_dict()
        record = {"condition_vocabulary": self.condition_vocabulary(),
                  "condition_dropout": self.condition_dropout(), "token_layout": self.token_layout}
        if not self.is_lora:
            return state, {"format": FORMAT_FULL, "base_identity": copy.deepcopy(self.base_identity),
                           "lora": None, "diffusion": self.diffusion.document(),
                           "export": self._export_block(state), **record}
        keys = self.adapter_state_keys()
        adapter_state = {key: state[key] for key in keys}
        return (adapter_state,
                {"format": FORMAT_ADAPTER, "base_identity": copy.deepcopy(self.base_identity),
                 "lora": self.lora_settings.document(), "diffusion": self.diffusion.document(),
                 "expected_keys": len(keys), "export": self._export_block(adapter_state), **record})

    def _export_block(self, state):
        """The representation of the saved tensors, separate from the identity of the pretrained weights.

        ``base_identity`` says which pretrained weights this descends from and never changes. This says
        what is actually in the file: its tensor dtypes, whether adapters were merged, dropped or are
        still separate, the identity of the adapter it came from, and the digest of these exact tensors.

        For a merged or adapter-dropped export the declared ``export_dtype`` is DERIVED from the state
        being serialised, never copied from the record a previous load restored: a receiver widened
        from fp32 to fp64 writes fp64 tensors and must say so. Such an artifact needs one dtype, so a
        model that was made mixed afterwards refuses to write metadata no loader would accept.
        """
        record = self.export_record or {}
        status = record.get("merge_status", "not_merged")
        dtypes = sorted({str(tensor.dtype) for tensor in state.values()})
        export_dtype = record.get("export_dtype")
        if status != "not_merged":
            require(len(dtypes) == 1,
                    f"A {status} export needs one uniform dtype but this model holds {dtypes}; "
                    "making a merged model mixed afterwards would write a checkpoint that no loader accepts")
            export_dtype = dtypes[0]
        return {"merge_status": status,
                "source_adapter": copy.deepcopy(record.get("source_adapter")),
                "export_dtype": export_dtype,
                "tensor_dtypes": dtypes,
                "state_sha256": state_tensors_digest(state)}

    def load_checkpoint_state(self, state, meta, *, strict=True, for_inference=False,
                              expected_source_sha256=None, expected_state_sha256=None,
                              migration_record=None):
        require(strict, "DPLM checkpoints are loaded strictly; a partial restore is refused")
        require(isinstance(meta, dict) and "format" in meta,
                "The checkpoint carries no model_format block, so its base identity cannot be "
                "checked against this model")
        require(isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()),
                "The checkpoint state is not a flat mapping of tensors")
        # Judged before ANYTHING else reads or copies a tensor. A sparse, quantized, nested or meta tensor can carry the
        # right key, shape and dtype and still fail at ``copy_``; ``load_state_dict`` copies module by module and raises at
        # the end, so on a route with no export digest (the legacy /1 files) every tensor in front of the bad one is
        # already overwritten when it does. Refusing here keeps a failed load from leaving the receiver half-loaded.
        not_dense = sorted(key for key, tensor in state.items()
                           if tensor.layout != torch.strided or tensor.is_quantized or tensor.is_nested or tensor.is_meta)
        require(not not_dense,
                f"The checkpoint holds tensors that are not dense strided tensors ({not_dense[:4]}): a sparse, "
                "quantized, nested or meta tensor cannot be copied into the model, and loading would otherwise fail "
                "after earlier tensors had already been overwritten")
        wanted = FORMAT_ADAPTER if self.is_lora else FORMAT_FULL
        legacy = {value: key for key, value in LEGACY_FORMATS.items()}.get(wanted)
        require(meta["format"] in (wanted, legacy),
                f"The checkpoint is {meta['format']!r} and this model is {wanted!r}")
        # Every field a later check reads is named here, so a file that lacks one is refused with
        # that fact rather than with a KeyError, and before anything is read from its tensors.
        required = ["base_identity", "diffusion"] + (["lora"] if self.is_lora else [])
        if meta["format"] == wanted:
            required += ["condition_vocabulary", "export"] + ([] if for_inference else ["condition_dropout"])
        missing = [name for name in required if name not in meta]
        require(not missing,
                f"The checkpoint's metadata is missing required field(s) {missing}; a file that "
                "does not say what it was built from cannot be matched to this model")
        # A checkpoint written before the layout was recorded was trained through the public boundary: legacy. An ABSENT key
        # means that; a key that is present must be a real layout (None is malformed, never coalesced to legacy).
        saved_layout = meta["token_layout"] if "token_layout" in meta else LEGACY_TOKEN_LAYOUT
        require(isinstance(saved_layout, str) and saved_layout in TOKEN_LAYOUTS,
                f"The checkpoint records token_layout {saved_layout!r}, which is not one of {TOKEN_LAYOUTS}")
        require(meta["format"] != legacy or saved_layout == LEGACY_TOKEN_LAYOUT,
                f"The checkpoint is {meta['format']!r}, a format that predates the token_layout field, yet claims {saved_layout!r}: "
                "such a file was trained through the public boundary, which is the legacy layout")
        require(saved_layout == self.token_layout,
                f"The checkpoint was written for the {saved_layout!r} token layout and this model is {self.token_layout!r}: "
                "weights trained on one layout are off-distribution on the other, and nothing would crash")
        if meta.get("migrated_from") is not None:
            self._require_bound_migration(state, meta, migration_record)
        require(meta["base_identity"] == self.base_identity,
                "The checkpoint was produced over a different base "
                f"({meta['base_identity']}) than this model's ({self.base_identity}). Resuming "
                "would attach adapters to weights they were not trained against.")
        if self.is_lora:
            require(meta.get("lora") == self.lora_settings.document(),
                    f"LoRA settings differ: checkpoint {meta.get('lora')}, model "
                    f"{self.lora_settings.document()}")
        # The condition rows are checked before anything else is read from the state, and long
        # before any tensor is copied: a refused load must leave the receiver untouched.
        legacy_note = None
        if meta["format"] == legacy:
            verdict = qualify_legacy_checkpoint(state, meta)
            if verdict["status"] != "unconditioned_empty_tables":
                raise LegacyConditionMappingUnsupported(
                    f"{meta['format']!r} predates recorded condition vocabularies, so the rows of its "
                    "condition tables have no established meaning: this checkpoint is UNSUPPORTED for "
                    "named-request use. Migrate it with migrate_legacy_checkpoint() from independently "
                    "frozen mapping evidence bound to its tensors, or retrain under "
                    f"{wanted!r}.")
            require(not self.use_conditions,
                    f"{meta['format']!r} is an unconditioned file (empty condition tables) and this "
                    "model is conditioned; it has no rows to answer a named request")
            legacy_note = verdict["status"]
        else:
            difference = _vocabulary_difference(meta.get("condition_vocabulary"),
                                                self.condition_vocabulary())
            require(difference is None, f"Condition vocabulary mismatch: {difference}")
            if not for_inference:
                require(meta.get("condition_dropout") == self.condition_dropout(),
                        f"Condition-dropout settings differ: checkpoint {meta.get('condition_dropout')}, "
                        f"model {self.condition_dropout()}; an exact resume must keep them (an "
                        "inference load may disable dropout)")
        saved_diffusion = meta.get("diffusion")
        expected_diffusion = self.diffusion.document()
        if for_inference and isinstance(saved_diffusion, dict):
            DiffusionSettings.from_block({k: v for k, v in saved_diffusion.items() if k != "sampling"})
            for key in ("decode_steps", "decoding_strategy"):
                if key in saved_diffusion:
                    expected_diffusion[key] = saved_diffusion[key]
        require(saved_diffusion == expected_diffusion,
                f"Diffusion settings differ: checkpoint {meta.get('diffusion')}, model "
                f"{self.diffusion.document()}")
        before = self.dtype_policy()
        current = self.state_dict()
        expected = set(self.adapter_state_keys()) if self.is_lora else set(current)
        supplied = set(state)
        require(supplied == expected,
                f"The checkpoint's keys differ from the model's: missing "
                f"{sorted(expected - supplied)[:6]}, unexpected {sorted(supplied - expected)[:6]}")
        for key in sorted(expected):
            require(tuple(state[key].shape) == tuple(current[key].shape),
                    f"{key} has shape {tuple(state[key].shape)}, the model holds "
                    f"{tuple(current[key].shape)}")
        # The representation is checked against the receiver BEFORE anything is copied. ``copy_`` would
        # cast an fp32 merged tensor into an fp16 parameter without a word, and the dtype-policy check
        # below only compares the receiver with itself.
        for key in sorted(expected):
            require(_is_lossless_cast(state[key].dtype, current[key].dtype),
                    f"Loading {key} would silently downcast it from {state[key].dtype} to "
                    f"{current[key].dtype}. Allocate the receiver at the export's dtype first "
                    "(adopt_export_dtype), or refuse the export")
        def verify_export():
            """Judge the export block and return the ONE dtype a merged or dropped export rests in (else ``None``)."""
            uniform = None
            if meta["format"] == wanted:
                # A native /2 file always carries its export block: its absence is missing metadata,
                # not an unmerged model, and it is judged before any tensor is copied.
                self._validate_export_block(meta["export"], state)
                uniform = self._require_uniform_receiver(meta["export"], current, expected)
            for name, expected_digest, claimed in (
                    ("source adapter", expected_source_sha256,
                     ((meta.get("export") or {}).get("source_adapter") or {}).get("adapter_state_sha256")),
                    ("exported state", expected_state_sha256, (meta.get("export") or {}).get("state_sha256"))):
                if expected_digest is not None:
                    # A digest recorded INDEPENDENTLY of the checkpoint; the checkpoint's own claim is only
                    # evidence of what it says, not of what it is.
                    require(claimed == expected_digest,
                            f"The {name} claimed by this checkpoint ({claimed}) is not the independently "
                            f"recorded one ({expected_digest})")
            return uniform

        if not self.is_lora:
            # Both tied names are in a full state; loading conflicting copies would keep
            # whichever loaded last, so equality is checked before anything is mutated.
            require(bool(torch.equal(state[_TIED_OUTPUT_KEY].cpu(), state[_TIED_INPUT_KEY].cpu())),
                    "The checkpoint's tied output projection differs from its input embedding; "
                    "loading it would silently keep whichever copy loaded last")
            resting_dtype = verify_export()
            self.load_state_dict(state, strict=True)
        else:
            resting_dtype = verify_export()
            result = self.load_state_dict(state, strict=False)
            require(not result.unexpected_keys
                    and sorted(result.missing_keys) == self.base_state_keys(),
                    "After the adapter load the only missing keys must be exactly the frozen "
                    f"base keys; got unexpected {list(result.unexpected_keys)[:6]}")
        require(self.dtype_policy() == before,
                "Loading a checkpoint changed a parameter dtype; precision must survive a restore")
        # The export provenance is now this model's own: restored from the validated block (a deep
        # copy, so the file's metadata and the model cannot alias), and CLEARED when the file has
        # none, so a later save cannot describe weights that were loaded over a previous export.
        export = self.export_block_after_load(meta)
        self.export_record = None if export is None or export.get("merge_status") == "not_merged" \
            else copy.deepcopy({key: export.get(key) for key in ("merge_status", "source_adapter", "export_dtype")})
        if self.export_record is not None:
            # The file declares ITS dtype; this model keeps its OWN (a receiver widened to fp64 holds fp64 after loading
            # an fp32 export, and loading preserves the receiver's dtypes). The preflight established that one dtype
            # before any tensor was copied, so the in-memory record describes it as soon as the load has succeeded,
            # rather than only after the next save recomputes it.
            self.export_record["export_dtype"] = resting_dtype
        return {"format": meta["format"], "keys": len(state), "strict": True,
                "legacy": legacy_note}

    def export_block_after_load(self, meta):
        """The export block this model would adopt from ``meta`` (``None`` when the load clears it).

        The ONE rule the loader and a caller's lineage preflight share: only a native file of this model's own format carries a readable
        export block; a historical ``/1`` file's block is ignored."""
        wanted = FORMAT_ADAPTER if self.is_lora else FORMAT_FULL
        return meta.get("export") if isinstance(meta, dict) and meta.get("format") == wanted else None

    @staticmethod
    def _require_uniform_receiver(export, current, keys):
        """A merged or adapter-dropped export keeps ONE dtype after the load, so the receiver must rest in one.

        Loading preserves the receiver's dtypes. A receiver that already holds two (an fp32 base with a
        widened table, say) would stay mixed, and its next save would be an artifact that claims a
        single export dtype it does not have. That is refused here, before any tensor is copied.
        """
        if export.get("merge_status") not in ("merged", "adapters_dropped"):
            return
        resting = sorted({str(current[key].dtype) for key in keys})
        require(len(resting) == 1,
                f"A {export.get('merge_status')} export needs a receiver that rests in one uniform dtype, "
                f"but this receiver holds {resting}; allocate it at the export's dtype first "
                "(adopt_export_dtype)")
        return resting[0]

    @staticmethod
    def _validate_export_block(export, state):
        """Judge the export block of a native file before anything is copied.

        It must say what the writer says: a merge status the writer emits, the exact digest and dtype
        inventory of these tensors, and -- for a merged or adapter-dropped export -- the adapter it
        came from and a single export dtype that the tensors actually have. An ordinary unmerged or
        adapter-only state can have mixed dtypes and a null ``export_dtype``.
        """
        require(isinstance(export, dict), "The checkpoint's export block is not a mapping")
        status = export.get("merge_status")
        require(status in MERGE_STATUSES,
                f"The checkpoint's merge status {status!r} is not one this writer emits {MERGE_STATUSES}")
        dtypes = sorted({str(tensor.dtype) for tensor in state.values()})
        require(export.get("state_sha256") == state_tensors_digest(state),
                "The checkpoint's tensors do not match the digest its metadata recorded")
        require(export.get("tensor_dtypes") == dtypes,
                "The checkpoint's tensor dtypes differ from the dtypes its metadata declared")
        if status == "not_merged":
            require(export.get("source_adapter") is None and export.get("export_dtype") is None,
                    "An unmerged export names no source adapter and no export dtype")
            return
        source = export.get("source_adapter")
        require(isinstance(source, dict) and isinstance(source.get("adapter_state_sha256"), str)
                and isinstance(source.get("lora"), dict),
                f"A {status} export must carry the provenance of the adapter it came from")
        require(len(dtypes) == 1 and export.get("export_dtype") == dtypes[0],
                f"A {status} export declares dtype {export.get('export_dtype')!r} but its tensors are {dtypes}")

    def _require_bound_migration(self, state, meta, record):
        """A ``migrated_from`` field is a claim. It is honoured only with the record that proves it.

        The record must be the separate artifact ``migrate_legacy_checkpoint`` produced, and it must
        bind to THIS state and THIS metadata, through the digests of the tensors, of the migrated
        metadata, and of the frozen evidence; and the vocabulary the file carries must be the one the
        evidence established. A hand-edited ``migrated_from`` carries no evidence by itself.
        """
        claim = meta["migrated_from"]
        require(isinstance(claim, dict) and isinstance(record, dict)
                and record.get("schema") == MIGRATION_RECORD_SCHEMA,
                "The checkpoint says it was migrated from a legacy file but no migration record "
                f"({MIGRATION_RECORD_SCHEMA!r}) was supplied, so the claim has no evidence behind it")
        old, new, evidence = record.get("old"), record.get("new"), record.get("evidence")
        require(isinstance(old, dict) and isinstance(new, dict) and isinstance(evidence, dict),
                "The migration record is malformed")
        require(new.get("state_sha256") == state_tensors_digest(state) == old.get("state_sha256"),
                "The migration record is not bound to these tensors")
        require(new.get("meta_sha256") == _canonical_digest(meta),
                "The migration record is not bound to this checkpoint's metadata")
        require(claim.get("evidence_sha256") == _canonical_digest(evidence)
                and claim.get("meta_sha256") == old.get("meta_sha256"),
                "The migration record's evidence or original metadata is not the one the checkpoint claims")
        require(evidence.get("schema") == MAPPING_EVIDENCE_SCHEMA
                and evidence.get("checkpoint_state_sha256") == state_tensors_digest(state),
                "The migration evidence was not frozen against these tensors")
        saved = meta.get("condition_vocabulary")
        require(_well_formed_vocabulary(evidence.get("condition_vocabulary")) is None
                and saved == {"conditioned": True, **{name: list(evidence["condition_vocabulary"][name])
                                                      for name in _VOCABULARY_NAMES}},
                "The vocabulary this checkpoint carries is not the one its migration evidence established")
