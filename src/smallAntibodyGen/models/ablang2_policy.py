"""The pinned native AbLang2 trunk, loaded strictly, conditioned without a rewrite.

The pinned upstream package **is** the production trunk. It is not vendored and
not reimplemented, so trunk parity is definitional rather than something a test
has to keep re-establishing. Five decisions carry the scientific weight:

* **The native double attention scaling is retained, untouched.** The pinned
  ``encoderblock.py`` scales the queries by ``head_dim ** -0.5`` *and* divides the
  scores by ``sqrt(head_dim)``, so the effective logit scale is ``1 / head_dim``
  -- ``1/24`` at ``480/20`` heads, not ``1/sqrt(24)``. Whether that was intended
  upstream is irrelevant here: the released weights were trained under it, and
  "fixing" it would mis-calibrate every attention head in the checkpoint.
  :func:`attention_scaling_record` records the measured product so the fact is a
  number in the artifacts rather than a comment.
* **The constructor is called explicitly; ``hparams.json`` is mapped, not
  splatted.** The released file carries ``pad_tkn`` where the constructor takes
  ``padding_tkn``, and it carries ``start_tkn``/``end_tkn``/``sep_tkn``, which the
  constructor does not accept at all. ``**hparams`` therefore raises, and the
  obvious repair -- filtering to the accepted names -- would silently discard
  three sentinel declarations. :func:`native_hyperparameters` maps the one
  renamed key and *verifies* the three dropped ones against the tokenizer
  constants before dropping them.
* **The output projection is tied to the input embedding by object identity**,
  captured at ``AbHead.__init__`` as ``self.weights = weights``. Two consequences
  are asserted rather than discovered: ``state_dict()`` carries that one tensor
  under two keys (so a strict load touches it twice and both must agree), and
  replacing ``aa_embed_layer`` after construction would leave ``AbHead`` pointing
  at the old tensor. This route therefore **never grows the vocabulary** -- it
  does not need to, because mask id 23 is native.
* **Conditions are injected by a forward pre-hook on the first encoder block**,
  which is the same tensor an embedding-level addition would modify, reached
  without reimplementing ``AbRep.forward``. At zero initialisation the added
  vector is exactly ``0.0``, so the conditioned forward is **bit-identical** to
  the native one -- not "identical up to fp32 noise". :meth:`ConditionedAbLang2.
  native_parity` measures that. The hook is a **stateless callable whose injection
  lives on the hooked module**, not a closure over the wrapper: ``copy.deepcopy``
  treats a function as atomic, so a closure-based hook would leave every copy
  injecting the *original* wrapper's conditions. Copies therefore need their own injection state.
  :meth:`ConditionedAbLang2.frozen_reference`
  is the explicit construction path and :meth:`reference_parity` is the check.
* **Local loading.** The wrapper imports upstream AbLang2 model modules from
  the supplied package directory without running its top-level initializer.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import itertools
import math
import sys
import threading
import types
from dataclasses import dataclass
from pathlib import Path

import torch

from ..experiments.her2_routes_serial import (
    ABLANG_END_ID,
    ABLANG_MASK_ID,
    ABLANG_PAD_ID,
    ABLANG_SEP_ID,
    ABLANG_START_ID,
    ABLANG_VOCAB_SIZE,
    ablang_canonical_ids,
)
from ..experiments.her2_routes_conditions import unconditioned_vocabulary, vocabulary_difference
from ..experiments.her2_runtime import require, sha256

#: Parameter count of the released checkpoint, measured by strict load. Asserted
#: so an upstream re-release is a loud failure rather than a different model.
ABLANG2_PARAMETERS = 44811050

#: The constructor's accepted keyword names, transcribed from the pinned
#: ``AbLang.__init__`` signature.
CONSTRUCTOR_KEYS = ("vocab_size", "hidden_embed_size", "n_attn_heads", "n_encoder_blocks",
                    "padding_tkn", "mask_tkn", "layer_norm_eps", "a_fn", "dropout")
#: ``hparams.json`` key -> constructor keyword. The only rename in the release.
HPARAM_RENAMES = {"pad_tkn": "padding_tkn"}
#: ``hparams.json`` keys the constructor does not accept. Each is verified against
#: the tokenizer constant it declares and then dropped, with the check recorded.
HPARAM_SENTINEL_CHECKS = {"start_tkn": ABLANG_START_ID, "end_tkn": ABLANG_END_ID,
                          "sep_tkn": ABLANG_SEP_ID}
#: Keys that are descriptive only.
HPARAM_IGNORED = ("name",)

#: Files whose bytes are part of this campaign's frozen identity even though they
#: live outside the repository. ``her2_replay_spec.source_closure`` walks
#: repository-local modules and records externals by *version*; an upstream
#: package imported from an artifact volume has no distribution metadata, so its
#: version record would be ``unresolved`` and the bytes would be unfrozen.
NATIVE_SOURCE_FILES = (
    "ablang2/__init__.py",
    "ablang2/models/ablang2/ablang.py",
    "ablang2/models/ablang2/encoderblock.py",
    "ablang2/models/ablang2/tokenizers.py",
    "ablang2/models/ablang2/vocab.py",
)

def _invalidate_rotary_caches(model: torch.nn.Module) -> None:
    """Zero every derived rotary cached-length counter (``cached_*seq_len``) so the next forward recomputes rotary
    frequencies from live tensors instead of trusting a cache built before a weight restore or another forward.

    Replaces tensor counters with ``torch.zeros_like(value)`` rather than calling in-place ``zero_()`` so counters
    allocated under ``torch.inference_mode()`` can be cleared safely outside inference mode."""
    with torch.no_grad():
        for module in model.modules():
            for name in sorted(set(module._buffers) | set(vars(module))):
                if not (name.startswith("cached_") and name.endswith("seq_len")):
                    continue
                value = getattr(module, name, None)
                if isinstance(value, torch.Tensor):
                    zeroed = torch.zeros_like(value)
                    if name in module._buffers:
                        module._buffers[name] = zeroed
                    else:
                        setattr(module, name, zeroed)
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    setattr(module, name, type(value)(0))


# ---------------------------------------------------------------------------
# loading the pinned package without executing its __init__
# ---------------------------------------------------------------------------

def _synthetic_package(name, directory):
    module = types.ModuleType(name)
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = [str(directory)]
    module.__spec__ = spec
    module.__path__ = [str(directory)]
    module.__package__ = name
    return module


_NATIVE_IMPORT_LOCK = threading.RLock()


def load_native_modules(package_root):
    """Resolve relative imports under a private name without running package initializers."""
    directory = (Path(package_root) / "ablang2" / "models" / "ablang2").resolve()
    require(directory.is_dir(), f"Pinned native package directory {directory} is missing")
    alias = "_smallantibodygen_ablang2_" + hashlib.sha256(str(directory).encode()).hexdigest()
    with _NATIVE_IMPORT_LOCK:
        created = alias not in sys.modules
        if created:
            sys.modules[alias] = _synthetic_package(alias, directory)
        try:
            modules = {part: importlib.import_module(f"{alias}.{part}")
                       for part in ("ablang", "encoderblock", "tokenizers")}
            constructor = modules["ablang"].AbLang
        except BaseException:
            if created:
                for name in tuple(sys.modules):
                    if name == alias or name.startswith(alias + "."):
                        del sys.modules[name]
            raise
    return {"AbLang": constructor, "modules": modules,
            "synthetic_packages": [alias] if created else [],
            "note": ("the package __init__.py files are hashed as part of the frozen identity and "
                     "are deliberately not executed")}


def native_source_digests(package_root, *, files=NATIVE_SOURCE_FILES):
    """``{logical path: sha256}`` for the pinned native sources.

    Folded into the campaign's freeze aggregate. A missing file is refused rather
    than skipped: the closure is the thing the numbers are attributed to.
    """
    base = Path(package_root)
    digests = {}
    for relative in files:
        target = base / relative
        require(target.is_file(),
                f"{relative} is part of the frozen external source closure but is missing under "
                f"{base}. Re-run the acquire stage; an absent file changes the identity without "
                "anybody noticing.")
        digests[relative] = sha256(target)
    return digests


def native_hyperparameters(hparams):
    """Map ``hparams.json`` onto the constructor, verifying what it drops.

    Returns ``(kwargs, record)``. The record names the rename, the verified
    sentinels and anything ignored, so the mapping is auditable instead of being
    a dictionary comprehension somebody has to reverse-engineer.
    """
    document = dict(hparams)
    kwargs, renamed, verified, ignored, unexpected = {}, {}, {}, [], []
    for key, value in document.items():
        if key in HPARAM_RENAMES:
            kwargs[HPARAM_RENAMES[key]] = value
            renamed[key] = HPARAM_RENAMES[key]
        elif key in HPARAM_SENTINEL_CHECKS:
            expected = HPARAM_SENTINEL_CHECKS[key]
            require(int(value) == int(expected),
                    f"hparams declares {key}={value} and the pinned tokenizer vocabulary says "
                    f"{expected}. These two must agree before the key is dropped; a disagreement "
                    "means the serialisation this campaign asserts is wrong.")
            verified[key] = int(value)
        elif key in HPARAM_IGNORED:
            ignored.append(key)
        elif key in CONSTRUCTOR_KEYS:
            kwargs[key] = value
        else:
            unexpected.append(key)
    require(not unexpected,
            f"hparams.json carries unrecognised key(s) {sorted(unexpected)}. A released "
            "hyperparameter this loader does not understand is not silently discarded.")
    missing = [key for key in ("vocab_size", "hidden_embed_size", "n_attn_heads",
                               "n_encoder_blocks", "padding_tkn", "mask_tkn")
               if key not in kwargs]
    require(not missing, f"hparams.json is missing required constructor value(s) {missing}")
    require(int(kwargs["vocab_size"]) == ABLANG_VOCAB_SIZE,
            f"The released vocabulary size is {kwargs['vocab_size']}, not {ABLANG_VOCAB_SIZE}")
    require(int(kwargs["padding_tkn"]) == ABLANG_PAD_ID
            and int(kwargs["mask_tkn"]) == ABLANG_MASK_ID,
            "The released pad/mask token ids disagree with the pinned vocabulary")
    kwargs.setdefault("dropout", 0.0)
    require(float(kwargs["dropout"]) == 0.0,
            "This campaign trains and scores at dropout 0. A nonzero attention dropout makes a "
            "batched score differ from an unbatched one, which is the property I8 asserts.")
    return kwargs, {"kwargs": {k: (float(v) if isinstance(v, float) else v)
                               for k, v in sorted(kwargs.items())},
                    "renamed": renamed, "verified_and_dropped": verified,
                    "ignored": sorted(ignored),
                    "rule": ("hparams.json is mapped key by key. ``**hparams`` raises on "
                             "``pad_tkn`` and filtering to the accepted names would discard three "
                             "sentinel declarations unchecked.")}


# ---------------------------------------------------------------------------
# incoming-checkpoint safety: dense tensors only, and the tied alias checked BEFORE a copy
# ---------------------------------------------------------------------------

def _require_dense_tensors(state, *, label):
    """Every value of ``state`` is a materialized, dense, strided tensor. Raised BEFORE any value is read or copied.

    Sparse (every sparse layout), quantized, nested and meta tensors can match a destination's shape and dtype exactly and still not
    be loadable values: a sparse tensor of the right shape is the realistic late fault, so it is refused by layout, up front."""
    for key, tensor in state.items():
        require(isinstance(tensor, torch.Tensor), f"{label}: {key!r} is not a tensor")
        kind = None
        if tensor.layout is not torch.strided:
            kind = f"{tensor.layout}"
        elif tensor.is_quantized:
            kind = "quantized"
        elif getattr(tensor, "is_nested", False):
            kind = "nested"
        elif tensor.device.type == "meta":
            kind = "meta"
        require(kind is None,
                f"{label}: {key!r} is a {kind} tensor; only materialized dense strided tensors can be loaded, and nothing was copied")


def _tied_state_names(state, weight):
    """The keys of ``state`` (a ``state_dict()`` of the receiver) that are views of ``weight``'s storage: the tied alias, by name."""
    pointer = weight.data_ptr()
    return sorted(name for name, tensor in state.items() if tensor.numel() and tensor.data_ptr() == pointer)


def _require_incoming_aliases(state, names, *, label):
    """The checkpoint holds EVERY alias of the tied tensor and the aliases agree exactly. A partial tie is invalid.

    ``state_dict()`` carries the one shared tensor under several keys, and a load writes each in turn: aliases that disagree would
    silently keep whichever key loaded last. Shapes and dtypes are compared first, so the content comparison never casts."""
    if len(names) < 2:
        return
    absent = [name for name in names if name not in state]
    require(not absent, f"{label}: the tied tensor is stored under {names} and the checkpoint lacks {absent}; a partial tie is invalid")
    first = state[names[0]]
    for other in names[1:]:
        second = state[other]
        require(first.shape == second.shape and first.dtype == second.dtype and bool(torch.equal(first, second)),
                f"{label}: the tied output projection differs from its input embedding ({names[0]!r} vs {other!r})")


def _declared_tie(native):
    """``(head weights, embedding weight)`` of a native trunk that declares the output-projection tie, ``None`` for a headless
    fixture that declares neither side, and a ``ValueError`` for a PARTIAL declaration or for a tie that is not one tensor."""
    head, representation = getattr(native, "AbHead", None), getattr(native, "AbRep", None)
    embedding = getattr(representation, "aa_embed_layer", None)
    projection = getattr(head, "weights", None)
    table = getattr(embedding, "weight", None)
    if projection is None and table is None:
        return None
    require(projection is not None and table is not None,
            "The native trunk declares only one side of the output-projection tie (AbHead.weights / AbRep.aa_embed_layer.weight); "
            "a partial tie is invalid")
    require(projection is table,
            "AbLang2's output projection is no longer the input embedding tensor. The tie is by object identity captured at "
            "AbHead.__init__; if it has been broken, the vocabulary and head assumptions in this module need re-deriving, not patching.")
    return projection, table


@dataclass(frozen=True)
class NativeAbLang2:
    """A strict-loaded native trunk plus the evidence that it is the pinned one."""

    model: object
    hyperparameters: dict
    load_record: dict

    @property
    def hidden_size(self):
        return int(self.hyperparameters["hidden_embed_size"])

    @property
    def blocks(self):
        return list(self.model.AbRep.encoder_blocks)

    def document(self):
        return {"hyperparameters": dict(self.hyperparameters), "load": dict(self.load_record)}


def load_pinned_ablang2(weights_root, *, package_root, device="cpu", expect_parameters=True):
    """Explicit construction plus ``strict=True`` load of ``model.pt``.

    ``weights_only=True`` on the torch load: the checkpoint is a tensor container
    and nothing in it should be executing code.
    """
    import json
    weights_root = Path(weights_root)
    hparams_path = weights_root / "hparams.json"
    weights_path = weights_root / "model.pt"
    for target in (hparams_path, weights_path):
        require(target.is_file(), f"Pinned AbLang2 artifact {target} is missing")
    hparams = json.loads(hparams_path.read_text(encoding="utf-8"))
    kwargs, mapping = native_hyperparameters(hparams)
    native = load_native_modules(package_root)
    model = native["AbLang"](**kwargs)

    head = model.AbHead
    embedding = model.AbRep.aa_embed_layer
    require(head.weights is embedding.weight,
            "AbLang2's output projection is no longer the input embedding tensor. The tie is by "
            "object identity captured at AbHead.__init__; if it has been broken upstream, the "
            "vocabulary and head assumptions in this module need re-deriving, not patching.")
    duplicated = sorted(name for name, tensor in model.state_dict().items()
                        if tensor is embedding.weight or (
                            name.endswith(("AbHead.weights", "aa_embed_layer.weight"))))

    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    state = state.get("state_dict", state) if isinstance(state, dict) and "state_dict" in state \
        else state
    # Before ``load_state_dict`` writes anything: the post-load equality check below reads the SAME destination parameter twice
    # (the tie makes both names one tensor), so it can never see two conflicting SOURCE values. Only the incoming tensors can.
    require(isinstance(state, dict), "The release checkpoint is not a flat mapping of tensors")
    _require_dense_tensors(state, label="The release checkpoint")
    current = model.state_dict()
    _require_incoming_aliases(state, _tied_state_names(current, embedding.weight), label="The release checkpoint")
    require(set(state) == set(current),
            f"The release checkpoint's keys differ from the constructed model's: missing "
            f"{sorted(set(current) - set(state))[:6]}, unexpected {sorted(set(state) - set(current))[:6]}")
    for key, tensor in current.items():
        require(tuple(state[key].shape) == tuple(tensor.shape),
                f"Release tensor {key} has shape {tuple(state[key].shape)}, constructed model expects {tuple(tensor.shape)}")
        require(state[key].dtype == tensor.dtype,
                f"Release tensor {key} is {state[key].dtype} while the constructed model holds {tensor.dtype}; "
                "loading under a mismatched default dtype would round pinned weights silently")
    model.load_state_dict(dict(state), strict=True)
    require(bool(torch.equal(model.AbHead.weights, model.AbRep.aa_embed_layer.weight)),
            "After the strict load the tied output projection and the input embedding hold "
            "different values. state_dict() carries the shared tensor under two keys, so a "
            "checkpoint whose two copies disagree silently keeps whichever loaded last.")
    total = int(sum(p.numel() for p in model.parameters()))
    if expect_parameters:
        require(total == ABLANG2_PARAMETERS,
                f"Loaded {total} AbLang2 parameters, expected {ABLANG2_PARAMETERS}. A different "
                "count is a different release; this campaign retrains rather than coercing.")
    model.eval()
    record = {"weights_sha256": sha256(weights_path), "hparams_sha256": sha256(hparams_path),
              "parameters": total, "strict": True, "weights_only": True,
              "tied_state_dict_keys": duplicated,
              "tie_note": ("AbHead.weights and AbRep.aa_embed_layer.weight are one tensor under "
                           "two state_dict keys. named_parameters() de-duplicates it, which is why "
                           f"the count is {total} and not {total + embedding.weight.numel()}."),
              "native_source_sha256": native_source_digests(package_root),
              "mapping": mapping}
    return NativeAbLang2(model=model.to(device), hyperparameters=kwargs, load_record=record)


def attention_scaling_record(native):
    """The measured effective attention scale of the pinned trunk."""
    attention = native.blocks[0].multihead_attention
    head_dim = int(attention.head_dim)
    query_scale = float(attention.scaling)
    score_divisor = math.sqrt(head_dim)
    return {"head_dim": head_dim, "query_scale": query_scale,
            "score_divisor": float(score_divisor),
            "effective_scale": query_scale / score_divisor,
            "single_scaling_would_be": 1.0 / score_divisor,
            "ratio_to_single": (query_scale / score_divisor) * score_divisor,
            "finding": ("the pinned encoder scales queries by head_dim**-0.5 and then divides the "
                        f"scores by sqrt(head_dim), so the effective logit scale is 1/{head_dim} "
                        f"rather than 1/sqrt({head_dim}). The released weights were trained under "
                        "this, so it is retained exactly; it is recorded as a measurement because "
                        "a later reader will otherwise assume the usual single scaling.")}


# ---------------------------------------------------------------------------
# the conditioned editor
# ---------------------------------------------------------------------------

#: Distinct slot names, so two wrappers that share one trunk object do not read one
#: another's injection. They both hook the same block, and each hook must see only
#: its own wrapper's condition; a single shared slot name would make one wrapper's
#: forward apply the injection once per registered hook.
_INJECTION_SLOTS = itertools.count()


class _ConditionInjection:
    """A deepcopy-safe forward pre-hook. Its state lives on the module it hooks.

    A closure over the wrapper is the obvious implementation and the wrong one:
    ``copy.deepcopy`` copies the hooked module but treats the hook *function* as
    atomic, so the copy's hook still reads the original wrapper's injection. This
    class holds no reference to the wrapper; the injection is an attribute of the
    block under a per-wrapper slot name, so a copied block carries a copied slot
    and a second wrapper on the same block carries its own.
    """

    def __init__(self, slot):
        self.slot = str(slot)

    def __call__(self, module, args, kwargs):
        injection = getattr(module, self.slot, None)
        if injection is None:
            return None
        return (args[0] + injection, *args[1:]), kwargs


class ConditionedAbLang2(torch.nn.Module):
    """The native trunk plus zero-initialised condition tables and an edit head.

    The trunk is the pinned module and is called through its own ``forward``.
    Conditioning enters through a forward pre-hook on ``encoder_blocks[0]``, which
    receives exactly the tensor an embedding-level addition would modify. Three
    properties follow, and all three are tested:

    * at zero initialisation the injected vector is exactly ``0.0``, so the
      conditioned logits are **bit-identical** to the native ones;
    * removing the hook restores the native module unchanged, so the same object
      can serve as its own frozen zero-shot comparator;
    * a deepcopy or a :meth:`frozen_reference` carries **its own** conditioning,
      because the hook is stateless and the injection is an attribute of the
      copied block.

    ``condition_spec=None`` builds an UNCONDITIONED model (a pretrained antibody
    language model has no condition tables to carry): the three condition tables
    keep their names but hold zero rows, ``use_conditions`` is False, the
    vocabulary is :func:`unconditioned_vocabulary` (a distinct case, not an empty
    vocabulary that happens to match another) and a named request is refused
    rather than ignored. An absent request (``condition_indices=None``) supplies
    no injection on either build, so an unconditioned model scores exactly as the
    native trunk does.
    """

    def __init__(self, native, condition_spec=None, *, pointer_positions=512,
                 activation_checkpointing=False):
        super().__init__()
        self.native = native.model
        self.hyperparameters = dict(native.hyperparameters)
        self.load_record = dict(native.load_record)
        self.condition_spec = condition_spec
        self.use_conditions = condition_spec is not None
        self.activation_checkpointing = bool(activation_checkpointing)
        if self.activation_checkpointing:
            from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
            # Wrap before installing the condition hook. The wrapper's input
            # already includes the condition during recomputation, so backward
            # cannot read a subsequently cleared mutable injection attribute.
            # PyTorch's wrapper preserves the native state_dict key namespace.
            self.native.AbRep.encoder_blocks = torch.nn.ModuleList([
                checkpoint_wrapper(block, preserve_rng_state=True)
                for block in self.native.AbRep.encoder_blocks])
        self._native_factory = {"hyperparameters": dict(native.hyperparameters),
                                "pointer_positions": int(pointer_positions),
                                "activation_checkpointing": self.activation_checkpointing}
        hidden = int(self.hyperparameters["hidden_embed_size"])
        # Unconditioned: the same three named tables, zero rows, so the state_dict key set (and a checkpoint's shape
        # validation) does not depend on whether the build is conditioned.
        sizes = condition_spec.sizes if condition_spec is not None else {"family": 0, "bin": 0, "assay": 0}
        self.condition_family = torch.nn.Embedding(sizes["family"], hidden)
        self.condition_bin = torch.nn.Embedding(sizes["bin"], hidden)
        self.condition_assay = torch.nn.Embedding(sizes["assay"], hidden)
        # Route 1's query IS the mask position, so no pointer is needed to say
        # WHICH site is being predicted. The table is still allocated, zeroed and
        # left unused by the default path, so the two routes can be compared with
        # and without an explicit pointer without a second architecture.
        self.pointer = torch.nn.Embedding(int(pointer_positions), hidden)
        self.use_pointer = False
        for table in (self.condition_family, self.condition_bin, self.condition_assay,
                      self.pointer):
            torch.nn.init.zeros_(table.weight)
        self.register_buffer("_canonical_ids",
                             torch.tensor(ablang_canonical_ids(), dtype=torch.long),
                             persistent=False)
        self._injection = None
        self._handle = None
        self._slot = f"_her2_condition_injection_{next(_INJECTION_SLOTS)}"
        self.enable_conditioning()

    @classmethod
    def from_release(cls, weights_root, condition_spec=None, *, package_root, device="cpu",
                     pointer_positions=512, activation_checkpointing=False):
        """Strict-load the release and place the WHOLE wrapper on ``device``.

        The added tables are constructed on the default device, so a factory that
        moved only the trunk would leave them behind. The wrapper is moved as one
        object and the placement is asserted rather than assumed.
        """
        native = load_pinned_ablang2(weights_root, package_root=package_root, device=device)
        model = cls(native, condition_spec, pointer_positions=pointer_positions,
                    activation_checkpointing=activation_checkpointing).to(device)
        model.assert_device_consistency(label=f"from_release(device={device!r})")
        return model

    # -- conditioning seam -------------------------------------------------
    @property
    def _hooked_block(self):
        return self.native.AbRep.encoder_blocks[0]

    def _set_injection(self, value):
        """The injection lives on the hooked block, never in a closure."""
        setattr(self._hooked_block, self._slot, value)
        self._injection = value

    def conditioning_hook_attached(self) -> bool:
        """Whether this wrapper's own condition-injection pre-hook is currently registered on the live first encoder block."""
        return (
            self._handle is not None
            and self._handle.id in self._hooked_block._forward_pre_hooks
        )

    def enable_conditioning(self):
        if self.conditioning_hook_attached():
            return self._handle
        self._handle = None
        self._set_injection(None)
        self._handle = self._hooked_block.register_forward_pre_hook(
            _ConditionInjection(self._slot), with_kwargs=True)
        return self._handle

    def disable_conditioning(self):
        """Detach the hook. The remaining object is the native module, unmodified."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._set_injection(None)
        return True

    def __deepcopy__(self, memo):
        """A copy that conditions itself.

        The handle is a ``RemovableHandle`` holding a weakref, and ``copy`` treats
        a weakref as atomic -- a naively copied handle points at the ORIGINAL
        block's hook table, so the copy's ``disable_conditioning`` would unhook the
        original. The handle is therefore dropped from the copy and a fresh hook is
        registered on the copied block. Every other attribute is copied wholesale,
        so a new field cannot be silently omitted.
        """
        import copy as copy_lib
        was_attached = self.conditioning_hook_attached()
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        state = {key: value for key, value in self.__dict__.items()
                 if key not in ("_handle", "_compiled_call_impl")}
        object.__setattr__(clone, "__dict__", {key: copy_lib.deepcopy(value, memo)
                                               for key, value in state.items()})
        # The module copy already has our pre-hook under the original handle id.
        # Remove only our registration, preserving every third-party hook.
        if self._handle is not None:
            block = clone._hooked_block
            block._forward_pre_hooks.pop(self._handle.id, None)
            block._forward_pre_hooks_with_kwargs.pop(self._handle.id, None)
        clone._handle = None
        clone._set_injection(None)
        if was_attached:
            clone.enable_conditioning()
        return clone

    # -- checkpoints ---------------------------------------------------------
    FORMAT = "ablang2-conditioned/1"

    def condition_vocabulary(self):
        """The ordered meaning of every row of the three condition tables, or ``conditioned: False`` when there are none."""
        if self.condition_spec is None:
            return unconditioned_vocabulary()
        return self.condition_spec.checkpoint_vocabulary()

    def condition_dropout(self):
        """Training-time dropout rates (``None`` when unconditioned). Not part of any row's meaning."""
        return None if self.condition_spec is None else self.condition_spec.dropout()

    def checkpoint_identity(self):
        """What this model was built over: the pinned release and the one added table's size."""
        record = self.load_record
        return {"weights_sha256": record.get("weights_sha256"),
                "hparams_sha256": record.get("hparams_sha256"),
                "parameters": record.get("parameters"),
                "pointer_positions": int(self._native_factory["pointer_positions"])}

    def checkpoint_state(self):
        """``(state, meta)``. ``meta`` carries the ordered request vocabulary.

        A condition table row is only an index. Without the vocabulary, two models with the same
        number of assays and different names have identically shaped tables whose rows answer
        different requests, and nothing at load time can tell.
        """
        return (self.state_dict(),
                {"format": self.FORMAT, "base_identity": self.checkpoint_identity(),
                 "condition_vocabulary": self.condition_vocabulary(),
                 "condition_dropout": self.condition_dropout()})

    def load_checkpoint_state(self, state, meta, *, for_inference=False):
        """Restore :meth:`checkpoint_state`, refusing any mismatch BEFORE a tensor is copied.

        The same contract as ``ConditionedDPLM.load_checkpoint_state``: required metadata, the
        release it was built over, the ordered vocabularies (a same-size substitution, a changed
        family order and a conditioned/unconditioned mismatch each fail), the dropout rates an
        exact resume needs (an inference load may differ), then keys, shapes and dtypes.
        """
        require(isinstance(meta, dict) and meta.get("format") == self.FORMAT,
                f"The checkpoint format {None if not isinstance(meta, dict) else meta.get('format')!r} "
                f"is not {self.FORMAT!r}")
        require(isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()),
                "The checkpoint state is not a flat mapping of tensors")
        # Layout first: nothing below may read the CONTENTS of a tensor that is not a materialized dense one.
        _require_dense_tensors(state, label="The checkpoint")
        required = ["base_identity", "condition_vocabulary"] + ([] if for_inference else ["condition_dropout"])
        missing = [name for name in required if name not in meta]
        require(not missing,
                f"The checkpoint's metadata is missing required field(s) {missing}; a file that "
                "does not say what its condition rows mean cannot answer a named request")
        require(meta["base_identity"] == self.checkpoint_identity(),
                f"The checkpoint was built over {meta['base_identity']}, this model over "
                f"{self.checkpoint_identity()}")
        difference = vocabulary_difference(meta["condition_vocabulary"], self.condition_vocabulary())
        require(difference is None, f"Condition vocabulary mismatch: {difference}")
        if not for_inference:
            require(meta["condition_dropout"] == self.condition_dropout(),
                    f"Condition-dropout settings differ: checkpoint {meta['condition_dropout']}, model "
                    f"{self.condition_dropout()}; an exact resume must keep them")
        current = self.state_dict()
        require(set(state) == set(current),
                f"The checkpoint's keys differ from the model's: missing "
                f"{sorted(set(current) - set(state))[:6]}, unexpected {sorted(set(state) - set(current))[:6]}")
        for key, tensor in current.items():
            require(tuple(state[key].shape) == tuple(tensor.shape),
                    f"{key} has shape {tuple(state[key].shape)}, the model holds {tuple(tensor.shape)}")
            require(state[key].dtype == tensor.dtype,
                    f"{key} is {state[key].dtype} and the model holds {tensor.dtype}; loading would "
                    "cast it silently")
        # The output projection and the input embedding are one tensor under two keys; copies that
        # disagree would silently keep whichever loaded last. The RECEIVER's tie is verified first (a
        # headless model-level fixture declares neither side and has none), then the incoming aliases.
        tie = _declared_tie(self.native)
        if tie is not None:
            _require_incoming_aliases(state, _tied_state_names(current, tie[1]), label="The checkpoint")
        # Everything above was a refusal: nothing has been written. From here the load is all-or-nothing, including
        # against an unexpected copy or load-hook exception: every UNIQUE destination tensor (a tied alias is one) is
        # backed up and put back if the commit does not complete.
        backups, seen = [], set()
        for tensor in current.values():
            identity = (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
            if tensor.numel() and identity not in seen:
                seen.add(identity)
                backups.append((tensor, tensor.detach().clone()))
        before = {name: parameter.dtype for name, parameter in self.named_parameters()}
        try:
            # Plain dict strips any PyTorch _metadata (such as assign_to_params_buffers=True) so weights are always
            # copied in-place into existing parameter objects and tied aliases can never be rebound.
            self.load_state_dict(dict(state), strict=True)
            require({name: parameter.dtype for name, parameter in self.named_parameters()} == before,
                    "Loading a checkpoint changed a parameter dtype; precision must survive a restore")
            if tie is not None:
                _declared_tie(self.native)                   # the tie must have survived the commit as ONE object
            _invalidate_rotary_caches(self)
        except BaseException:
            with torch.no_grad():
                for tensor, saved in backups:
                    tensor.copy_(saved)
            _invalidate_rotary_caches(self)
            raise
        return {"format": self.FORMAT, "keys": len(state)}

    def frozen_reference(self, *, strict=True):
        """An independent, eval-mode, non-trainable copy with its own conditioning.

        Built by deepcopy and then re-verified against this model's state dict, so
        the reference is the thing it claims to be rather than the thing whose
        weights happen to match. Preference optimisation compares against this; a
        reference that silently used the policy's own conditioning would make the
        KL term read zero for the wrong reason.
        """
        import copy as copy_lib
        reference = copy_lib.deepcopy(self)
        reference.load_state_dict(self.state_dict(), strict=bool(strict))
        reference.eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        require(reference._hooked_block is not self._hooked_block,
                "The frozen reference shares the trunk block with the policy, so training the "
                "policy would move the reference")
        return reference

    @torch.no_grad()
    def reference_parity(self, other, tokens, *, condition_indices=None, tolerance=0.0):
        """Two models with identical state must produce identical conditioned logits.

        Use nonzero condition tables to exercise each wrapper's injection hook.
        """
        mine = self.forward(tokens, condition_indices=condition_indices)
        theirs = other.forward(torch.as_tensor(tokens, dtype=torch.long, device=mine.device),
                               condition_indices=condition_indices)
        difference = float((mine.double() - theirs.double()).abs().max())
        tables_zero = all(bool(torch.all(table.weight == 0)) for table in
                          (self.condition_family, self.condition_bin, self.condition_assay))
        require(difference <= float(tolerance),
                f"A reference constructed from this model disagrees by {difference} logits under "
                "the same conditions. Identical state dicts and different outputs means the "
                "conditioning seam is not travelling with the copy.")
        return {"max_abs_difference": difference, "tolerance": float(tolerance),
                "condition_tables_all_zero": bool(tables_zero),
                "meaningful": not tables_zero,
                "note": ("with zero-initialised tables this passes trivially. The evidence comes "
                         "from running it after the tables have nonzero rows.")}

    def condition_vector(self, condition_indices):
        """``(B, 1, hidden)`` additive conditioning, broadcast over positions; ``None`` when no request is made.

        ``None`` is "no request" on EVERY build, conditioned or not: an absent request supplies no injection, even on a conditioned
        model whose tables are nonzero (an all-zero index triple selects real rows, so it cannot stand for absence). Indices on an
        unconditioned build are refused before any lookup."""
        if condition_indices is None:
            return None
        require(self.use_conditions,
                "Conditions were requested but this model was built unconditioned (it has no condition tables); silently "
                "ignoring them would report an unconditioned model as a conditioned one.")
        indices = torch.as_tensor(condition_indices, dtype=torch.long,
                                  device=self.condition_family.weight.device)
        require(indices.dim() == 2 and indices.shape[1] == 3,
                f"Condition indices must be (B, 3), got {tuple(indices.shape)}")
        total = (self.condition_family(indices[:, 0]) + self.condition_bin(indices[:, 1])
                 + self.condition_assay(indices[:, 2]))
        return total.unsqueeze(1)

    def forward(self, tokens, *, condition_indices=None, pointer_indices=None):
        """Full-vocabulary logits for every position, with conditioning applied."""
        tokens = torch.as_tensor(tokens, dtype=torch.long,
                                 device=self.condition_family.weight.device)
        require(tokens.dim() == 2, f"Tokens must be (B, T), got {tuple(tokens.shape)}")
        injection = None
        if condition_indices is not None:
            injection = self.condition_vector(condition_indices)
            # One (family, bin, assay) triple PER ROW. A single triple would otherwise broadcast over a larger batch silently.
            require(injection.shape[0] == tokens.shape[0],
                    f"Condition indices describe {injection.shape[0]} row(s) and the token batch has {tokens.shape[0]}; "
                    "each row needs its own (family, bin, assay) triple")
        if pointer_indices is not None:
            require(self.use_pointer,
                    "Pointer indices were supplied but this editor was built without the pointer "
                    "path enabled; silently ignoring them would report an ablation as the default")
            pointer = self.pointer(torch.as_tensor(
                pointer_indices, dtype=torch.long, device=tokens.device))
            injection = pointer if injection is None else injection + pointer
        require(self.conditioning_hook_attached() or injection is None,
                "Conditioning was requested but the injection hook is detached, so the condition "
                "would be silently ignored and the run would report an unconditioned model as a "
                "conditioned one.")
        if injection is not None:
            injection = injection * tokens.ne(ABLANG_PAD_ID).unsqueeze(-1)
        self._set_injection(injection)
        try:
            logits = self.native(tokens)
        finally:
            self._set_injection(None)
        return logits

    #: Where :meth:`_capture_states` reads the token states from.
    CAPTURE_LAST_BLOCK = "last_block"
    CAPTURE_HEAD_INPUT = "head_input"

    def _capture_states(self, tokens, *, condition_indices=None, point=CAPTURE_LAST_BLOCK):
        """Run the ordinary conditioned :meth:`forward` once and return the ``(B, T, hidden)`` states at ``point``.

        The capture is a TEMPORARY hook, removed in ``finally`` (a failing forward leaves none), and it leaves every other hook,
        including this wrapper's own condition injection, in place:

        * ``"last_block"``: the output of ``AbRep.encoder_blocks[-1]``. In the pinned release that is BEFORE
          ``layer_norm_after_encoder_blocks``.
        * ``"head_input"``: the positional argument of ``AbHead``'s forward, i.e. what the pinned ``AbRep`` hands the head AFTER that
          final normalisation. It must fire exactly once per forward.
        """
        captured = {"count": 0}
        if point == self.CAPTURE_LAST_BLOCK:
            def hook(_module, _args, output):
                captured["count"] += 1
                captured["state"] = output[0] if isinstance(output, tuple) else output
            handle = self.native.AbRep.encoder_blocks[-1].register_forward_hook(hook)
            empty = ("The last AbLang2 encoder block emitted nothing during the forward, so there is no "
                     "representation to pool. The block layout changed and the head would otherwise "
                     "train on whatever was in the buffer.")
        elif point == self.CAPTURE_HEAD_INPUT:
            require(getattr(self.native, "AbHead", None) is not None,
                    "This native trunk has no AbHead, so there is no head input to capture")

            def hook(_module, args, kwargs):
                captured["count"] += 1
                captured["state"] = args[0] if args else next(iter(kwargs.values()), None)
            handle = self.native.AbHead.register_forward_pre_hook(hook, with_kwargs=True)
            empty = ("AbHead was never called during the forward, so there is no head input to read. The native "
                     "forward changed and the readout would otherwise be whatever was left in the buffer.")
        else:
            raise ValueError(f"Unknown capture point {point!r}")
        try:
            self.forward(tokens, condition_indices=condition_indices)
        finally:
            handle.remove()
        require("state" in captured and captured["state"] is not None, empty)
        if point == self.CAPTURE_HEAD_INPUT:
            require(captured["count"] == 1, f"AbHead ran {captured['count']} times in one forward; a readout needs exactly one input")
        state = captured["state"]
        require(state.dim() == 3,
                f"Expected (B, T, hidden) at {point!r}, got {tuple(state.shape)}")
        return state

    def head_input_states(self, tokens, *, condition_indices=None):
        """``(B, T, hidden)`` states exactly as ``AbHead`` receives them: the final encoder block's output AFTER the pinned
        ``layer_norm_after_encoder_blocks``. The readout the released model's own head reads (see :meth:`representation`, which is
        the earlier, pre-normalisation state). Differentiable; the caller owns ``no_grad`` and eval mode."""
        return self._capture_states(tokens, condition_indices=condition_indices, point=self.CAPTURE_HEAD_INPUT)

    def representation(self, tokens, *, attention_mask=None, condition_indices=None):
        """``(B, hidden)`` mean-pooled output of the LAST ENCODER BLOCK: differentiable, and PRE-final-normalisation.

        This is NOT the head's input. The pinned ``AbRep`` applies ``layer_norm_after_encoder_blocks`` after the last block and
        hands that to ``AbHead``; :meth:`head_input_states` reads the head's actual input, and the policy readout uses it. This
        method keeps its original meaning for the callers that train on the block output.

        Captured with a temporary forward hook on the last encoder block rather
        than by calling a submodule directly: the pinned release exposes ``AbRep``
        and its blocks, and which of them returns a bare tensor is a property of
        that release. A hook reads whatever the block emits and cannot be wrong
        about the module's signature.

        The pooling is over the real tokens only. Averaging the padding would make
        a head's prediction depend on the longest row in its batch, and the two
        routes pad to different widths.
        """
        state = self._capture_states(tokens, condition_indices=condition_indices, point=self.CAPTURE_LAST_BLOCK)
        real = torch.as_tensor(tokens, device=state.device).ne(ABLANG_PAD_ID)
        if attention_mask is not None:
            requested = torch.as_tensor(attention_mask, device=state.device)
            require(requested.shape == real.shape, "Attention mask must match the token batch")
            real = real & requested.bool()
        require(bool(real.any(dim=1).all()), "Cannot pool a row without real tokens")
        return state.masked_fill(~real.unsqueeze(-1), 0).sum(dim=1) / real.sum(dim=1, keepdim=True)

    def assert_device_consistency(self, *, label="ConditionedAbLang2"):
        """Every parameter and buffer on one device. Measured, not assumed."""
        devices = sorted({str(p.device) for p in self.parameters()}
                         | {str(b.device) for b in self.buffers()})
        require(len(devices) == 1,
                f"{label}: parameters and buffers span {devices}. A trunk on CUDA with the added "
                "tables on CPU fails at the first index_select, and only on the device path.")
        return {"device": devices[0], "parameters": int(sum(1 for _ in self.parameters()))}

    def canonical_log_probs(self, tokens, query_slots, *, condition_indices=None):
        """``(B, k, 20)`` log probabilities over the canonical residues at the queries.

        Renormalised over the twenty canonical residues exactly as
        ``her2_policy.CorePolicy`` does, so a Route-1 conditional and a Route-2
        conditional are the same functional and can be compared.
        """
        logits = self.forward(tokens, condition_indices=condition_indices)
        slots = torch.as_tensor(query_slots, dtype=torch.long, device=logits.device)
        require(slots.dim() == 2 and slots.shape[0] == logits.shape[0],
                f"Query slots {tuple(slots.shape)} do not correspond to a batch of "
                f"{logits.shape[0]}")
        gathered = logits.gather(1, slots.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))
        canonical = gathered[..., self._canonical_ids.to(logits.device)]
        return torch.log_softmax(canonical.float(), dim=-1)

    def native_parity(self, tokens, *, condition_indices=None):
        """Measure the conditioned forward against the untouched native forward.

        At zero-initialised tables this is exact, and the record says so with the
        measured maximum absolute difference rather than a tolerance nobody looked
        at. A nonzero table makes it a diagnostic, not an assertion.
        """
        with torch.no_grad():
            conditioned = self.forward(tokens, condition_indices=condition_indices)
            was_enabled = self.conditioning_hook_attached()
            if was_enabled:
                self.disable_conditioning()
            try:
                reference = self.native(torch.as_tensor(tokens, dtype=torch.long,
                                                        device=conditioned.device))
            finally:
                if was_enabled:
                    self.enable_conditioning()
            difference = (conditioned.double() - reference.double()).abs()
        tables_zero = all(bool(torch.all(table.weight == 0)) for table in
                          (self.condition_family, self.condition_bin, self.condition_assay,
                           self.pointer))
        return {"max_abs_difference": float(difference.max()),
                "bit_identical": bool(float(difference.max()) == 0.0),
                "tables_zero_initialised": bool(tables_zero),
                "claim": ("with zero tables the injected vector is exactly 0.0 and the sum is "
                          "exact in fp32, so bit identity is asserted rather than approximated. "
                          "Once the tables have trained this number is a diagnostic.")}

    def parameter_report(self):
        """Native, added and total parameter counts, computed not quoted."""
        added = sum(int(p.numel()) for p in (self.condition_family.weight,
                                            self.condition_bin.weight,
                                            self.condition_assay.weight, self.pointer.weight))
        native_total = int(self.load_record["parameters"])
        total = int(sum(p.numel() for p in self.parameters()))
        require(total == native_total + added,
                f"The editor holds {total} parameters and the native trunk plus the added tables "
                f"is {native_total + added}; a silently shared or duplicated table would show up "
                "exactly here")
        return {"native": native_total, "added": added, "total": total,
                "vocabulary_grown": False,
                "vocabulary_note": ("route 1 adds no vocabulary entries. The output projection is "
                                    "the input embedding by object identity, so growing the "
                                    "vocabulary after construction would leave the head pointing "
                                    "at the old tensor.")}
