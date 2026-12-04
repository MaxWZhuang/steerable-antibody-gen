"""Backbone registry and lazy package exports (``policies/registry.py`` and ``policies/__init__.py``).

Contract under test:
1. Importing ``smallAntibodyGen.policies`` and ``smallAntibodyGen.policies.registry``, enumerating ``list_backbones()``,
   reading ``get_backbone_spec(...)``, rejecting unknown names, and calling ``build_policy("igbert")`` MUST work in a fresh
   process where ``transformers`` and ``safetensors`` are completely unavailable and no weight directory exists.
2. ``REGISTERED_BACKBONES`` is immutable and preserves the exact five-entry order
   ``("dplm_650m", "dplm_150m", "ablang2", "piggen", "igbert")``.
3. ``build_policy(name, **kwargs)`` dispatches strictly to the selected local factory with exact variant/layout/arguments:
   - ``dplm_650m`` and ``dplm_150m`` pin their respective variants, Track A ``single_eos`` layout, ``condition_spec=None``,
     and policy ``name=variant``;
   - ``ablang2`` delegates lazily to ``AbLang2Policy.from_release``;
   - ``piggen`` delegates lazily to ``PIgGenPolicy.from_pretrained_dir``;
   - ``igbert`` immediately raises ``UnsupportedCapability`` naming Step 2 before imports or path reads;
   - unknown names raise ``KeyError`` listing all five valid names.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import smallAntibodyGen.policies as policies_pkg
from smallAntibodyGen.policies import (
    ModelLineage,
    ScoringMode,
    UnsupportedCapability,
)
from smallAntibodyGen.policies import registry

EXPECTED_ORDER = ("dplm_650m", "dplm_150m", "ablang2", "piggen", "igbert")
REPO_ROOT = Path(__file__).resolve().parents[3]


def test_fresh_subprocess_imports_and_metadata_work_without_transformers_or_safetensors():
    """Block ``transformers`` and ``safetensors`` at ``sys.meta_path`` in a clean child interpreter; verify package import,
    registry listing/specs, immutability, unknown-name KeyError, and IgBert Step 2 refusal all succeed without importing them."""
    code = r"""
import importlib.abc
import json
import sys

class _BlockDeps(importlib.abc.MetaPathFinder):
    BLOCKED = ("transformers", "safetensors")
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in self.BLOCKED:
            raise ModuleNotFoundError(f"blocked optional dependency: {fullname}", name=top)
        return None

sys.meta_path.insert(0, _BlockDeps())

import smallAntibodyGen.policies as pkg
from smallAntibodyGen.policies import registry
from smallAntibodyGen.policies.base import UnsupportedCapability

assert "transformers" not in sys.modules
assert "safetensors" not in sys.modules
assert "smallAntibodyGen.policies.piggen" not in sys.modules

names = registry.list_backbones()
assert names == ("dplm_650m", "dplm_150m", "ablang2", "piggen", "igbert")
assert tuple(registry.REGISTERED_BACKBONES.keys()) == names
assert pkg.list_backbones() == names
assert pkg.REGISTERED_BACKBONES is registry.REGISTERED_BACKBONES
assert pkg.get_backbone_spec("piggen") is registry.get_backbone_spec("piggen")
assert "smallAntibodyGen.policies.piggen" not in sys.modules

# Immutability of REGISTERED_BACKBONES and BackboneSpec
try:
    registry.REGISTERED_BACKBONES["new"] = None
    raise AssertionError("REGISTERED_BACKBONES allowed item assignment")
except TypeError:
    pass

specs = {}
for name in names:
    spec = registry.get_backbone_spec(name)
    specs[name] = spec.document()
    try:
        spec.buildable = not spec.buildable
        raise AssertionError(f"BackboneSpec({name}) was mutable")
    except Exception:
        pass

# Unknown name raises KeyError listing all valid names
try:
    registry.get_backbone_spec("not_a_backbone")
    raise AssertionError("unknown backbone did not raise KeyError")
except KeyError as exc:
    msg = str(exc)
    for valid in names:
        assert valid in msg, f"KeyError missing {valid}: {msg}"

try:
    registry.build_policy("not_a_backbone")
    raise AssertionError("build_policy(unknown) did not raise KeyError")
except KeyError as exc:
    msg = str(exc)
    for valid in names:
        assert valid in msg

# IgBert raises UnsupportedCapability mentioning Step 2 before any import or path check
try:
    registry.build_policy("igbert", weights_dir="/nonexistent/never/touched")
    raise AssertionError("build_policy('igbert') did not raise UnsupportedCapability")
except UnsupportedCapability as exc:
    assert "Step 2" in str(exc), f"IgBert refusal omitted Step 2: {exc}"

assert "transformers" not in sys.modules
assert "safetensors" not in sys.modules
print(json.dumps({"ok": True, "names": list(names), "specs": specs}))
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert tuple(payload["names"]) == EXPECTED_ORDER
    assert payload["specs"]["dplm_650m"]["family"] == "masked_diffusion"
    assert payload["specs"]["dplm_650m"]["default_scoring_mode"] == ScoringMode.MASKED_PLL.value
    assert payload["specs"]["dplm_650m"]["buildable"] is True
    assert payload["specs"]["dplm_150m"]["family"] == "masked_diffusion"
    assert payload["specs"]["dplm_150m"]["buildable"] is True
    assert payload["specs"]["ablang2"]["family"] == "masked_lm"
    assert payload["specs"]["ablang2"]["buildable"] is True
    assert payload["specs"]["piggen"]["family"] == "ar_causal"
    assert payload["specs"]["piggen"]["default_scoring_mode"] == ScoringMode.EXACT_AR.value
    assert payload["specs"]["piggen"]["buildable"] is True
    assert payload["specs"]["igbert"]["family"] == "masked_lm"
    assert payload["specs"]["igbert"]["default_scoring_mode"] == ScoringMode.MASKED_PLL.value
    assert payload["specs"]["igbert"]["buildable"] is False
    assert payload["specs"]["igbert"]["factory"] is None


def test_lazy_package_exports_and_unknown_attribute():
    for export in ("PIgGenPolicy", "load_pinned_piggen", "REGISTERED_BACKBONES", "list_backbones", "get_backbone_spec", "build_policy"):
        assert export in dir(policies_pkg)
    with pytest.raises(AttributeError):
        getattr(policies_pkg, "does_not_exist_backbone_symbol")


@pytest.mark.parametrize("variant", ["dplm_650m", "dplm_150m"])
def test_build_policy_dplm_dispatches_pinned_variant_single_eos_unconditioned(variant, monkeypatch):
    """Spy at DPLM factory seams: variant is fixed by registry key, condition_spec is None, layout is single_eos,
    and policy name matches the variant."""
    from smallAntibodyGen.experiments import her2_routes_dplm_pins as pins_lib
    from smallAntibodyGen.models import dplm_policy as dplm_mod
    from smallAntibodyGen.policies import dplm as dplm_adapter

    events = []
    fake_pins = {"variants": {variant: {}}}
    fake_native = object()
    fake_model = object()
    fake_policy = object()

    def spy_load_pins(path):
        events.append(("load_pins", Path(path)))
        return fake_pins

    def spy_load_pinned(weights_dir, *, pins, variant, device):
        events.append(("load_pinned_dplm", weights_dir, pins, variant, device))
        return fake_native

    def spy_conditioned(native, condition_spec, *, token_layout):
        events.append(("ConditionedDPLM", native, condition_spec, token_layout))
        return fake_model

    def spy_policy(model, *, name, lineage, max_positions, score_batch_size):
        events.append(("DPLMPolicy", model, name, lineage, max_positions, score_batch_size))
        return fake_policy

    monkeypatch.setattr(pins_lib, "load_pins", spy_load_pins)
    monkeypatch.setattr(dplm_mod, "load_pinned_dplm", spy_load_pinned)
    monkeypatch.setattr(dplm_mod, "ConditionedDPLM", spy_conditioned)
    monkeypatch.setattr(dplm_adapter, "DPLMPolicy", spy_policy)

    lineage = ModelLineage(stage="base", adapter_kind="none")
    built = registry.build_policy(
        variant,
        weights_dir="/local/dplm_weights",
        device="cpu",
        lineage=lineage,
        max_positions=512,
        score_batch_size=4,
    )
    assert built is fake_policy
    assert events[0][0] == "load_pins" and events[0][1].name == "dplm_pins.json"
    assert events[1] == ("load_pinned_dplm", "/local/dplm_weights", fake_pins, variant, "cpu")
    assert events[2] == ("ConditionedDPLM", fake_native, None, "single_eos")
    assert events[3] == ("DPLMPolicy", fake_model, variant, lineage, 512, 4)

    # Supplying both pins and pins_path is rejected before loading weights
    with pytest.raises(ValueError, match="not both"):
        registry.build_policy(variant, weights_dir="/local/dplm_weights", pins=fake_pins, pins_path="/some/pins.json")


def test_build_policy_ablang2_and_piggen_dispatch_to_local_factories(monkeypatch):
    from smallAntibodyGen.policies import ablang2 as ablang2_mod
    from smallAntibodyGen.policies import piggen as piggen_mod

    seen = []
    sentinel_ab = object()
    sentinel_pg = object()

    def spy_ablang2(**kwargs):
        seen.append(("ablang2", kwargs))
        return sentinel_ab

    def spy_piggen(**kwargs):
        seen.append(("piggen", kwargs))
        return sentinel_pg

    monkeypatch.setattr(ablang2_mod.AbLang2Policy, "from_release", staticmethod(spy_ablang2))
    monkeypatch.setattr(piggen_mod.PIgGenPolicy, "from_pretrained_dir", staticmethod(spy_piggen))

    got_ab = registry.build_policy("ablang2", weights_root="/local/ablang2", package_root="/local/pkg", device="cpu")
    got_pg = registry.build_policy("piggen", weights_dir="/local/piggen", device="cpu", max_positions=256)

    assert got_ab is sentinel_ab
    assert got_pg is sentinel_pg
    assert seen == [
        ("ablang2", {"weights_root": "/local/ablang2", "package_root": "/local/pkg", "device": "cpu"}),
        ("piggen", {"weights_dir": "/local/piggen", "device": "cpu", "max_positions": 256}),
    ]


def test_backbone_spec_validation_and_non_string_lookup():
    with pytest.raises(KeyError):
        registry.get_backbone_spec(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="buildable"):
        registry.BackboneSpec(
            name="bad", family="masked_lm", default_scoring_mode=ScoringMode.MASKED_PLL.value,
            buildable=True, factory=None, required_arguments=(), summary="bad",
        )
    with pytest.raises(ValueError, match="family"):
        registry.BackboneSpec(
            name="bad", family="not_a_family", default_scoring_mode=ScoringMode.MASKED_PLL.value,
            buildable=False, factory=None, required_arguments=(), summary="bad",
        )
