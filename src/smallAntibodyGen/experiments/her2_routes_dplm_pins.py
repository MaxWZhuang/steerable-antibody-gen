"""Pinned DPLM weights, configs and vocabulary: verify, record, and (only on request) fetch.

Torch-free on purpose, so the acquisition manifest, the verify command and the tests can
run without importing a model. Nothing in this module runs as a side effect of building a
model: :func:`verify_variant_files` only reads, :func:`build_manifest` only describes
files that are already on disk, and :func:`fetch_variant` is a separate, explicit call
that needs a destination root and never overwrites a file.

What is pinned, and where it came from
--------------------------------------
``configs/experiments/dplm_pins.json`` carries, per variant, the Hugging Face repository,
the **commit** the bytes were read at, and for each file its size plus at least one
digest:

* ``pytorch_model.bin`` -- the LFS ``sha256`` the hub API reports;
* ``config.json`` -- the sha256 of the pinned bytes and the hub's git blob id;
* ``vocab.txt`` -- the git blob id (the two variants list the SAME blob id, which is how
  "same bytes" is established) and, where recorded, its sha256.

A digest of ``null`` is refused: it exists in this module only as a guard against a
corrupted pins file, never as a state a production run may proceed in.

The weights ship as a pickle-only ``pytorch_model.bin`` (no safetensors), so the loader
in ``models/dplm_policy.py`` reads them with ``torch.load(weights_only=True)`` after the
digest below has matched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from . import her2_support_paths as paths
from .her2_runtime import require

PINS_SCHEMA = "her2-routes-dplm-pins/1"
MANIFEST_SCHEMA = "her2-routes-acquisition/dplm-1"
FILES = ("config.json", "vocab.txt", "pytorch_model.bin")
DIGEST_KEYS = ("sha256", "git_blob_sha1")


def load_pins(path):
    """Read and shape-check the pins file. Returns the document."""
    path = Path(path)
    require(path.is_file(), f"The DPLM pins file {path} is missing")
    document = json.loads(path.read_text(encoding="utf-8"))
    return validate_pins(document, label=str(path))


def validate_pins(document, *, label="pins"):
    require(isinstance(document, dict) and document.get("schema") == PINS_SCHEMA,
            f"{label} is not a {PINS_SCHEMA} document")
    variants = document.get("variants")
    require(isinstance(variants, dict) and variants, f"{label} declares no variants")
    for name, entry in variants.items():
        _validate_entry(entry, f"{label}: variant {name!r}")
    return document


def _validate_entry(entry, label):
    require(isinstance(entry, dict), f"{label} must be an object")
    for key in ("repo", "revision", "logical_dir", "files", "architecture"):
        require(key in entry, f"{label} is missing {key!r}")
    paths.require_logical_name(entry["logical_dir"])
    require(isinstance(entry["revision"], str) and re.fullmatch("[0-9a-f]{40}", entry["revision"]),
            f"{label} revision {entry['revision']!r} is not a full commit id")
    require(isinstance(entry["files"], dict) and set(entry["files"]) == set(FILES),
            f"{label} must pin exactly {FILES}")
    for name, block in entry["files"].items():
        require(isinstance(block, dict) and type(block.get("bytes")) is int and block["bytes"] > 0,
                f"{label}/{name} has no positive integer byte size")
        require(any(block.get(key) for key in DIGEST_KEYS), f"{label}/{name} pins no digest")
        for key, length in (("sha256", 64), ("git_blob_sha1", 40)):
            if key in block:
                require(isinstance(block[key], str) and re.fullmatch(f"[0-9a-f]{{{length}}}", block[key]),
                        f"{label}/{name}.{key} must be a {length}-character lowercase hex digest")


def _variant_directory(root, entry):
    root = Path(root).resolve()
    directory = paths.resolve_under(root, entry["logical_dir"]).resolve()
    require(directory.is_relative_to(root), "Variant directory resolves outside the artifact root")
    return directory


def pins_digest(document):
    """The digest of the pins document. Folded into the training identity."""
    return paths.digest_document(document)


def variant_entry(document, variant):
    variants = document["variants"]
    require(variant in variants,
            f"Unknown DPLM variant {variant!r}; the pins file declares {sorted(variants)}")
    return variants[variant]


def git_blob_sha1(path):
    """The git blob id of a file: ``sha1('blob <size>\\0' + bytes)``."""
    path = Path(path)
    digest = hashlib.sha1()
    digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_file(directory, name, block):
    """Report the bytes read on this verification. Retain SHA-256 for the manifest."""
    target = directory / name
    row = {"file": name, "path": str(target), "expected_bytes": block["bytes"], "present": False}
    path = target.resolve()
    if not path.is_relative_to(directory):
        return row, [f"{name}: outside the variant directory"]
    if not path.is_file():
        return row, [f"{name}: absent under {directory}"]
    row["present"] = True
    size = path.stat().st_size
    row["observed_bytes"] = size
    if size != block["bytes"]:
        return row, [f"{name}: {size} bytes, pinned {block['bytes']}"]
    digest = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode("ascii")) if "git_blob_sha1" in block else None
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(1 << 20), b""):
            digest.update(piece)
            if blob is not None:
                blob.update(piece)
    observed = {"sha256": digest.hexdigest()}
    if blob is not None:
        observed["git_blob_sha1"] = blob.hexdigest()
    row["observed"] = observed
    problems = [f"{name}: {kind} {observed[kind]}, pinned {block[kind]}"
                for kind in DIGEST_KEYS if kind in block and observed[kind] != block[kind]]
    return row, problems


def verification_report(directory, entry):
    """Compare the files under ``directory`` with the pins. Invalid pins are reported.

    ``ok`` is true only when every pinned file is present, has the pinned size and matches
    every digest the pin declares. Each file row carries the observed digests, so a pin
    that has to be corrected is one command away.
    """
    directory = Path(directory).resolve()
    rows, problems = [], []
    report = {"directory": str(directory), "revision": None, "repo": None,
              "files": rows, "problems": problems, "ok": False}
    try:
        _validate_entry(entry, "variant")
    except ValueError as exc:
        problems.append(str(exc))
        return report
    report.update(revision=entry["revision"], repo=entry["repo"])
    for name in FILES:
        row, issues = _inspect_file(directory, name, entry["files"][name])
        problems.extend(issues)
        rows.append(row)
    report["ok"] = not problems
    return report


def verify_variant_files(directory, entry):
    """Like :func:`verification_report` but refusing. Used by the loader."""
    report = verification_report(directory, entry)
    require(report["ok"],
            f"DPLM files under {directory} do not match the pins: {report['problems']}. "
            "Nothing is downloaded or repaired here; "
            "see docs/DPLM-usage.md for the acquisition command.")
    return report


def build_manifest(artifact_root, document, variants, *, retrieved_utc=None):
    """An acquisition manifest for the DPLM files that are on disk and match the pins.

    The shape is the one ``her2_routes_spec.read_all_manifests`` already merges:
    ``files`` entries with a logical ``path``, ``sha256`` and ``bytes``. Every file's
    sha256 is computed from the disk bytes (a file whose pin is a git blob id only is
    hashed too), so the freeze compares the same kind of digest for every file.
    """
    root = Path(artifact_root)
    validate_pins(document)
    files, pins_block = [], {}
    for variant in variants:
        entry = variant_entry(document, variant)
        directory = _variant_directory(root, entry)
        report = verify_variant_files(directory, entry)
        for row in report["files"]:
            files.append({"path": f"{entry['logical_dir']}/{row['file']}",
                          "sha256": row["observed"]["sha256"],
                          "bytes": row["observed_bytes"],
                          "repo": entry["repo"], "revision": entry["revision"]})
        pins_block[variant] = {"repo": entry["repo"], "revision": entry["revision"]}
    require(files, "No DPLM variant was named, so there is nothing to describe")
    return {"schema": MANIFEST_SCHEMA, "files": sorted(files, key=lambda row: row["path"]),
            "extracted_weights": [], "pins": pins_block,
            "pins_file_sha256": pins_digest(document),
            "retrieved_utc": retrieved_utc or paths.utc_now(), "outcomes_opened": False,
            "failures": [],
            "note": ("describes files already on disk that matched dplm_pins.json. The bytes were "
                     "placed by an explicit acquisition step; this manifest does not download.")}


def fetch_url(entry, name):
    return f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{name}"


def fetch_variant(destination_root, entry, *, opener=None, chunk=1 << 20):
    """Download one variant's three files into ``destination_root / logical_dir``.

    Explicit and never implicit: the caller names the destination, an existing file is
    never overwritten, each file is streamed to a ``.part`` name and renamed only after
    its size and digests match the pin, and a mismatch deletes the partial and raises.
    A partial set can be resumed after its existing files are reverified.
    A complete destination still refuses a new acquisition.
    ``opener`` is injectable so the tests exercise this without a network.
    """
    import urllib.request
    opener = opener or urllib.request.urlopen
    _validate_entry(entry, "variant")
    require(type(chunk) is int and chunk > 0, "chunk must be a positive integer")
    directory = _variant_directory(destination_root, entry)
    directory.mkdir(parents=True, exist_ok=True)
    existing = {name for name in FILES if (directory / name).exists()}
    require(len(existing) < len(FILES),
            f"{directory} already exists with all variant files. Verify the completed download.")
    verified = {}
    for name in sorted(existing):
        row, issues = _inspect_file(directory, name, entry["files"][name])
        require(not issues, f"Existing {name} cannot be reused: {issues}")
        verified[name] = {"file": name, "path": row["path"], "bytes": row["observed_bytes"],
                          **row["observed"]}
    done = []
    for name in FILES:
        if name in verified:
            done.append(verified[name])
            continue
        block = entry["files"][name]
        target = directory / name
        require(not target.exists(),
                f"{target} already exists. A fetch never overwrites; verify it with "
                "scripts/her2_routes_verify_dplm.py or remove it deliberately.")
        sha256, sha1 = hashlib.sha256(), hashlib.sha1()
        size = 0
        # The git header precedes the bytes. Accept its digest only after verifying the
        # observed length equals this header, avoiding a second pass over a large file.
        sha1.update(f"blob {block['bytes']}\0".encode("ascii"))
        with opener(fetch_url(entry, name)) as response:
            stream = tempfile.NamedTemporaryFile(dir=directory, prefix=name + ".",
                                                  suffix=".part", delete=False)
            partial = Path(stream.name)
            try:
                with stream:
                    for piece in iter(lambda: response.read(chunk), b""):
                        size += len(piece)
                        require(size <= block["bytes"], f"{name} exceeds its pinned byte size")
                        stream.write(piece)
                        sha256.update(piece)
                        sha1.update(piece)
                require(size == block["bytes"], f"{name}: {size} bytes, pinned {block['bytes']}")
                observed = {"sha256": sha256.hexdigest(), "git_blob_sha1": sha1.hexdigest()}
                for kind in DIGEST_KEYS:
                    if kind in block:
                        require(observed[kind] == block[kind], f"{name}: wrong {kind} digest")
                # Publish a verified file without replacing an existing concurrent download.
                if os.name == "nt":
                    partial.rename(target)
                else:
                    os.link(partial, target)
            finally:
                partial.unlink(missing_ok=True)
        done.append({"file": name, "path": str(target), "bytes": size, **observed})
    return {"repo": entry["repo"], "revision": entry["revision"], "files": done}
