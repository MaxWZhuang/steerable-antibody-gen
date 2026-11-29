"""Bounded-memory, verified publication for this flight's checkpoints."""
from __future__ import annotations

import gc
import hashlib
import os
import tempfile
import traceback
from pathlib import Path

from .her2_runtime import require


POLICY_SCHEMA = "her2-core-policy/1"


def feed_tensor(digest, tensor, *, chunk_elements=262144):
    """Feed the historical contiguous byte order without a full tensor byte copy."""
    import torch
    # Preserve existing digest identities. bf16 had no historical digest and
    # needs a tag to distinguish its bit patterns from pre-existing fp16 bytes.
    if tensor.dtype == torch.bfloat16:
        digest.update(b"\0torch.bfloat16\0")
    flat = tensor.detach().contiguous().view(-1)
    for piece in flat.split(chunk_elements):
        array = piece.cpu().view(torch.uint8).numpy()
        digest.update(memoryview(array).cast("B"))


def state_dict_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(str(name).encode())
        feed_tensor(digest, tensor)
    return digest.hexdigest()


def state_digest(model):
    return state_dict_digest(model.state_dict())


def load_cpu(path, *, weights_only=False):
    import torch
    # Checkpoints use PyTorch's zip format. Mapping avoids an additional complete
    # model + Adam moments allocation while verifying bytes already on disk.
    return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=True)


def atomic_torch_save(payload, target, *, verify, replace=True):
    import torch
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".",
                                     suffix=".tmp", delete=False) as staging:
        temporary = Path(staging.name)
    restored = None
    try:
        torch.save(payload, temporary)
        restored = load_cpu(temporary)
        verify(restored)
        del restored
        restored = None
        gc.collect()  # Release Windows mappings before rename, including cycles.
        if replace:
            os.replace(temporary, target)
        elif os.name == "nt":
            # Windows rename atomically fails if a competing publication won.
            os.rename(temporary, target)
        else:
            # POSIX rename replaces the destination. A hard link is an atomic
            # no-clobber publication of the already verified same-volume inode.
            os.link(temporary, target)
    except BaseException as error:
        # A failed verifier's traceback can retain its mmap-backed tensor even
        # after this frame releases 'restored'. Windows cannot unlink that file
        # until the verifier's locals have been released.
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        del restored
        if temporary.is_file():
            gc.collect()
            temporary.unlink()


def save_checkpoint(path, policy, document, *, replace=False):
    require(not {"schema_version", "state", "state_sha256"}.intersection(document),
            "Checkpoint metadata overrides a reserved field")
    digest = state_digest(policy.model)
    tensors = policy.model.state_dict()
    payload = {"schema_version": POLICY_SCHEMA, "state": tensors,
               "state_sha256": digest, **document}

    def verify(restored):
        require(restored.get("schema_version") == POLICY_SCHEMA,
                "Checkpoint schema changed during publication")
        require(restored.get("state_sha256") == digest
                and state_dict_digest(restored["state"]) == digest,
                "Checkpoint tensors do not reproduce their recorded digest")
        require(set(restored["state"]) == set(tensors), "Checkpoint parameter set changed")
        for key, value in tensors.items():
            actual = restored["state"][key]
            require(actual.dtype == value.dtype and actual.shape == value.shape,
                    f"Checkpoint tensor contract changed: {key}")
        require(all(restored.get(key) == value for key, value in document.items()),
                "Checkpoint identity or metadata changed")

    target = Path(path)
    def verify_existing():
        restored = load_cpu(target, weights_only=True)
        try:
            verify(restored)
        finally:
            del restored

    if target.is_file() and not replace:
        verify_existing()
    else:
        try:
            atomic_torch_save(payload, target, verify=verify, replace=replace)
        except FileExistsError:
            if replace:
                raise
            verify_existing()
    return digest


def collect_unused():
    """Release exception cycles before starting the next independent model."""
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
