"""Check publication and cleanup contracts for the shared text, JSON, and array writers."""

import hashlib
import os

import numpy as np
import pytest

from smallAntibodyGen.experiments import her2_support_paths as paths


def test_published_formats_stay_compatible(tmp_path):
    digest = paths.write_text(tmp_path / "notes.txt", "x\ny\n")
    assert (tmp_path / "notes.txt").read_bytes() == b"x\ny\n"
    assert digest == hashlib.sha256(b"x\ny\n").hexdigest()

    paths.write_json(tmp_path / "value.json", {"b": 2, "a": 1})
    assert (tmp_path / "value.json").read_bytes() == b'{\n  "a": 1,\n  "b": 2\n}\n'

    paths.write_arrays(tmp_path / "values.npz", {"v": np.array([3, -1, 8])})
    with np.load(tmp_path / "values.npz", allow_pickle=False) as stored:
        assert stored.files == ["v"]
        assert stored["v"].tolist() == [3, -1, 8]


def test_concurrent_writes_get_distinct_temporaries_next_to_destination(tmp_path):
    destination = tmp_path / "value.json"
    temporaries = []
    try:
        for _ in range(2):
            temporaries.append(paths.exclusive_temporary(destination))
        first, second = [path for _, path in temporaries]
        assert first != second
        assert all(path.parent == tmp_path and path.is_file() for path in [first, second])
    finally:
        for descriptor, path in temporaries:
            os.close(descriptor)
            path.unlink()


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_interrupted_serialization_preserves_the_previous_publication(tmp_path, failure):
    destination = tmp_path / "result.json"
    committed = b'{"complete": true}\n'
    destination.write_bytes(committed)
    with pytest.raises(failure, match="interrupted"):
        with paths.atomic_open(destination, "wb") as stream:
            stream.write(b'{"incomplete":')
            stream.flush()
            assert destination.read_bytes() == committed
            raise failure("interrupted")
    assert destination.read_bytes() == committed
    assert list(tmp_path.iterdir()) == [destination]


def test_failed_stream_open_releases_descriptor_and_temporary(tmp_path, monkeypatch):
    attempted = []

    def refuse_stream(descriptor, *args, **kwargs):
        attempted.append(descriptor)
        raise OSError("stream unavailable")

    monkeypatch.setattr(os, "fdopen", refuse_stream)
    with pytest.raises(OSError, match="stream unavailable"):
        paths.write_text(tmp_path / "value.txt", "hello\n")
    assert len(attempted) == 1
    with pytest.raises(OSError):
        os.fstat(attempted[0])
    assert list(tmp_path.iterdir()) == []
