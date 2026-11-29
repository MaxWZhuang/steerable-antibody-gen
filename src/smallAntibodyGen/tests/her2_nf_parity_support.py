"""Synthetic saved evidence for the real parity service and preflight gate."""
import json
from types import SimpleNamespace

from her2_nf_support import TinyPolicy, tiny_cores
from smallAntibodyGen.experiments import her2_nf_services as services
from smallAntibodyGen.experiments import her2_support_paths as paths


def write_journal(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")


def make_parity_runtime(tmp_path):
    runtime = services.FlightServices.__new__(services.FlightServices)
    runtime.config = {
        "reuse_parity": {"updates": 3, "seed": 1, "tau": .1,
                         "task_loss_atol": 1e-5, "task_loss_rtol": 1e-6},
        "inference": {"score_batch_size": 2}}
    historical = tmp_path / "synthetic-history"
    runtime.historical_root = lambda: historical
    index, policy = tiny_cores(4, seed=1), TinyPolicy(seed=7)
    runtime.validation_pairs = lambda: {"chosen_index": index}
    expected = services.preferences.score_sequences(policy, index, batch_size=2, progress_every=0)
    losses, calls = [1., 2., 3.], []

    def continuation(**kwargs):
        calls.append(kwargs)
        return {"task_losses": losses[:], "policy": policy, "stream_source": "saved",
                "reference_source": "saved", "replay_source": "saved"}

    runtime._continuation = continuation
    files = []
    records = [{"record_kind": "update", "update": i + 1, "task_loss": value}
               for i, value in enumerate(losses)]
    for arm in runtime.PARITY_ARMS:
        trajectory = arm["trajectory"].format(seed=1)
        journal = historical / trajectory / "updates.jsonl"
        monitor = historical / trajectory / "monitor_scores" / "check_00001_update3.npz"
        write_journal(journal, records)
        paths.write_arrays(monitor, {"chosen": expected})
        files.append(SimpleNamespace(trajectory=trajectory, journal=journal, monitor=monitor))
    return SimpleNamespace(runtime=runtime, policy=policy, index=index, expected=expected,
                           losses=losses, calls=calls, files=files, records=records)
