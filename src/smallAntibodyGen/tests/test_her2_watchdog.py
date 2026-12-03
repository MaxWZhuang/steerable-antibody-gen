"""The watchdog must page for faults, digest declared outcomes, and never lose one."""
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts/her2_watchdog.py"
spec = importlib.util.spec_from_file_location("her2_watchdog", SCRIPT)
watchdog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watchdog)


class Recorder:
    """A transport that records, and can be told to fail."""

    def __init__(self, working=True):
        self.working, self.sent, self.attempts = working, [], 0

    def send(self, event):
        self.attempts += 1
        if not self.working:
            return False, "synthetic transport failure"
        self.sent.append(event)
        return True, None


class Raising:
    """A transport that breaks its contract and raises an ordinary exception."""

    def send(self, event):
        raise RuntimeError("socket on fire")


class Interrupting:
    """A transport cut off mid-send; records what was already on disk when it was called."""

    def __init__(self, state_path):
        self.state_path, self.on_disk = state_path, None

    def send(self, event):
        self.on_disk = json.loads(self.state_path.read_text(encoding="utf-8"))
        raise KeyboardInterrupt


def snapshot(**overrides):
    base = {"status": "running", "recorded_status": "running", "heartbeat_age_seconds": 2,
            "counts": {}, "total_runs": 2, "runs": [], "stages": [], "error": None}
    base.update(overrides)
    return base


def run(run_id="stage1/dpo_beta0p1_seed1", status="running", **overrides):
    base = {"id": run_id, "status": status, "updates": 51, "training_gpu_seconds": 76.0,
            "idle_seconds": 4.0, "gate": None, "failure": None, "artifact_errors": [],
            "stop_reason": None, "budgets_reached": []}
    base.update(overrides)
    return base


@pytest.fixture
def dog(tmp_path):
    recorder = Recorder()
    made = watchdog.Watchdog(tmp_path, transports=[recorder], digest_seconds=1e9)
    made.recorder = recorder
    return made


# ---------------------------------------------------------------------------
# what fires, and what only gets collected
# ---------------------------------------------------------------------------

def test_a_stalled_trajectory_pages_and_a_gate_stop_does_not(dog):
    """A gate stop is the protocol working. Paging thirty times for it trains you to ignore it."""
    events = dog.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900),
                                     run("b", "stopped", stop_reason="likelihood_breach")]))
    severity = {e["key"]: e["severity"] for e in events}
    assert severity["stalled:a"] == watchdog.URGENT
    assert severity["stopped:b"] == watchdog.DIGEST
    assert [e["key"] for e in dog.recorder.sent] == ["stalled:a"]
    assert [e["key"] for e in dog.state["digest"]] == ["stopped:b"]


def test_an_artifact_failure_pages_even_though_its_gate_check_passed(dog):
    """A save that failed at a passing check is invisible in the trajectory's status."""
    events = dog.tick(snapshot(runs=[run("a", "running", artifact_errors=[
        {"check": 12, "save_failed": "OSError: disk full",
         "consequence": "no rolling last-passing bytes were written"}])]))
    fired = [e for e in events if e["severity"] == watchdog.URGENT]
    assert [e["key"] for e in fired] == ["artifact:a:12"]
    assert "disk full" in fired[0]["body"]


def test_a_failed_trajectory_is_named_as_not_a_gate_stop(dog):
    events = dog.tick(snapshot(runs=[run("a", "failed", failure={
        "type": "OSError", "message": "no space left on device"})]))
    body = next(e["body"] for e in events if e["key"] == "failed:a")
    assert "OSError" in body and "not a gate stop" in body


def test_the_status_file_vanishing_only_alarms_once_the_campaign_has_been_seen_running(dog):
    """Starting the watchdog before the campaign must be quiet."""
    assert dog.tick(snapshot(status="unknown", recorded_status=None)) == []
    dog.tick(snapshot())                                        # now it has been seen running
    events = dog.tick(snapshot(status="unknown", recorded_status=None))
    assert [e["key"] for e in events] == ["campaign_status_missing"]


# ---------------------------------------------------------------------------
# edge triggering
# ---------------------------------------------------------------------------

def test_a_standing_condition_fires_once_not_once_per_poll(dog):
    state = snapshot(runs=[run("a", "stalled", idle_seconds=900)])
    assert len(dog.tick(state)) == 1
    assert dog.tick(state) == []
    assert dog.tick(state) == []
    assert len(dog.recorder.sent) == 1


def test_a_recovered_stall_clears_and_can_alarm_again(dog):
    """A second stall is a second thing worth being told about."""
    stalled = snapshot(runs=[run("a", "stalled", idle_seconds=900)])
    healthy = snapshot(runs=[run("a", "running")])
    dog.tick(stalled)
    resolved = dog.tick(healthy)
    assert [(e["key"], e["transition"]) for e in resolved] == [("stalled:a", "resolved")]
    assert resolved[0]["severity"] == watchdog.URGENT       # stand-down matches the alarm
    again = dog.tick(stalled)
    assert [(e["key"], e["transition"]) for e in again] == [("stalled:a", "raised")]


def test_a_terminal_condition_never_re_arms(dog):
    """A failed trajectory does not un-fail, so it must not re-alert for the rest of the run."""
    dog.tick(snapshot(runs=[run("a", "failed")]))
    assert dog.tick(snapshot(runs=[])) == []
    assert dog.tick(snapshot(runs=[run("a", "failed")])) == []


# ---------------------------------------------------------------------------
# durable delivery
# ---------------------------------------------------------------------------

def test_a_failing_transport_keeps_the_event_pending_and_retries(tmp_path):
    recorder = Recorder(working=False)
    dog = watchdog.Watchdog(tmp_path, transports=[recorder], digest_seconds=1e9)
    dog.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900)]))
    assert [e["key"] for e in dog.state["pending"]] == ["stalled:a"]
    assert dog.state["pending"][0]["attempts"] == 1
    dog.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900)]))
    assert dog.state["pending"][0]["attempts"] == 2         # retried, not re-raised
    recorder.working = True
    dog.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900)]))
    assert dog.state["pending"] == []
    assert [e["key"] for e in recorder.sent] == ["stalled:a"]


def test_the_journal_is_written_even_when_every_transport_is_down(tmp_path):
    """The local record of a condition must not depend on a network."""
    dog = watchdog.Watchdog(tmp_path, transports=[Recorder(working=False)], digest_seconds=1e9)
    dog.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900)]))
    lines = [json.loads(l) for l in (tmp_path / "watchdog.jsonl").read_text().splitlines()]
    assert [l["key"] for l in lines] == ["stalled:a"]


@pytest.mark.parametrize("transport, error", [
    (lambda: Recorder(working=False), "synthetic transport failure"),
    (Raising, "RuntimeError: socket on fire")])
def test_an_unreachable_transport_is_abandoned_rather_than_queued_forever(tmp_path, transport, error):
    """A transport that returns failure and one that raises are the same failed attempt."""
    dog = watchdog.Watchdog(tmp_path, transports=[transport()],
                            digest_seconds=1e9, max_attempts=3)
    for _ in range(4):
        dog.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900)]))
    assert dog.state["pending"] == []
    assert [e["key"] for e in dog.state["abandoned"]] == ["stalled:a"]
    assert dog.state["abandoned"][0]["attempts"] == 3
    assert error in dog.state["abandoned"][0]["last_errors"][0]
    kinds = [json.loads(l)["transition"]
             for l in (tmp_path / "watchdog.jsonl").read_text().splitlines()]
    assert kinds == ["raised", "abandoned"]                 # kept in the journal either way


@pytest.mark.parametrize("kind", ["urgent", "digest"])
def test_an_interrupted_send_is_pending_on_disk_and_retried_after_a_restart(tmp_path, kind):
    """Saved before any transport runs, so a kill mid-send re-sends the same event (at-least-once)."""
    stalled = snapshot(runs=[run("a", "stalled", idle_seconds=900)])
    stopped = snapshot(runs=[run("b", "stopped", stop_reason="likelihood_breach")])
    if kind == "urgent":
        first_poll, force, restart_poll, key = stalled, False, snapshot(runs=[run("a", "running")]), "stalled:a"
    else:
        first_poll, force, restart_poll, key = stopped, True, stopped, "digest"
    state_file = tmp_path / "watchdog_state.json"
    cut = Interrupting(state_file)
    first = watchdog.Watchdog(tmp_path, transports=[cut], digest_seconds=1e9)
    with pytest.raises(KeyboardInterrupt):                  # never swallowed as a failed send
        first.tick(first_poll, force_digest=force)
    stored = json.loads(state_file.read_text(encoding="utf-8"))
    assert cut.on_disk == stored                            # already durable when the send began
    assert [e["key"] for e in stored["pending"]] == [key]
    assert stored["pending"][0]["attempts"] == 0            # an interrupted attempt is not counted
    assert stored["digest"] == [] and stored["active"]      # the rest of the state was saved too
    original = stored["pending"][0]

    recorder = Recorder()
    second = watchdog.Watchdog(tmp_path, transports=[recorder], digest_seconds=1e9)
    second.tick(restart_poll)
    retried = [e for e in recorder.sent if e["sequence"] == original["sequence"]]
    assert len(retried) == 1
    assert (retried[0]["title"], retried[0]["body"]) == (original["title"], original["body"])
    assert retried[0]["attempts"] == 1
    assert second.state["pending"] == []
    if kind == "urgent":                                    # the recovery is raised alongside it
        assert [e["transition"] for e in recorder.sent] == ["raised", "resolved"]


def test_a_failed_save_before_the_send_sends_nothing(tmp_path, monkeypatch):
    recorder = Recorder()
    dog = watchdog.Watchdog(tmp_path, transports=[recorder], digest_seconds=1e9)

    def disk_full(path, value):
        raise OSError("disk full")

    monkeypatch.setattr(watchdog, "save_json", disk_full)
    with pytest.raises(OSError):
        dog.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900)]))
    assert recorder.attempts == 0 and recorder.sent == []


def test_state_survives_a_restart_without_re_alerting_or_losing_the_outbox(tmp_path):
    first = watchdog.Watchdog(tmp_path, transports=[Recorder(working=False)], digest_seconds=1e9)
    first.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900),
                              run("b", "stopped")]))
    recorder = Recorder()
    second = watchdog.Watchdog(tmp_path, transports=[recorder], digest_seconds=1e9)
    assert "stalled:a" in second.state["active"]            # not re-raised
    assert [e["key"] for e in second.state["pending"]] == ["stalled:a"]
    assert [e["key"] for e in second.state["digest"]] == ["stopped:b"]
    events = second.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900),
                                        run("b", "stopped")]))
    assert events == []                                     # nothing new
    assert [e["key"] for e in recorder.sent] == ["stalled:a"]   # the outbox drained


def test_a_corrupt_state_file_restarts_clean_instead_of_crashing(tmp_path):
    (tmp_path / "watchdog_state.json").write_text("{not json", encoding="utf-8")
    dog = watchdog.Watchdog(tmp_path, transports=[Recorder()])
    assert dog.state["active"] == {} and dog.state["pending"] == []


# ---------------------------------------------------------------------------
# the digest
# ---------------------------------------------------------------------------

def test_declared_outcomes_arrive_as_one_message_not_thirty(tmp_path):
    """The recorded campaign produced 30 gate stops. That is one message, not thirty."""
    recorder = Recorder()
    dog = watchdog.Watchdog(tmp_path, transports=[recorder], digest_seconds=1e9, digest_max=100)
    runs = [run(f"r{i}", "stopped", stop_reason="likelihood_breach") for i in range(30)]
    dog.tick(snapshot(runs=runs))
    assert recorder.sent == []                              # nothing urgent, nothing sent yet
    dog.tick(snapshot(runs=runs), force_digest=True)
    assert len(recorder.sent) == 1
    summary = recorder.sent[0]
    assert summary["key"] == "digest" and "30 events" in summary["title"]
    assert "30 x stopped" in summary["body"]
    assert dog.state["digest"] == [] and dog.state["digest_opened_at"] is None


def test_the_digest_goes_early_once_enough_has_queued(tmp_path):
    recorder = Recorder()
    dog = watchdog.Watchdog(tmp_path, transports=[recorder], digest_seconds=1e9, digest_max=3)
    dog.tick(snapshot(runs=[run(f"r{i}", "stopped") for i in range(3)]))
    assert len(recorder.sent) == 1 and "3 events" in recorder.sent[0]["title"]


RUN_KEY = "completed:stage1/dpo_beta0p1_seed1"


def write_campaign(root, campaign_status):
    """A real, minimal campaign on disk in the layout the dashboard reads (test_her2_dashboard.py).

    Its one trajectory is completed whatever the campaign says, so the only thing that differs
    between campaigns is whether the supervisor has declared the whole campaign finished.
    """
    output, control = root / "campaign", root / "control"
    arm = {"stage": 1, "arm_id": "dpo_beta0p1", "objective": "dpo",
           "coefficients": {"beta": .1}, "reused_from_stage": None}
    documents = {
        output / "plan.json": {"arms": [arm], "seeds": [1], "budgets_gpu_seconds": [180]},
        output / "stage1/dpo_beta0p1_seed1/trajectory.json": {
            "status": "completed", "updates": 51, "cost": {"training_gpu_seconds": 80.1},
            "budgets": {}},
        control / "campaign_status.json": {
            "status": campaign_status, "active_phase": "stage1_continue",
            "updated_at": datetime.now(timezone.utc).isoformat()},
    }
    for path, value in documents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    return output, control


def tree_bytes(*roots):
    """Every directory and every file's bytes under the roots, to prove nothing was written."""
    return {str(path): None if path.is_dir() else path.read_bytes()
            for root in roots for path in sorted(root.rglob("*"))}


@pytest.mark.parametrize("campaign_status, once, queued, flushed", [
    ("completed", False, ["campaign_completed", RUN_KEY], True),    # terminal flushes by itself
    ("running", False, [RUN_KEY], False),                           # a live campaign keeps queueing
    ("running", True, [RUN_KEY], True),                             # --once is the other trigger
])
def test_main_flushes_the_digest_for_a_terminal_campaign_or_once_and_writes_nothing_it_reads(
        tmp_path, monkeypatch, campaign_status, once, queued, flushed):
    output, control = write_campaign(tmp_path, campaign_status)
    state_dir = tmp_path / "state"
    recorder, sleeps = Recorder(), []

    def interrupt(seconds):
        sleeps.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setattr(watchdog, "build_transports", lambda args: [recorder])
    monkeypatch.setattr(watchdog, "time", SimpleNamespace(sleep=interrupt))
    before = tree_bytes(output, control)
    argv = ["--output", str(output), "--control", str(control), "--state-dir", str(state_dir)]
    assert watchdog.main(argv + (["--once"] if once else [])) == 0

    # --once ends the loop before it waits; otherwise one poll ran and the wait was interrupted.
    assert sleeps == ([] if once else [30.0])
    state = json.loads((state_dir / "watchdog_state.json").read_text(encoding="utf-8"))
    journal = [json.loads(line)["key"]
               for line in (state_dir / "watchdog.jsonl").read_text(encoding="utf-8").splitlines()]
    if flushed:
        assert [e["key"] for e in recorder.sent] == ["digest"]
        assert f"{len(queued)} events" in recorder.sent[0]["title"]
        assert "Completed: stage1/dpo_beta0p1_seed1" in recorder.sent[0]["body"]
        assert state["digest"] == [] and state["digest_opened_at"] is None
        assert state["last_digest_at"] is not None
        assert journal == queued + ["digest"]
    else:
        assert recorder.sent == [] and recorder.attempts == 0
        assert [e["key"] for e in state["digest"]] == queued
        assert state["digest_opened_at"] is not None and state["last_digest_at"] is None
        assert journal == queued
    assert state["pending"] == []

    # Read only: its own three files in its own directory, and not one byte changed in the inputs.
    assert sorted(p.name for p in state_dir.iterdir()) == [
        "watchdog.jsonl", "watchdog_heartbeat.json", "watchdog_state.json"]
    assert tree_bytes(output, control) == before


# ---------------------------------------------------------------------------
# transports and the heartbeat
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt,expected", [
    ("text", b"Title\nbody"),
    ("slack", b'{"text": "Title\\nbody"}'),
    ("discord", b'{"content": "Title\\nbody"}')])
def test_webhook_bodies_match_each_service_convention(fmt, expected):
    body, _ = watchdog.webhook_body({"title": "Title", "body": "body", "severity": "urgent"}, fmt)
    assert body == expected


def test_the_watchdog_records_its_own_liveness(dog):
    dog.tick(snapshot(runs=[run("a", "stalled", idle_seconds=900)]))
    beat = json.loads((dog.directory / "watchdog_heartbeat.json").read_text())
    assert beat["active_conditions"] == ["stalled:a"]
    assert beat["pid"] == os.getpid() and beat["updated_at"]


def test_an_unknown_flight_state_pages_as_a_reader_error_and_is_never_a_vanished_writer():
    # An unsupported or inaccessible lock makes the dashboard's flight state "unknown". The watchdog must
    # carry that uncertainty forward: it is a reader problem, not proof the writer is absent or alive.
    snapshot = {"state": "unknown", "errors": "", "production": {}, "complete": False}
    found = watchdog.flight_conditions(snapshot, seen_running=True)
    assert "flight_reader_error" in found and "flight_writer_absent" not in found
    assert found["flight_reader_error"][1] == "Next-flight state could not be read"
    assert not any(key.startswith("flight_quiet") for key in found)           # no "writer holds the lock" claim
