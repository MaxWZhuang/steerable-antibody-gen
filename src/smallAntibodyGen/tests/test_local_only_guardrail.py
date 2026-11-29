"""
Tests for `scripts/check_local_only_files.py`.

The guardrail used to live only in `.git/hooks/pre-commit`, which git does not
version and `git clone` does not copy -- so it protected exactly one working
copy and nothing verified it. These tests are the point of moving it into a
script: the policy is now executable and checkable from a fresh clone.

The most important case is the last one: the repository's own HEAD must be clean
under this policy. That turns the rule from a description into a standing check.
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def guard(project_root: Path):
    script = project_root.parents[1] / "scripts" / "check_local_only_files.py"
    spec = importlib.util.spec_from_file_location("check_local_only_files", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "path",
    [
        "docs/ARCHITECTURE.md",
        "docs/BUGLOG.md",
        "docs/PLAN-steering-prerequisites.md",
        "docs/research/whatever.md",
        "CLAUDE.md",
        "AGENTS.md",
        "nested/AGENTS.md",
        ".claude/settings.local.json",
        ".claude-codex-loop/runs/review.json",
        ".venv/pyvenv.cfg",
        ".env",
        "nested/.env",
        "models/model.safetensors",
        "models/pytorch_model.bin",
        "outputs/J02-and-Ruling4-corpus-evidence.md",
        "outputs/gpu-memory-probe.json",
        "checkpoints/mlm_3m_unpaired_v5/best.pt",
        "data/raw/asd-antibody-antigen/part-00000.parquet",
        "data/processed/antibody_antigen/antibody_antigen.jsonl.gz",
        "wandb/run-123/logs",
        "logs/train.log",
        "something.tmp",
    ],
)
def test_local_only_paths_are_blocked(guard, path):
    assert guard.classify(path) is not None, f"{path} should be local-only"


def test_the_three_internal_docs_have_no_exemption(guard):
    """
    These were briefly tracked and then removed. The policy must have NO
    negation for them: in this repository tracking a file is a publishing
    decision, and the failure mode is silent -- nothing warns you at push time.
    """
    for path in (
        "docs/ARCHITECTURE.md",
        "docs/BUGLOG.md",
        "docs/PLAN-steering-prerequisites.md",
    ):
        reason = guard.classify(path)
        assert reason is not None
        assert "internal" in reason


def test_research_material_is_internal_but_benchmark_data_is_not(guard):
    """
    reference/ and specs/ were tracked until the repository was narrowed to code
    alone. The distinction that matters: specs/benchmarks/*.json are loaded by
    the code at runtime, so they ARE code; the narrative, the figures and the
    published evidence are the owner's working material and must never return.
    """
    for path in (
        "reference/her2-parent-replay.md",
        "reference/evidence/her2-support-audit-2026-09-19/inventory.json",
        "reference/figures/her2-support-ches.png",
        "specs/conditional_denoising_eligibility.md",
        "specs/decisions/0002-typed-target-identity.md",
        "specs/evidence/split-leakage-audit.json",
    ):
        reason = guard.classify(path)
        assert reason is not None, f"{path} should be local-only"
        assert "internal" in reason

    for path in (
        "specs/benchmarks/avida_hil6.json",
        "specs/benchmarks/buzz_her2_affinity.json",
        "specs/benchmarks/README.md",
    ):
        assert guard.classify(path) is None, f"{path} is code and must stay committable"


@pytest.mark.parametrize(
    "path",
    [
        "src/smallAntibodyGen/models/mlm.py",
        "scripts/mlm_train.py",
        "configs/refine_antigen_real_label.yaml",
        "specs/benchmarks/avida_hil6.json",
        "specs/benchmarks/README.md",
        "pyproject.toml",
        "README.md",
        ".gitignore",
    ],
)
def test_ordinary_repository_files_are_allowed(guard, path):
    """A guardrail that blocks real code would just get bypassed habitually."""
    assert guard.classify(path) is None, f"{path} should be committable"


def test_the_reason_is_reported_not_just_the_match(guard):
    """'Blocked' without 'why' invites someone to delete the rule."""
    offenders = guard.check(["docs/BUGLOG.md", "src/ok.py", "checkpoints/best.pt"])
    assert [p for p, _ in offenders] == ["checkpoints/best.pt", "docs/BUGLOG.md"]
    reasons = dict(offenders)
    assert "internal" in reasons["docs/BUGLOG.md"]
    assert "weights" in reasons["checkpoints/best.pt"]


def test_clean_input_returns_no_offenders(guard):
    assert guard.check(["src/a.py", "configs/b.yaml"]) == []


def test_main_exits_nonzero_on_a_local_only_path(guard, capsys):
    assert guard.main(["docs/BUGLOG.md"]) == 1
    err = capsys.readouterr().err
    assert "docs/BUGLOG.md" in err
    # The message must actively discourage the "just add an exemption" fix.
    assert "publishing decision" in err


def test_main_exits_zero_on_clean_paths(guard):
    assert guard.main(["src/a.py"]) == 0


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    """Exercise real Git quoting and rename detection, independent of user config."""
    if shutil.which("git") is None:
        pytest.skip("git is unavailable")
    monkeypatch.chdir(tmp_path)

    def run(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Guardrail test", "-c", "user.email=test@example.invalid",
             "-c", "core.hooksPath=", "-c", "commit.gpgsign=false", *args],
            check=True, capture_output=True, text=True, encoding="utf-8", timeout=30,
        )

    run("init", "-q")
    run("config", "core.quotePath", "true")
    run("config", "diff.renames", "true")
    return tmp_path, run


def test_staged_rename_into_internal_directory_is_blocked(guard, git_repo):
    root, git = git_repo
    (root / "allowed.py").write_text("value = 1\n", encoding="utf-8")
    git("add", "allowed.py")
    git("commit", "-qm", "initial")
    (root / "docs").mkdir()
    git("mv", "allowed.py", "docs/renamed.py")
    assert guard.staged_paths() == ["docs/renamed.py"]
    assert guard.main([]) == 1


def test_private_outputs_and_credentials_stay_local_even_if_force_added(guard, git_repo, project_root):
    """Ordinary Git discovery and the guard on a forced add must agree on the actual files."""
    root, git = git_repo
    shutil.copyfile(project_root.parents[1] / ".gitignore", root / ".gitignore")
    private = {
        "output/pdf/antibody-project-brief.pdf", "tmp/pdfs/review.png",
        "nested/.env.production", "nested/.env.d/token", "nested/.netrc", ".pypirc",
        "certs/identity.PEM", "certs/identity.key", "certs/identity.p12",
        "certs/identity.pfx", "certs/identity.ppk", ".ssh/id_ed25519_sk",
        "scripts/export_project_brief.py", "scripts/export_project_brief_pdf.py",
        "src/smallAntibodyGen/tests/README.md", "src/smallAntibodyGen/tests/COVERAGE_MAP.md",
        "src/smallAntibodyGen/tests/coverage/report.json",
    }
    public = {
        "scripts/export_model.py", "src/smallAntibodyGen/tests/test_coverage.py",
        "specs/benchmarks/example.json", "src/output.py", "src/tmp.py",
        "fixtures/id_ed25519_sk.pub", "README.md",
    }
    for path in private | public:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fixture\n", encoding="utf-8")
    visible = git("-c", "core.excludesFile=", "ls-files", "--others", "--exclude-standard")
    assert set(visible.stdout.splitlines()) == public | {".gitignore"}

    git("add", "--force", "--", ".")
    assert {path for path, _ in guard.check(guard.staged_paths())} == private


def test_unicode_internal_paths_are_checked_in_index_and_commit(guard, git_repo):
    root, git = git_repo
    path = "docs/内部 notes.md"
    (root / "docs").mkdir()
    (root / path).write_text("private\n", encoding="utf-8")
    git("add", path)
    assert guard.staged_paths() == [path]
    assert guard.main([]) == 1
    git("commit", "-qm", "fixture")
    assert guard.tree_paths("HEAD") == [path]
    assert guard.main(["--ref", "HEAD"]) == 1


def test_deleting_an_internal_file_is_allowed(guard, git_repo):
    root, git = git_repo
    (root / "AGENTS.md").write_text("private\n", encoding="utf-8")
    git("add", "AGENTS.md")
    git("commit", "-qm", "fixture")
    git("rm", "AGENTS.md")
    assert guard.staged_paths() == []
    assert guard.main([]) == 0


def test_this_repository_head_is_clean_under_the_policy(guard, project_root: Path, monkeypatch):
    """
    The standing check: nothing local-only may be present in the committed tree.

    This is what would have caught the three internal docs being tracked, and it
    runs on every clone rather than only where a hook happens to be installed.
    """
    repo_root = project_root.parents[1]
    if not (repo_root / ".git").exists():
        pytest.skip("not a git checkout")
    monkeypatch.chdir(repo_root)
    try:
        paths = guard.tree_paths("HEAD")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git ls-tree unavailable")
    offenders = guard.check(paths)
    assert offenders == [], (
        "local-only files are committed in HEAD: "
        + ", ".join(f"{p} [{why}]" for p, why in offenders)
    )
