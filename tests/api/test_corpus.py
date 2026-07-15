"""Tests for the self.corpus (LakeFS) write path — api/corpus.py.

No real LakeFS server is used — the `lakefs` package is faked via
sys.modules so these run without network access or credentials.
"""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.fast


def _reload_corpus(monkeypatch, **env):
    """Re-import api.corpus with a clean set of SELF_CORPUS_LAKEFS_* env vars."""
    for key in (
        "SELF_CORPUS_LAKEFS_ENDPOINT",
        "SELF_CORPUS_LAKEFS_REPO",
        "SELF_CORPUS_LAKEFS_BRANCH",
        "SELF_CORPUS_LAKEFS_ACCESS_KEY_ID",
        "SELF_CORPUS_LAKEFS_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    sys.modules.pop("corpus", None)
    import corpus as corpus_module

    return corpus_module


def _fake_lakefs_module():
    """Build a fake `lakefs` + `lakefs.client` module pair with a mocked
    Repository().branch().object().upload() / .commit() chain."""
    fake_lakefs = ModuleType("lakefs")
    fake_lakefs_client = ModuleType("lakefs.client")

    mock_object = MagicMock(name="stored_object")
    mock_branch = MagicMock(name="branch")
    mock_branch.object.return_value = mock_object
    mock_ref = MagicMock(name="reference")
    mock_ref.id = "c0ffee123"
    mock_branch.commit.return_value = mock_ref

    mock_repo_instance = MagicMock(name="repository_instance")
    mock_repo_instance.branch.return_value = mock_branch

    mock_repository_cls = MagicMock(name="Repository", return_value=mock_repo_instance)
    fake_lakefs.Repository = mock_repository_cls
    fake_lakefs_client.Client = MagicMock(name="Client")
    fake_lakefs.client = fake_lakefs_client

    return fake_lakefs, fake_lakefs_client, mock_repository_cls, mock_repo_instance, mock_branch, mock_object


# ---------------------------------------------------------------------------
# is_configured() / soft-disabled gating
# ---------------------------------------------------------------------------


def test_not_configured_without_credentials(monkeypatch):
    corpus = _reload_corpus(monkeypatch)
    assert corpus.is_configured() is False


def test_configured_with_credentials(monkeypatch):
    corpus = _reload_corpus(
        monkeypatch,
        SELF_CORPUS_LAKEFS_ACCESS_KEY_ID="AKIDEXAMPLE",
        SELF_CORPUS_LAKEFS_SECRET_ACCESS_KEY="secret",
    )
    assert corpus.is_configured() is True


def test_commit_job_output_skips_when_not_configured(monkeypatch):
    corpus = _reload_corpus(monkeypatch)
    result = corpus.commit_job_output("job-1", "pipeline-1", "/does/not/matter")
    assert result is None


def test_commit_job_output_skips_when_output_empty(monkeypatch, tmp_path):
    corpus = _reload_corpus(
        monkeypatch,
        SELF_CORPUS_LAKEFS_ACCESS_KEY_ID="AKIDEXAMPLE",
        SELF_CORPUS_LAKEFS_SECRET_ACCESS_KEY="secret",
    )
    empty_dir = tmp_path / "output"
    empty_dir.mkdir()
    result = corpus.commit_job_output("job-1", "pipeline-1", str(empty_dir))
    assert result is None


def test_commit_job_output_missing_path(monkeypatch, tmp_path):
    corpus = _reload_corpus(
        monkeypatch,
        SELF_CORPUS_LAKEFS_ACCESS_KEY_ID="AKIDEXAMPLE",
        SELF_CORPUS_LAKEFS_SECRET_ACCESS_KEY="secret",
    )
    result = corpus.commit_job_output(
        "job-1", "pipeline-1", str(tmp_path / "never-created")
    )
    assert result is None


# ---------------------------------------------------------------------------
# Happy path — mocked lakefs client
# ---------------------------------------------------------------------------


def test_commit_job_output_uploads_and_commits(monkeypatch, tmp_path):
    corpus = _reload_corpus(
        monkeypatch,
        SELF_CORPUS_LAKEFS_ENDPOINT="https://lakefs.example.com",
        SELF_CORPUS_LAKEFS_REPO="self-ai",
        SELF_CORPUS_LAKEFS_BRANCH="main",
        SELF_CORPUS_LAKEFS_ACCESS_KEY_ID="AKIDEXAMPLE",
        SELF_CORPUS_LAKEFS_SECRET_ACCESS_KEY="secret",
    )

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "part-0.parquet").write_bytes(b"parquet-bytes")

    (
        fake_lakefs,
        fake_lakefs_client,
        mock_repository_cls,
        mock_repo_instance,
        mock_branch,
        mock_object,
    ) = _fake_lakefs_module()
    monkeypatch.setitem(sys.modules, "lakefs", fake_lakefs)
    monkeypatch.setitem(sys.modules, "lakefs.client", fake_lakefs_client)

    result = corpus.commit_job_output("job-42", "quality-filter", str(output_dir))

    assert result == "c0ffee123"
    mock_repository_cls.assert_called_once()
    assert mock_repository_cls.call_args.args[0] == "self-ai"
    mock_repo_instance.branch.assert_called_once_with("main")
    mock_branch.object.assert_called_once_with("self.curator/job-42/part-0.parquet")
    mock_object.upload.assert_called_once()
    _, upload_kwargs = mock_object.upload.call_args
    assert upload_kwargs["data"] == b"parquet-bytes"
    mock_branch.commit.assert_called_once()
    _, commit_kwargs = mock_branch.commit.call_args
    assert commit_kwargs["metadata"] == {
        "job_id": "job-42",
        "pipeline": "quality-filter",
        "source": "self.curator",
    }


def test_commit_job_output_soft_fails_on_upload_error(monkeypatch, tmp_path):
    corpus = _reload_corpus(
        monkeypatch,
        SELF_CORPUS_LAKEFS_ACCESS_KEY_ID="AKIDEXAMPLE",
        SELF_CORPUS_LAKEFS_SECRET_ACCESS_KEY="secret",
    )

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "part-0.parquet").write_bytes(b"data")

    (
        fake_lakefs,
        fake_lakefs_client,
        mock_repository_cls,
        mock_repo_instance,
        mock_branch,
        mock_object,
    ) = _fake_lakefs_module()
    mock_object.upload.side_effect = RuntimeError("connection refused")
    monkeypatch.setitem(sys.modules, "lakefs", fake_lakefs)
    monkeypatch.setitem(sys.modules, "lakefs.client", fake_lakefs_client)

    result = corpus.commit_job_output("job-1", "pipeline-1", str(output_dir))
    assert result is None


# ---------------------------------------------------------------------------
# Wiring into main._poll_jobs_once
# ---------------------------------------------------------------------------


def test_poll_once_records_lakefs_commit_id_on_completion(
    monkeypatch, temp_workspace, job_factory
):
    """A RUNNING job whose subprocess exits 0 gets corpus.commit_job_output
    called, and its return value lands on job.lakefs_commit_id."""
    import main as main_module
    from main import JobStatus

    corpus = _reload_corpus(
        monkeypatch,
        SELF_CORPUS_LAKEFS_ACCESS_KEY_ID="AKIDEXAMPLE",
        SELF_CORPUS_LAKEFS_SECRET_ACCESS_KEY="secret",
    )
    monkeypatch.setattr(corpus, "commit_job_output", lambda *a, **k: "deadbeef00")

    job = job_factory(status=JobStatus.RUNNING)
    Path(job.log_file).write_text("pipeline done\n")

    class _DoneProc:
        pid = 11111

        def poll(self):
            return 0

    main_module._processes[job.job_id] = _DoneProc()

    main_module._poll_jobs_once()

    assert main_module._jobs[job.job_id].status == JobStatus.COMPLETED
    assert main_module._jobs[job.job_id].lakefs_commit_id == "deadbeef00"


def test_poll_once_leaves_commit_id_none_when_not_configured(
    monkeypatch, temp_workspace, job_factory
):
    """Without SELF_CORPUS_LAKEFS_* creds, completion still succeeds —
    lakefs_commit_id just stays None (soft-disabled, not a failure)."""
    import main as main_module
    from main import JobStatus

    _reload_corpus(monkeypatch)

    job = job_factory(status=JobStatus.RUNNING)
    Path(job.log_file).write_text("pipeline done\n")

    class _DoneProc:
        pid = 22222

        def poll(self):
            return 0

    main_module._processes[job.job_id] = _DoneProc()

    main_module._poll_jobs_once()

    assert main_module._jobs[job.job_id].status == JobStatus.COMPLETED
    assert main_module._jobs[job.job_id].lakefs_commit_id is None
