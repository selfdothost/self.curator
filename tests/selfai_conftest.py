"""
Shared fixtures for self.ai curator API tests.

Sub-package conftest.py files import fixtures from here directly.
"""

import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import jwt
import pytest

# Make api/ importable from the repo layout (not the Docker /app/api path)
_API_DIR = str(Path(__file__).resolve().parent.parent / "api")
if _API_DIR not in sys.path:
    sys.path.insert(0, _API_DIR)

from fastapi.testclient import TestClient  # noqa: E402

from main import (  # noqa: E402
    CurationJob,
    JobStatus,
    app,
)
import main as main_module  # noqa: E402
import auth as auth_module  # noqa: E402


# ── Service-ticket auth (self.curator#5 / self.ai#25) ────────────
#
# Mirrors self.llamolotl's tests/conftest.py test-ticket helper exactly
# (same shape, same "pytest-only secret, never used outside pytest"
# posture) — see self.llamolotl's api/tests/conftest.py.

TEST_SERVICE_AUTH_SECRET = "pytest-only-service-auth-secret"
TEST_SERVICE_AUTH_AUDIENCE = "self.curator"

# Every scope this API currently gates, so the default `client` fixture can
# hit any endpoint without individual tests needing to know about scopes —
# scope enforcement itself is covered separately in tests/api/test_auth.py.
ALL_SCOPES = (
    "jobs:read jobs:create jobs:write "
    "data:read data:write "
    "stages:read stages:write "
    "system:read system:write"
)


def mint_test_ticket(
    scope=ALL_SCOPES,
    audience=TEST_SERVICE_AUTH_AUDIENCE,
    secret=TEST_SERVICE_AUTH_SECRET,
    # Session-scoped `client` below mints one ticket for the whole test
    # session, not one per request like production's mint-immediately-
    # before-the-call pattern — a much longer TTL than self.ai's real
    # DEFAULT_TICKET_TTL_SECONDS (120s) keeps it valid for the session's
    # duration. auth.py's validation logic itself is unaware of and
    # unaffected by this — `exp` is just whatever the minter puts in it.
    ttl_seconds=3600,
    **extra_claims,
):
    """Mint a service ticket signed with the pytest test secret. Mirrors
    self.ai's minting side (api/selfai_ui/utils/service_auth.py) closely
    enough to exercise the same validation path as production."""
    now = int(time.time())
    payload = {
        "iss": "self.ai",
        "aud": audience,
        "scope": scope,
        "iat": now,
        "exp": now + ttl_seconds,
    }
    payload.update(extra_claims)
    return jwt.encode(payload, secret, algorithm="HS256")


# ── TestClient ───────────────────────────��──────────────────────


@pytest.fixture(scope="session")
def client():
    """Session-scoped FastAPI TestClient, with SERVICE_AUTH_SECRET configured
    and a valid, all-scopes service ticket attached by default.

    These tests exercise business logic, not the auth layer itself — scope/
    expiry/audience enforcement is covered in tests/api/test_auth.py.
    Patching auth_module.SERVICE_AUTH_SECRET here (rather than leaving it
    unset) also means a missing-secret misconfiguration can't accidentally
    make these tests pass by having every route 503 in a way that looks
    like success.
    """
    original_secret = auth_module.SERVICE_AUTH_SECRET
    auth_module.SERVICE_AUTH_SECRET = TEST_SERVICE_AUTH_SECRET

    c = TestClient(app)
    c.headers.update({auth_module.TICKET_HEADER: mint_test_ticket()})

    yield c

    auth_module.SERVICE_AUTH_SECRET = original_secret


# ── Temporary workspace ──────���──────────────────────────────────


@pytest.fixture()
def temp_workspace(tmp_path, monkeypatch):
    """Function-scoped isolated workspace matching the production layout.

    Creates the full directory tree under *tmp_path*, monkeypatches every
    path constant in ``api.main``, and resets the in-memory job / process
    dicts.  Cleanup is automatic (pytest's ``tmp_path``).
    """
    workspace = tmp_path / "workspace" / "curator"
    subdirs = ["configs", "data", "logs", "jobs", "custom_stages"]
    for name in subdirs:
        (workspace / name).mkdir(parents=True)

    monkeypatch.setattr(main_module, "WORKSPACE", workspace)
    monkeypatch.setattr(main_module, "CONFIGS_DIR", workspace / "configs")
    monkeypatch.setattr(main_module, "DATA_DIR", workspace / "data")
    monkeypatch.setattr(main_module, "LOGS_DIR", workspace / "logs")
    monkeypatch.setattr(main_module, "JOBS_DIR", workspace / "jobs")
    monkeypatch.setattr(
        main_module, "JOBS_STATE_FILE", workspace / "jobs" / "jobs.json"
    )

    if hasattr(main_module, "CUSTOM_STAGES_DIR"):
        monkeypatch.setattr(
            main_module, "CUSTOM_STAGES_DIR", workspace / "custom_stages"
        )

    # Patch stage_registry's module-level CUSTOM_STAGES_DIR and index path.
    # stage_registry.py has its own import of the path — must be patched separately.
    try:
        import stage_registry as sr_module
        monkeypatch.setattr(sr_module, "CUSTOM_STAGES_DIR", workspace / "custom_stages")
        monkeypatch.setattr(
            sr_module, "CUSTOM_STAGES_INDEX", workspace / "custom_stages" / "index.json"
        )
    except ImportError:
        pass

    # Reset in-memory state
    main_module._jobs.clear()
    main_module._processes.clear()

    yield workspace

    # Belt-and-suspenders cleanup
    main_module._jobs.clear()
    main_module._processes.clear()


# ── Job state factory ──────────���────────────────────────────────


@pytest.fixture()
def job_factory(temp_workspace):
    """Factory that creates CurationJob instances and injects them
    into ``api.main._jobs``.

    Usage::

        job = job_factory(status=JobStatus.RUNNING, name="my-job")
    """

    def _create(
        *,
        job_id: str | None = None,
        name: str | None = None,
        status: JobStatus = JobStatus.PENDING,
        input_path: str | None = None,
        output_path: str | None = None,
        stages_count: int = 1,
        created_at: datetime | None = None,
        started_at: datetime | None = None,
        finished_at: datetime | None = None,
        scheduled_for: datetime | None = None,
        exit_code: int | None = None,
        error_message: str | None = None,
        output_format: str | None = None,
        pid: int | None = None,
    ) -> CurationJob:
        _id = job_id or uuid.uuid4().hex[:8]
        now = datetime.now(timezone.utc)

        job = CurationJob(
            job_id=_id,
            name=name or f"test-job-{_id}",
            status=status,
            input_path=input_path or str(temp_workspace / "data" / "input.jsonl"),
            output_path=output_path or str(temp_workspace / "data" / "output"),
            stages_count=stages_count,
            pid=pid,
            created_at=created_at or now,
            started_at=started_at,
            finished_at=finished_at,
            scheduled_for=scheduled_for,
            exit_code=exit_code,
            log_file=str(temp_workspace / "logs" / f"{_id}.log"),
            config_file=str(temp_workspace / "configs" / f"{_id}.json"),
            error_message=error_message,
            output_format=output_format,
        )
        main_module._jobs[_id] = job
        return job

    return _create


# ── VRAM guard ─────────────────────────────────────────────────


def _get_free_vram_mb() -> float:
    """Query free GPU memory in MB. Returns 0 if no GPU available."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            # Sum free memory across all GPUs
            return sum(float(x) for x in result.stdout.strip().split("\n") if x.strip())
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return 0.0


@pytest.fixture(autouse=True)
def _vram_guard(request):
    """Auto-skip gpu-marked tests if free VRAM is below threshold.

    Threshold (in GB) is set via VRAM_THRESHOLD env var (default: 4).
    Only applies to tests with the ``gpu`` marker.
    """
    marker = request.node.get_closest_marker("gpu")
    if marker is None:
        return  # Not a GPU test — no check

    threshold_gb = float(os.environ.get("VRAM_THRESHOLD", "4"))
    free_mb = _get_free_vram_mb()
    free_gb = free_mb / 1024

    if free_gb < threshold_gb:
        pytest.skip(
            f"Insufficient VRAM: {free_gb:.1f} GB free, "
            f"{threshold_gb:.1f} GB required (set VRAM_THRESHOLD to override)"
        )
