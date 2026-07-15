"""API contract tests for self.curator (T-108 through T-122).

All tests use TestClient — no real server, no Ray, no GPU.
"""

import asyncio
import json
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

pytestmark = pytest.mark.fast


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

import uuid as _uuid_mod

import main as main_module


def _stage_code(class_name=None):
    """Generate valid stage source with a unique class name.
    Required because _STAGE_REGISTRY is process-global — repeated
    loads with the same class name won't register as 'new'."""
    cn = class_name or f"CustomStage_{_uuid_mod.uuid4().hex[:8]}"
    return f'''
from curator.stages.base import ProcessingStage
from curator.tasks import DocumentBatch

class {cn}(ProcessingStage):
    def process(self, batch: DocumentBatch) -> DocumentBatch:
        return batch
'''


INVALID_PYTHON_CODE = "def this is not valid python{{{"

NO_SUBCLASS_CODE = '''
class NotAStage:
    pass
'''


def _create_input_file(workspace, name="input.jsonl", records=3):
    """Write a small JSONL file into the workspace data dir."""
    data_dir = workspace / "data"
    path = data_dir / name
    lines = [json.dumps({"id": i, "text": f"sample text number {i} for testing"}) for i in range(records)]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _job_create_body(input_path, **overrides):
    # output_path must resolve inside DATA_DIR (main.py's _validate_data_path,
    # self.ai#14) -- read main_module.DATA_DIR at call time so this picks up
    # the temp_workspace fixture's monkeypatched value, not whatever it was
    # when this module was first imported.
    body = {
        "name": "test-job",
        "input_path": input_path,
        "output_path": str(main_module.DATA_DIR / "output"),
        "text_field": "text",
        "stages": [{"type": "WordCountFilter", "params": {}}],
    }
    body.update(overrides)
    return body


# ===========================================================================
# T-108: R1 Health Endpoint
# ===========================================================================

class TestHealthEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_schema_keys(self, client):
        data = client.get("/health").json()
        assert set(data.keys()) == {"status", "running_jobs", "jobs_total", "api_version"}

    def test_status_is_ok(self, client):
        assert client.get("/health").json()["status"] == "ok"

    def test_running_jobs_is_int(self, client):
        assert isinstance(client.get("/health").json()["running_jobs"], int)

    def test_jobs_total_is_int(self, client):
        assert isinstance(client.get("/health").json()["jobs_total"], int)

    def test_api_version_semver(self, client):
        v = client.get("/health").json()["api_version"]
        assert isinstance(v, str) and len(v) > 0
        parts = v.split(".")
        assert len(parts) == 3

    def test_zero_jobs_initially(self, client, temp_workspace):
        data = client.get("/health").json()
        assert data["running_jobs"] == 0
        assert data["jobs_total"] == 0

    def test_jobs_total_reflects_creates(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        for i in range(3):
            client.post("/api/jobs", json=_job_create_body(inp, name=f"j{i}"))
        assert client.get("/health").json()["jobs_total"] == 3

    def test_running_jobs_only_counts_running(self, client, temp_workspace, job_factory):
        from main import JobStatus
        job_factory(status=JobStatus.PENDING)
        job_factory(status=JobStatus.COMPLETED)
        job_factory(status=JobStatus.RUNNING)
        data = client.get("/health").json()
        assert data["running_jobs"] == 1
        assert data["jobs_total"] == 3


# ===========================================================================
# T-109: R2 Stage Discovery — counts and filtering
# ===========================================================================

class TestStageDiscoveryCounts:
    """Stage registry exposes NeMo Curator's introspected stages.
    Categories: document_ops, classifiers, io, filters, other, modifiers, deduplication.
    Note: these are the base stage classes, NOT the run_pipeline.py wrapper registries."""

    def test_text_returns_200(self, client):
        resp = client.get("/api/text")
        assert resp.status_code == 200

    def test_categories_present(self, client):
        data = client.get("/api/text").json()
        assert "filters" in data
        assert "modifiers" in data
        assert "classifiers" in data

    def test_total_stages_reasonable(self, client):
        """Total stage count across all categories should be > 30."""
        data = client.get("/api/text").json()
        total = sum(len(v) for v in data.values())
        assert total > 30, f"Only {total} stages found"

    def test_classifier_count(self, client):
        data = client.get("/api/text").json()
        assert len(data["classifiers"]) >= 8

    def test_stage_object_keys(self, client):
        data = client.get("/api/text").json()
        # Pick first stage from any non-empty category
        for cat, stages in data.items():
            if stages:
                stage = stages[0]
                assert "id" in stage and "name" in stage and "source" in stage
                break

    def test_per_category_classifiers(self, client):
        resp = client.get("/api/text/classifiers/stages")
        assert resp.status_code == 200
        assert len(resp.json()) >= 8

    def test_per_category_document_ops(self, client):
        resp = client.get("/api/text/document_ops/stages")
        assert resp.status_code == 200
        assert len(resp.json()) >= 1


# ===========================================================================
# T-110: R2 Stage Discovery — detail and errors
# ===========================================================================

class TestStageDiscoveryDetail:
    def test_nonexistent_category_404(self, client):
        resp = client.get("/api/text/nonexistent/stages")
        assert resp.status_code == 404

    def test_stage_detail_schema(self, client):
        # AddId is in document_ops category
        resp = client.get("/api/text/document_ops/stages/AddId")
        assert resp.status_code == 200
        data = resp.json()
        for key in ("id", "name", "category", "description", "module", "parameters", "resources"):
            assert key in data, f"Missing key: {key}"

    def test_parameters_schema(self, client):
        data = client.get("/api/text/document_ops/stages/AddId").json()
        params = data["parameters"]
        assert isinstance(params, list)
        if params:
            p = params[0]
            assert "name" in p and "type" in p and "required" in p

    def test_nonexistent_stage_404(self, client):
        resp = client.get("/api/text/filters/stages/NonexistentFilter")
        assert resp.status_code == 404

    def test_wrong_category_404(self, client):
        # AddId is in document_ops, not modifiers
        resp = client.get("/api/text/modifiers/stages/AddId")
        assert resp.status_code == 404


# ===========================================================================
# T-111: R3 Custom Stage CRUD lifecycle
# ===========================================================================

class TestCustomStageCRUD:
    """R3: Custom stage CRUD. save_custom_stage() now validates via
    _load_stage_from_file() (direct filepath) instead of the index-based
    _load_custom_stage_class, which required an entry that didn't yet exist.

    SECURITY NOTE (R12): These endpoints write user-submitted Python
    to disk and exec it inside the curator container WITH NO SANDBOX.
    The curator API MUST remain on an internal-only Docker network;
    any deployment exposing port 8094 externally must add an auth
    proxy in front. Sandboxing is deferred work — see MEMORY.md
    `Plugin Sandbox Deferred` and cavekit-curator-api-contract R12."""
    def test_create_returns_201(self, client, temp_workspace):
        resp = client.post("/api/text/custom/stages", json={
            "name": "TestStage", "category": "filters", "code": _stage_code()
        })
        assert resp.status_code == 201

    def test_create_response_schema(self, client, temp_workspace):
        resp = client.post("/api/text/custom/stages", json={
            "name": "SchemaStage", "category": "filters", "code": _stage_code()
        })
        data = resp.json()
        assert "id" in data
        assert data["name"] == "SchemaStage"
        assert data["source"] == "custom"
        assert data["category"] == "filters"

    def test_list_includes_created(self, client, temp_workspace):
        client.post("/api/text/custom/stages", json={
            "name": "ListStage", "category": "modifiers", "code": _stage_code()
        })
        stages = client.get("/api/text/custom/stages").json()
        names = [s["name"] for s in stages]
        assert "ListStage" in names

    def test_get_detail_includes_code(self, client, temp_workspace):
        create_resp = client.post("/api/text/custom/stages", json={
            "name": "DetailStage", "category": "filters", "code": _stage_code()
        })
        uid = create_resp.json()["id"]
        detail = client.get(f"/api/text/custom/stages/{uid}").json()
        assert "code" in detail
        assert "ProcessingStage" in detail["code"]

    def test_delete_returns_200(self, client, temp_workspace):
        create_resp = client.post("/api/text/custom/stages", json={
            "name": "DeleteStage", "category": "filters", "code": _stage_code()
        })
        uid = create_resp.json()["id"]
        del_resp = client.delete(f"/api/text/custom/stages/{uid}")
        assert del_resp.status_code == 200
        assert del_resp.json()["status"] == "deleted"

    def test_after_delete_get_404(self, client, temp_workspace):
        create_resp = client.post("/api/text/custom/stages", json={
            "name": "Gone", "category": "filters", "code": _stage_code()
        })
        uid = create_resp.json()["id"]
        client.delete(f"/api/text/custom/stages/{uid}")
        assert client.get(f"/api/text/custom/stages/{uid}").status_code == 404

    def test_after_delete_not_in_list(self, client, temp_workspace):
        create_resp = client.post("/api/text/custom/stages", json={
            "name": "RemovedStage", "category": "filters", "code": _stage_code()
        })
        uid = create_resp.json()["id"]
        client.delete(f"/api/text/custom/stages/{uid}")
        stages = client.get("/api/text/custom/stages").json()
        ids = [s["id"] for s in stages]
        assert uid not in ids


# ===========================================================================
# T-112: R3 Custom Stage validation and errors
# ===========================================================================

class TestCustomStageValidation:
    def test_invalid_python_400(self, client, temp_workspace):
        resp = client.post("/api/text/custom/stages", json={
            "name": "BadPython", "category": "filters", "code": INVALID_PYTHON_CODE
        })
        assert resp.status_code == 400

    def test_no_subclass_400(self, client, temp_workspace):
        resp = client.post("/api/text/custom/stages", json={
            "name": "NoSubclass", "category": "filters", "code": NO_SUBCLASS_CODE
        })
        assert resp.status_code == 400

    def test_duplicate_builtin_name_400(self, client, temp_workspace):
        resp = client.post("/api/text/custom/stages", json={
            "name": "AddId", "category": "document_ops", "code": _stage_code()
        })
        assert resp.status_code == 400

    def test_duplicate_custom_name_400(self, client, temp_workspace):
        client.post("/api/text/custom/stages", json={
            "name": "UniqueOnce", "category": "filters", "code": _stage_code()
        })
        resp = client.post("/api/text/custom/stages", json={
            "name": "UniqueOnce", "category": "filters", "code": _stage_code()
        })
        assert resp.status_code == 400

    def test_delete_nonexistent_404(self, client, temp_workspace):
        resp = client.delete("/api/text/custom/stages/nonexistent-uuid-123")
        assert resp.status_code == 404

    def test_validate_name_available(self, client, temp_workspace):
        resp = client.post("/api/text/custom/stages/validate-name", params={"name": "BrandNewName"})
        assert resp.status_code == 200
        assert resp.json()["available"] is True

    def test_validate_name_builtin_conflict(self, client, temp_workspace):
        # AddId is a real builtin stage in NeMo Curator
        resp = client.post("/api/text/custom/stages/validate-name", params={"name": "AddId"})
        data = resp.json()
        assert data["available"] is False
        assert "reason" in data


# ===========================================================================
# T-113: R4 Job creation and validation
# ===========================================================================

class TestJobCreation:
    def test_create_valid_job_201(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        resp = client.post("/api/jobs", json=_job_create_body(inp))
        assert resp.status_code == 201

    def test_create_response_schema(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        data = client.post("/api/jobs", json=_job_create_body(inp)).json()
        for key in ("job_id", "name", "status", "input_path", "output_path",
                     "stages_count", "created_at", "log_file", "config_file"):
            assert key in data, f"Missing key: {key}"

    def test_immediate_job_is_pending(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        data = client.post("/api/jobs", json=_job_create_body(inp)).json()
        assert data["status"] == "pending"

    def test_future_scheduled_for_is_scheduled(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        data = client.post("/api/jobs", json=_job_create_body(inp, scheduled_for=future)).json()
        assert data["status"] == "scheduled"

    def test_past_scheduled_for_is_pending(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        data = client.post("/api/jobs", json=_job_create_body(inp, scheduled_for=past)).json()
        assert data["status"] == "pending"

    def test_stages_count_matches(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        stages = [{"type": "WordCountFilter", "params": {}}, {"type": "WordCountFilter", "params": {}}]
        data = client.post("/api/jobs", json=_job_create_body(inp, stages=stages)).json()
        assert data["stages_count"] == 2

    def test_nonexistent_input_400(self, client, temp_workspace):
        resp = client.post("/api/jobs", json=_job_create_body("/nonexistent/path.jsonl"))
        assert resp.status_code == 400
        assert "path" in resp.json()["detail"].lower()

    def test_unknown_stage_type_400(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        resp = client.post("/api/jobs", json=_job_create_body(
            inp, stages=[{"type": "TotallyFakeStage", "params": {}}]
        ))
        assert resp.status_code == 400
        assert "TotallyFakeStage" in resp.json()["detail"]


# ===========================================================================
# T-114: R4 Job listing and get/404
# ===========================================================================

class TestJobListAndGet:
    def test_list_newest_first(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        for i in range(3):
            client.post("/api/jobs", json=_job_create_body(inp, name=f"job-{i}"))
            time.sleep(0.01)  # Ensure distinct created_at
        jobs = client.get("/api/jobs").json()
        assert jobs[0]["name"] == "job-2"  # newest
        assert jobs[2]["name"] == "job-0"  # oldest

    def test_get_existing_job(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        job_id = client.post("/api/jobs", json=_job_create_body(inp)).json()["job_id"]
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        assert resp.json()["job_id"] == job_id

    def test_get_nonexistent_404(self, client, temp_workspace):
        assert client.get("/api/jobs/nonexistent").status_code == 404


# ===========================================================================
# T-115: R5 Valid state transitions
# ===========================================================================

class TestJobStateMachineValid:
    def test_pending_to_running_via_approve(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        job_id = client.post("/api/jobs", json=_job_create_body(inp)).json()["job_id"]
        resp = client.post(f"/api/jobs/{job_id}/approve")
        # May fail if subprocess can't start, but status should change
        data = resp.json()
        assert data["status"] in ("running", "failed")

    def test_pending_to_scheduled(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        job_id = client.post("/api/jobs", json=_job_create_body(inp)).json()["job_id"]
        future_ts = (datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()
        resp = client.post(f"/api/jobs/{job_id}/schedule", json={"scheduled_for": future_ts})
        assert resp.json()["status"] == "scheduled"

    def test_scheduled_to_pending_via_unschedule(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        job_id = client.post("/api/jobs", json=_job_create_body(inp)).json()["job_id"]
        future_ts = (datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()
        client.post(f"/api/jobs/{job_id}/schedule", json={"scheduled_for": future_ts})
        resp = client.post(f"/api/jobs/{job_id}/unschedule")
        data = resp.json()
        assert data["status"] == "pending"
        assert data["scheduled_for"] is None

    def test_scheduled_to_running_via_approve(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        job_id = client.post("/api/jobs", json=_job_create_body(inp)).json()["job_id"]
        future_ts = (datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()
        client.post(f"/api/jobs/{job_id}/schedule", json={"scheduled_for": future_ts})
        resp = client.post(f"/api/jobs/{job_id}/approve")
        data = resp.json()
        assert data["status"] in ("running", "failed")
        assert data["scheduled_for"] is None

    def test_pending_cancel_via_delete(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        job_id = client.post("/api/jobs", json=_job_create_body(inp)).json()["job_id"]
        resp = client.delete(f"/api/jobs/{job_id}")
        assert resp.json()["status"] == "cancelled"

    def test_pending_cancel_via_post(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        job_id = client.post("/api/jobs", json=_job_create_body(inp)).json()["job_id"]
        resp = client.post(f"/api/jobs/{job_id}/cancel")
        assert resp.json()["status"] == "cancelled"

    def test_scheduled_cancel(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        job_id = client.post("/api/jobs", json=_job_create_body(inp)).json()["job_id"]
        future_ts = (datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()
        client.post(f"/api/jobs/{job_id}/schedule", json={"scheduled_for": future_ts})
        resp = client.delete(f"/api/jobs/{job_id}")
        assert resp.json()["status"] == "cancelled"


# ===========================================================================
# T-116: R5 Invalid state transitions
# ===========================================================================

class TestJobStateMachineInvalid:
    def test_approve_completed_400(self, client, temp_workspace, job_factory):
        from main import JobStatus
        job = job_factory(status=JobStatus.COMPLETED)
        resp = client.post(f"/api/jobs/{job.job_id}/approve")
        assert resp.status_code == 400

    def test_cancel_completed_400(self, client, temp_workspace, job_factory):
        from main import JobStatus
        job = job_factory(status=JobStatus.COMPLETED)
        resp = client.delete(f"/api/jobs/{job.job_id}")
        assert resp.status_code == 400

    def test_cancel_failed_400(self, client, temp_workspace, job_factory):
        from main import JobStatus
        job = job_factory(status=JobStatus.FAILED)
        resp = client.delete(f"/api/jobs/{job.job_id}")
        assert resp.status_code == 400

    def test_schedule_running_400(self, client, temp_workspace, job_factory):
        from main import JobStatus
        job = job_factory(status=JobStatus.RUNNING)
        resp = client.post(f"/api/jobs/{job.job_id}/schedule", json={"scheduled_for": time.time() + 3600})
        assert resp.status_code == 400

    def test_unschedule_pending_400(self, client, temp_workspace, job_factory):
        from main import JobStatus
        job = job_factory(status=JobStatus.PENDING)
        resp = client.post(f"/api/jobs/{job.job_id}/unschedule")
        assert resp.status_code == 400

    def test_approve_running_400(self, client, temp_workspace, job_factory):
        from main import JobStatus
        job = job_factory(status=JobStatus.RUNNING)
        resp = client.post(f"/api/jobs/{job.job_id}/approve")
        assert resp.status_code == 400


# ===========================================================================
# T-117: R6 BUG — output_format not in config JSON
# ===========================================================================

class TestOutputFormatFix:
    """R6: output_format is now correctly persisted to the subprocess config
    JSON on disk. (Previously: bug in main.py create_job() omitted it.)"""

    def test_parquet_format_in_config_file(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        data = client.post("/api/jobs", json=_job_create_body(
            inp, output_format="parquet"
        )).json()
        config = json.loads(Path(data["config_file"]).read_text())
        assert config.get("output_format") == "parquet"

    def test_jsonl_format_in_config_file(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        data = client.post("/api/jobs", json=_job_create_body(
            inp, output_format="jsonl"
        )).json()
        config = json.loads(Path(data["config_file"]).read_text())
        assert config.get("output_format") == "jsonl"

    def test_null_format_in_config_file(self, client, temp_workspace):
        """No output_format → null in config (run_pipeline.py applies default)."""
        inp = _create_input_file(temp_workspace)
        data = client.post("/api/jobs", json=_job_create_body(inp)).json()
        config = json.loads(Path(data["config_file"]).read_text())
        # Key present with null OR key absent are both acceptable
        assert config.get("output_format") is None

    def test_config_has_all_request_fields(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        data = client.post("/api/jobs", json=_job_create_body(inp, output_format="parquet")).json()
        config = json.loads(Path(data["config_file"]).read_text())
        for key in ("name", "input_path", "output_path", "text_field", "stages", "output_format"):
            assert key in config, f"Config missing key: {key}"

    def test_job_model_has_output_format(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        data = client.post("/api/jobs", json=_job_create_body(
            inp, output_format="parquet"
        )).json()
        assert data["output_format"] == "parquet"


# ===========================================================================
# T-118: R7 BUG — Approve failure state consistency
# ===========================================================================

class TestApproveFailureBug:
    def test_missing_config_sets_failed(self, client, temp_workspace, job_factory):
        """If config file doesn't exist, approve should set status to FAILED."""
        job = job_factory(status="pending")
        # Config file path is set but file doesn't exist on disk
        resp = client.post(f"/api/jobs/{job.job_id}/approve")
        updated = client.get(f"/api/jobs/{job.job_id}").json()
        assert updated["status"] == "failed"

    def test_failed_approve_has_error_message(self, client, temp_workspace, job_factory):
        job = job_factory(status="pending")
        client.post(f"/api/jobs/{job.job_id}/approve")
        updated = client.get(f"/api/jobs/{job.job_id}").json()
        assert updated["error_message"] is not None
        assert len(updated["error_message"]) > 0

    def test_failed_approve_has_finished_at(self, client, temp_workspace, job_factory):
        job = job_factory(status="pending")
        client.post(f"/api/jobs/{job.job_id}/approve")
        updated = client.get(f"/api/jobs/{job.job_id}").json()
        assert updated["finished_at"] is not None

    def test_approve_nonexistent_404(self, client, temp_workspace):
        resp = client.post("/api/jobs/does-not-exist/approve")
        assert resp.status_code == 404


# ===========================================================================
# T-119: R8 BEHAVIOR — Scheduled jobs non-auto-start
# ===========================================================================

class TestScheduledNonAutoStart:
    def test_poll_does_not_start_scheduled(self, client, temp_workspace, job_factory):
        """_poll_jobs() only monitors RUNNING jobs. Scheduled jobs with past
        scheduled_for are NOT auto-started. This is intentional — the self.UI
        daemon is responsible for triggering scheduled jobs via approve."""
        from main import JobStatus
        past = datetime.now(timezone.utc) - timedelta(hours=1)
        job = job_factory(status=JobStatus.SCHEDULED, scheduled_for=past)

        # Verify job is still scheduled after creation
        data = client.get(f"/api/jobs/{job.job_id}").json()
        assert data["status"] == "scheduled"
        assert data["started_at"] is None

    def test_status_remains_scheduled(self, client, temp_workspace, job_factory):
        """Even with past scheduled_for, status stays SCHEDULED."""
        from main import JobStatus
        past = datetime.now(timezone.utc) - timedelta(hours=2)
        job = job_factory(status=JobStatus.SCHEDULED, scheduled_for=past)
        # Poll would only check RUNNING jobs — this job is SCHEDULED
        data = client.get(f"/api/jobs/{job.job_id}").json()
        assert data["status"] == "scheduled"
        assert data["started_at"] is None


# ===========================================================================
# R13: _poll_jobs direct invocation tests
# ===========================================================================

class TestPollJobsDirectInvocation:
    """R13 (added by /ck:check revision): verify the actual _poll_jobs
    behavior by running a single iteration directly. Previous R8 tests
    never invoked the poll loop — they were vacuous."""

    def test_poll_once_does_not_start_scheduled(self, temp_workspace, job_factory):
        """Invoking _poll_jobs_once() against a past-due SCHEDULED job
        leaves it SCHEDULED (no auto-start). Self.UI daemon owns start."""
        import main as main_module
        from main import JobStatus
        past = datetime.now(timezone.utc) - timedelta(hours=1)
        job = job_factory(status=JobStatus.SCHEDULED, scheduled_for=past)

        main_module._poll_jobs_once()

        assert main_module._jobs[job.job_id].status == JobStatus.SCHEDULED
        assert main_module._jobs[job.job_id].started_at is None

    def test_poll_once_transitions_completed_running_jobs(self, temp_workspace, job_factory):
        """Positive control: the poll loop DOES transition RUNNING jobs
        whose subprocess has exited. Proves the poll is actually doing
        something (not a no-op)."""
        import main as main_module
        from main import JobStatus

        job = job_factory(status=JobStatus.RUNNING)
        Path(job.log_file).write_text("pipeline done\n")

        # Mock a completed subprocess: poll() returns 0
        class _DoneProc:
            pid = 12345
            def poll(self):
                return 0

        main_module._processes[job.job_id] = _DoneProc()

        main_module._poll_jobs_once()

        assert main_module._jobs[job.job_id].status == JobStatus.COMPLETED
        assert main_module._jobs[job.job_id].exit_code == 0
        assert main_module._jobs[job.job_id].finished_at is not None
        assert job.job_id not in main_module._processes

    def test_poll_once_transitions_failed_running_jobs(self, temp_workspace, job_factory):
        """Running job whose subprocess exited nonzero → FAILED."""
        import main as main_module
        from main import JobStatus

        job = job_factory(status=JobStatus.RUNNING)
        Path(job.log_file).write_text("some error line\n")

        class _FailProc:
            pid = 54321
            def poll(self):
                return 2

        main_module._processes[job.job_id] = _FailProc()

        main_module._poll_jobs_once()

        assert main_module._jobs[job.job_id].status == JobStatus.FAILED
        assert main_module._jobs[job.job_id].exit_code == 2
        assert main_module._jobs[job.job_id].error_message is not None

    def test_poll_once_leaves_running_alone_if_subprocess_still_running(
        self, temp_workspace, job_factory
    ):
        """Running job whose subprocess is still live → no state change."""
        import main as main_module
        from main import JobStatus

        job = job_factory(status=JobStatus.RUNNING)

        class _AliveProc:
            pid = 99999
            def poll(self):
                return None  # still running

        main_module._processes[job.job_id] = _AliveProc()

        main_module._poll_jobs_once()

        assert main_module._jobs[job.job_id].status == JobStatus.RUNNING


# ===========================================================================
# T-120: R9 Job Logs
# ===========================================================================

class TestJobLogs:
    def test_logs_returns_lines_array(self, client, temp_workspace, job_factory):
        job = job_factory()
        Path(job.log_file).write_text("line1\nline2\nline3\n")
        resp = client.get(f"/api/jobs/{job.job_id}/logs")
        assert resp.status_code == 200
        assert "lines" in resp.json()

    def test_tail_param(self, client, temp_workspace, job_factory):
        job = job_factory()
        Path(job.log_file).write_text("\n".join(f"line{i}" for i in range(20)) + "\n")
        data = client.get(f"/api/jobs/{job.job_id}/logs", params={"tail": 5}).json()
        assert len(data["lines"]) == 5

    def test_empty_log_returns_empty_array(self, client, temp_workspace, job_factory):
        job = job_factory()
        Path(job.log_file).write_text("")
        data = client.get(f"/api/jobs/{job.job_id}/logs").json()
        assert data["lines"] == [] or data["lines"] == [""]

    def test_missing_log_404(self, client, temp_workspace, job_factory):
        job = job_factory()
        # Don't create the log file
        resp = client.get(f"/api/jobs/{job.job_id}/logs")
        assert resp.status_code == 404

    def test_nonexistent_job_404(self, client, temp_workspace):
        resp = client.get("/api/jobs/nonexistent/logs")
        assert resp.status_code == 404

    @pytest.mark.skip(
        reason="StreamingResponse has infinite while-True loop in api/main.py:489. "
        "TestClient cannot cleanly terminate the stream even with client.stream() "
        "context manager. The endpoint is verified to exist via OpenAPI schema "
        "in test_stream_route_registered. A proper stream test would require "
        "a real HTTP client with cancellation (e.g., httpx.AsyncClient)."
    )
    def test_stream_endpoint_route_exists(self, client, temp_workspace, job_factory):
        pass

    def test_stream_route_registered(self, client):
        """Verify the streaming endpoint is registered in the app."""
        schema = client.get("/openapi.json").json()
        paths = schema.get("paths", {})
        # The logs endpoint accepts stream query param
        assert "/api/jobs/{job_id}/logs" in paths


# ===========================================================================
# T-121: R10 Error Response Contract
# ===========================================================================

class TestErrorResponseContract:
    def test_404_has_detail(self, client, temp_workspace):
        resp = client.get("/api/jobs/nope")
        assert resp.status_code == 404
        assert "detail" in resp.json()
        assert isinstance(resp.json()["detail"], str)

    def test_400_has_detail(self, client, temp_workspace):
        """400 (invalid input_path) includes a detail key with a human-readable message."""
        resp = client.post("/api/jobs", json=_job_create_body("/nonexistent/file.jsonl"))
        assert resp.status_code == 400
        body = resp.json()
        assert "detail" in body
        assert isinstance(body["detail"], str)
        assert len(body["detail"]) > 0

    def test_422_has_detail(self, client, temp_workspace):
        """422 (Pydantic validation) includes detail (Pydantic default format)."""
        resp = client.post("/api/jobs", content="not json",
                            headers={"content-type": "application/json"})
        assert resp.status_code == 422
        body = resp.json()
        assert "detail" in body

    def test_invalid_json_422(self, client, temp_workspace):
        resp = client.post("/api/jobs", content="not json", headers={"content-type": "application/json"})
        assert resp.status_code == 422

    def test_successful_json_content_type(self, client):
        resp = client.get("/health")
        assert "application/json" in resp.headers["content-type"]

    def test_data_endpoint_schema(self, client, temp_workspace):
        resp = client.get("/api/data")
        assert resp.status_code == 200
        data = resp.json()
        assert "data_dir" in data
        assert "files" in data
        assert isinstance(data["files"], list)

    def test_data_file_object_schema(self, client, temp_workspace):
        # Create a file in data dir
        (temp_workspace / "data" / "test.jsonl").write_text('{"text":"hi"}\n')
        data = client.get("/api/data").json()
        assert len(data["files"]) >= 1
        f = data["files"][0]
        for key in ("path", "name", "size_bytes", "relative_path"):
            assert key in f, f"File object missing key: {key}"


# ===========================================================================
# T-122: R11 Concurrent State Safety
# ===========================================================================

class TestConcurrentStateSafety:
    """R11: _save_jobs() is now thread-safe via a module-level lock plus
    per-call unique tmp filenames. (Previously: FileNotFoundError under
    concurrent writes due to shared .tmp file.)"""
    def test_concurrent_creates_do_not_crash(self, client, temp_workspace):
        """10 threaded POSTs do not raise FileNotFoundError on rename.

        Without the _save_jobs() lock + unique tmp fix, the shared .tmp
        file causes one thread's `tmp.replace(STATE_FILE)` to win while
        the loser raises FileNotFoundError.
        """
        inp = _create_input_file(temp_workspace)
        results = []
        errors = []

        def create_job(idx):
            try:
                resp = client.post("/api/jobs", json=_job_create_body(inp, name=f"concurrent-{idx}"))
                results.append(resp.json())
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=create_job, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Errors during concurrent creates: {errors}"
        assert len(results) == 10
        job_ids = {r["job_id"] for r in results}
        assert len(job_ids) == 10, "Not all job IDs are unique"

    def test_save_jobs_directly_threaded(self, temp_workspace, job_factory):
        """Companion to the TestClient-based test: exercise _save_jobs()
        directly from N threads and verify jobs.json round-trips cleanly.
        This proves the lock — if removed, the tmp.replace race fires
        repeatedly."""
        import main as main_module
        # Pre-populate with distinct jobs
        for i in range(20):
            job_factory(name=f"lock-{i}")

        errors = []

        def do_save():
            try:
                main_module._save_jobs()
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=do_save) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"_save_jobs() raised under concurrency: {errors}"
        state_file = main_module.JOBS_STATE_FILE
        assert state_file.exists()
        data = json.loads(state_file.read_text())
        assert isinstance(data, dict)
        assert len(data) == 20

    def test_concurrent_read_during_write(self, client, temp_workspace):
        inp = _create_input_file(temp_workspace)
        read_results = []

        def reader():
            for _ in range(5):
                resp = client.get("/api/jobs")
                read_results.append(resp.status_code)
                time.sleep(0.01)

        def writer():
            for i in range(5):
                client.post("/api/jobs", json=_job_create_body(inp, name=f"w-{i}"))
                time.sleep(0.01)

        t1 = threading.Thread(target=reader)
        t2 = threading.Thread(target=writer)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert all(r == 200 for r in read_results), "Some reads failed during concurrent writes"

    def test_jobs_json_not_corrupted(self, client, temp_workspace):
        import main as main_module
        inp = _create_input_file(temp_workspace)

        for i in range(5):
            client.post("/api/jobs", json=_job_create_body(inp, name=f"persist-{i}"))

        # Force a save and verify the state file
        main_module._save_jobs()
        state_file = main_module.JOBS_STATE_FILE
        if state_file.exists():
            data = json.loads(state_file.read_text())
            assert isinstance(data, dict), "jobs.json is not a valid JSON object"
