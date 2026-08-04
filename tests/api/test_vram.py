"""self.curator's VRAM-lease client surface (api/vram.py, self.ai#88).

The behaviour under test is the contract core's broker depends on:

  * held is never GUESSED — an idle pod reports a certain 0, an unattributable
    pipeline reports ``null``, and nothing in between fabricates a figure;
  * a polite release request against a running pipeline is REFUSED WITH A REASON
    (``denied``), not stalled into a timeout — the broker keeps our held known
    and leaves us ``steady`` rather than marking us stale;
  * the e-stop (``force``) terminates the pipeline tree and reports what it
    actually freed.
"""

import re
import subprocess
import sys
import time

import pytest

import main as main_module
import vram
from selfai_conftest import TEST_SERVICE_AUTH_SECRET, mint_test_ticket

STATE_URL = "/api/system/vram-state"
RELEASE_URL = "/api/system/vram-release"


@pytest.fixture()
def clean_vram_hooks():
    """Restore api/vram.py's injected module state after each test."""
    provider = vram._running_jobs_provider
    callback = vram._job_killed_callback
    baselines = dict(vram._job_baselines)
    starts = dict(vram._job_start_times)
    yield
    vram._running_jobs_provider = provider
    vram._job_killed_callback = callback
    vram._job_baselines.clear()
    vram._job_baselines.update(baselines)
    vram._job_start_times.clear()
    vram._job_start_times.update(starts)


class _FakeProc:
    """A Popen stand-in for tests that never actually terminate anything."""

    def __init__(self, pid=424242):
        self.pid = pid


def _running(monkeypatch, jobs):
    monkeypatch.setattr(vram, "_running_jobs_provider", lambda: jobs)


def _no_nvml(monkeypatch):
    monkeypatch.setattr(vram, "_compute_process_memory", lambda: None)
    monkeypatch.setattr(vram, "read_device_occupancy", lambda: (None, None))


# ── held resolution ─────────────────────────────────────────────


class TestResolveHeld:
    def test_idle_is_a_certain_zero(self, monkeypatch, clean_vram_hooks):
        _running(monkeypatch, [])
        _no_nvml(monkeypatch)

        reading = vram.resolve_held()

        assert reading.held_bytes == 0
        assert reading.attribution == "idle"

    def test_measured_sums_the_whole_pipeline_tree(self, monkeypatch, clean_vram_hooks):
        """Ray workers are descendants of the pipeline subprocess — attributing
        only the root pid would UNDER-report held, the direction that over-grants
        the card."""
        _running(monkeypatch, [("job-a", _FakeProc(pid=100))])
        monkeypatch.setattr(vram, "process_tree", lambda roots: {100, 101, 102})
        monkeypatch.setattr(
            vram,
            "_compute_process_memory",
            lambda: {100: 1_000, 101: 2_000, 102: 4_000, 999: 8_000},
        )

        reading = vram.resolve_held()

        assert reading.held_bytes == 7_000  # 999 is somebody else's process
        assert reading.attribution == "measured"

    def test_delta_fallback_when_nvml_cannot_attribute_our_pids(
        self, monkeypatch, clean_vram_hooks
    ):
        """In a container NVML reports HOST pids while Popen.pid is namespace
        local, so nothing matches. Fall back to occupancy above the baseline
        captured when the job started."""
        _running(monkeypatch, [("job-a", _FakeProc(pid=100))])
        monkeypatch.setattr(vram, "_compute_process_memory", lambda: {77777: 9_000})
        monkeypatch.setattr(vram, "read_device_occupancy", lambda: (12_000, 24_000))
        vram._job_baselines["job-a"] = 2_000

        reading = vram.resolve_held()

        assert reading.held_bytes == 10_000
        assert reading.attribution == "delta"

    def test_delta_uses_the_earliest_baseline_across_running_jobs(
        self, monkeypatch, clean_vram_hooks
    ):
        _running(
            monkeypatch,
            [("job-a", _FakeProc(pid=100)), ("job-b", _FakeProc(pid=200))],
        )
        monkeypatch.setattr(vram, "_compute_process_memory", lambda: None)
        monkeypatch.setattr(vram, "read_device_occupancy", lambda: (12_000, 24_000))
        vram._job_baselines["job-a"] = 2_000
        vram._job_baselines["job-b"] = 5_000

        assert vram.resolve_held().held_bytes == 10_000

    def test_delta_never_goes_negative(self, monkeypatch, clean_vram_hooks):
        _running(monkeypatch, [("job-a", _FakeProc(pid=100))])
        monkeypatch.setattr(vram, "_compute_process_memory", lambda: None)
        monkeypatch.setattr(vram, "read_device_occupancy", lambda: (1_000, 24_000))
        vram._job_baselines["job-a"] = 5_000

        assert vram.resolve_held().held_bytes == 0

    def test_unattributable_is_null_not_a_guess(self, monkeypatch, clean_vram_hooks):
        """No NVML and no baseline: say we don't know. A fabricated 0 here is the
        exact over-grant this whole surface exists to prevent."""
        _running(monkeypatch, [("job-a", _FakeProc(pid=100))])
        _no_nvml(monkeypatch)

        reading = vram.resolve_held()

        assert reading.held_bytes is None
        assert reading.attribution == "unknown"

    def test_broken_provider_is_unknown_not_idle(self, monkeypatch, clean_vram_hooks):
        def _boom():
            raise RuntimeError("job table unreadable")

        monkeypatch.setattr(vram, "_running_jobs_provider", _boom)

        reading = vram.resolve_held()

        assert reading.held_bytes is None
        assert reading.attribution == "unknown"


class TestProcessTree:
    def test_collects_descendants_of_this_process(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            tree = vram.process_tree({child.pid})
            assert child.pid in tree
        finally:
            child.kill()
            child.wait(timeout=10)

    def test_unknown_root_yields_just_itself(self):
        assert vram.process_tree({999_999_999}) == {999_999_999}


# ── GET /api/system/vram-state ───────────────────────────────────


class TestVramState:
    def test_idle_pod_reports_zero_held(self, client, monkeypatch, clean_vram_hooks):
        _running(monkeypatch, [])
        _no_nvml(monkeypatch)

        body = client.get(STATE_URL).json()

        assert body["held_bytes"] == 0
        assert body["held_attribution"] == "idle"
        assert body["running_job_ids"] == []

    def test_reports_card_occupancy_separately_from_held(
        self, client, monkeypatch, clean_vram_hooks
    ):
        """device_used_bytes is the WHOLE card (self.ai#74) — every process on
        it, ours or not. It must never be folded into our held."""
        _running(monkeypatch, [])
        monkeypatch.setattr(vram, "_compute_process_memory", lambda: None)
        monkeypatch.setattr(vram, "read_device_occupancy", lambda: (18_000, 24_000))

        body = client.get(STATE_URL).json()

        assert body["held_bytes"] == 0
        assert body["device_used_bytes"] == 18_000
        assert body["device_total_bytes"] == 24_000
        assert body["total_capacity_bytes"] == 24_000

    def test_unattributable_reports_null_held_and_unknown_status(
        self, client, monkeypatch, clean_vram_hooks
    ):
        _running(monkeypatch, [("job-a", _FakeProc())])
        monkeypatch.setattr(vram, "_compute_process_memory", lambda: None)
        monkeypatch.setattr(vram, "read_device_occupancy", lambda: (18_000, 24_000))

        body = client.get(STATE_URL).json()

        assert body["held_bytes"] is None
        assert body["status"] == "unknown"
        assert body["running_job_ids"] == ["job-a"]

    def test_requires_system_read_scope(self, client):
        res = client.get(
            STATE_URL,
            headers={"X-Selfai-Ticket": mint_test_ticket(scope="jobs:read")},
        )
        assert res.status_code == 403


# ── POST /api/system/vram-release ────────────────────────────────


class TestPoliteRelease:
    def test_idle_pod_confirms_a_release_of_nothing(
        self, client, monkeypatch, clean_vram_hooks
    ):
        _running(monkeypatch, [])
        _no_nvml(monkeypatch)

        body = client.post(RELEASE_URL, json={"target_bytes": 8_000_000_000}).json()

        assert body["status"] == "released"
        assert body["freed_bytes"] == 0

    def test_running_pipeline_is_refused_with_a_reason(
        self, client, monkeypatch, clean_vram_hooks
    ):
        """The headline behaviour: asked politely, curator says no and says why.
        `denied` (not `busy`/timeout) is what keeps core's registry showing our
        held as known and our lease_state as steady rather than stale."""
        _running(monkeypatch, [("job-a", _FakeProc())])
        _no_nvml(monkeypatch)
        vram._job_start_times["job-a"] = time.time() - 90

        body = client.post(RELEASE_URL, json={"target_bytes": 8_000_000_000}).json()

        assert body["status"] == "denied"
        assert body["freed_bytes"] == 0
        assert "job-a" in body["reason"]
        # The elapsed time is part of the reason — an operator reading this
        # should be able to judge how long the run still needs.
        assert re.search(r"running (89|90)s", body["reason"]), body["reason"]
        assert body["cancelled_job_ids"] == []

    def test_unknowable_state_denies_rather_than_claiming_a_release(
        self, client, monkeypatch, clean_vram_hooks
    ):
        def _boom():
            raise RuntimeError("job table unreadable")

        monkeypatch.setattr(vram, "_running_jobs_provider", _boom)

        body = client.post(RELEASE_URL, json={"target_bytes": 1}).json()

        assert body["status"] == "denied"
        assert body["freed_bytes"] == 0

    def test_requires_system_write_scope(self, client):
        res = client.post(
            RELEASE_URL,
            json={"target_bytes": 1},
            headers={"X-Selfai-Ticket": mint_test_ticket(scope="system:read")},
        )
        assert res.status_code == 403


class TestEstopRelease:
    def test_force_terminates_the_pipeline_and_reports_what_it_freed(
        self, client, monkeypatch, clean_vram_hooks
    ):
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        try:
            _running(monkeypatch, [("job-a", proc)])
            monkeypatch.setattr(vram, "_compute_process_memory", lambda: None)
            # Card gives 6GB back once the tree is gone.
            occupancy = iter([(10_000_000_000, 24_000_000_000)])

            def _occupancy():
                try:
                    return next(occupancy)
                except StopIteration:
                    return (4_000_000_000, 24_000_000_000)

            monkeypatch.setattr(vram, "read_device_occupancy", _occupancy)

            body = client.post(
                RELEASE_URL, json={"target_bytes": 1, "force": True}
            ).json()

            assert body["status"] == "released"
            assert body["cancelled_job_ids"] == ["job-a"]
            assert body["freed_bytes"] == 6_000_000_000
            assert proc.poll() is not None, "e-stop left the pipeline running"
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

    def test_force_settles_the_job_record_as_cancelled(
        self, client, monkeypatch, temp_workspace, clean_vram_hooks, job_factory
    ):
        """An e-stop is an operator taking the GPU back, not a pipeline fault —
        so the record is CANCELLED, and self.ai requeues its own row for the next
        curator window."""
        job = job_factory(status=main_module.JobStatus.RUNNING)
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        try:
            main_module._processes[job.job_id] = proc
            _running(monkeypatch, [(job.job_id, proc)])
            _no_nvml(monkeypatch)

            body = client.post(
                RELEASE_URL, json={"target_bytes": 1, "force": True}
            ).json()

            assert body["status"] == "released"
            settled = main_module._jobs[job.job_id]
            assert settled.status == main_module.JobStatus.CANCELLED
            assert "e-stop" in (settled.error_message or "").lower()
            assert job.job_id not in main_module._processes
        finally:
            main_module._processes.pop(job.job_id, None)
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

    def test_force_on_an_idle_pod_is_a_no_op_release(
        self, client, monkeypatch, clean_vram_hooks
    ):
        _running(monkeypatch, [])
        _no_nvml(monkeypatch)

        body = client.post(RELEASE_URL, json={"target_bytes": 1, "force": True}).json()

        assert body["status"] == "released"
        assert body["cancelled_job_ids"] == []


def test_release_is_unreachable_without_a_ticket(client):
    res = client.post(RELEASE_URL, json={"target_bytes": 1}, headers={"X-Selfai-Ticket": ""})
    assert res.status_code == 401
    assert TEST_SERVICE_AUTH_SECRET not in res.text
