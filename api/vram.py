"""self.curator's VRAM-lease client surface (self.ai#88).

self.curator runs NeMo Curator pipelines on the SAME 4090 self.llamolotl,
self.speak and self.sketch share. Those three are registered consumers in core's
VRAM lease registry; self.curator was not, which made it an **invisible holder**:
core's ``free_capacity()`` had no idea a curation run was resident, so it would
happily grant that VRAM to someone else and OOM the card. This module is
self.curator's leg of the lease protocol — the same wire contract self.speak and
self.sketch already serve, so core reaches all four the same way.

Two endpoints, both service-ticket gated (``api/auth.py``):

``GET /api/system/vram-state`` — scope ``system:read``
    What this pod is holding right now, for core's R6 poller to relay into the
    registry. Also carries CARD-level occupancy (``device_used_bytes`` /
    ``device_total_bytes``, self.ai#74), which is a DIFFERENT quantity from held
    and is never folded into it.

``POST /api/system/vram-release`` — scope ``system:write``
    Core asking this pod to free VRAM. Two moods, and the distinction is the
    whole point of this module:

      * **asked politely** (``force`` absent/false) — if a pipeline is running we
        answer ``denied`` and say WHY (which job, how long it has been going).
        A curation run cannot be partially unloaded: NeMo Curator holds its
        classifier weights and Ray object store for the length of the run, so
        there is no "free 4GB" it could honour. Refusing with a reason is the
        honest answer, and the broker has a first-class outcome for it
        (``ReleaseOutcome.DENIED`` leaves held known and the consumer ``steady``
        — NOT stale, which is what a silent timeout would have caused).
      * **e-stop** (``force`` true) — the admin pressed Unload All Models. We
        terminate the pipeline subprocess tree immediately and report what the
        card actually gave back. No negotiation, no partial answer.

    Core owns what happens to the job record afterwards (it requeues for the next
    window); this module's job is to get off the GPU and say so truthfully.

Measuring held
--------------
The pipeline runs in a SUBPROCESS (``main._start_job``), so the API process
cannot read its allocator. Held is resolved in strict confidence order, and a
figure we cannot stand behind is reported as ``null`` rather than guessed —
``null`` makes core's poller skip the cycle and leave the prior reading intact,
which is the honest failure (see ``vram_state_source.py`` in self.ai):

  1. **idle** — no pipeline running, so held is unambiguously ``0``.
  2. **measured** — NVML per-process accounting, summed over the pipeline's
     process tree (Ray workers are descendants, so the whole tree counts).
  3. **delta** — NVML reports compute processes we cannot attribute, because in
     a container NVML returns HOST pids while ``Popen.pid`` is namespace-local.
     Fall back to card occupancy minus the baseline captured when the job
     started. During a curator window the card is meant to be exclusively ours,
     so this is accurate in the designed case; when it is not, it OVER-reports,
     which is the safe direction for a broker (it under-grants, never over-).
  4. **unknown** — no NVML and no baseline. ``held_bytes: null``.
"""

import logging
import os
import signal
import subprocess
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from auth import require_scope

log = logging.getLogger(__name__)

router = APIRouter()


# How long to wait for a SIGTERMed pipeline tree to exit before escalating to
# SIGKILL. An e-stop is urgent by definition, so this is deliberately short —
# core's release call carries its own timeout and a slow answer becomes a
# broker-side "unknown", which is worse than a hard kill.
ESTOP_TERM_GRACE_SECONDS = float(os.environ.get("CURATOR_ESTOP_TERM_GRACE_SECONDS", 5))

# After the tree is gone, VRAM is returned by the driver asynchronously. Poll the
# card briefly so `freed_bytes` reflects reality rather than the instant we killed
# the process (a `freed_bytes` of 0 right after a successful kill would read as a
# failed release and mark us stale).
ESTOP_SETTLE_TIMEOUT_SECONDS = float(os.environ.get("CURATOR_ESTOP_SETTLE_TIMEOUT_SECONDS", 20))
ESTOP_SETTLE_POLL_SECONDS = 0.5


####################
# Injected view of what this pod is running
####################

# () -> list[(job_id, subprocess.Popen)] for every RUNNING pipeline. Injected by
# main.py at import time so this module never imports main (circular) and so
# tests can drive every branch with no real subprocess.
_running_jobs_provider: Optional[Callable[[], List[Tuple[str, subprocess.Popen]]]] = None

# (job_id, reason) -> None. Injected by main.py; called for each job an e-stop
# kills so main can settle its own job record + persist. Core decides whether the
# job is retried — this is only how curator records that it stopped.
_job_killed_callback: Optional[Callable[[str, str], None]] = None

# job_id -> device_used_bytes at the moment the job started. Populated by
# `record_job_baseline` from main._start_job; consulted by the `delta` fallback.
_job_baselines: Dict[str, int] = {}


def set_running_jobs_provider(provider) -> None:
    """Install the callable that reports running pipelines. main.py calls this."""
    global _running_jobs_provider
    _running_jobs_provider = provider


def set_job_killed_callback(callback) -> None:
    """Install the callback invoked once per job an e-stop terminates."""
    global _job_killed_callback
    _job_killed_callback = callback


def record_job_baseline(job_id: str) -> None:
    """Snapshot card occupancy as this job starts, for the `delta` attribution.

    Best-effort: with no NVML there is simply no baseline and held falls through
    to `unknown`, which is the honest answer rather than a fabricated one."""
    used, _total = read_device_occupancy()
    if used is not None:
        _job_baselines[job_id] = used


def clear_job_baseline(job_id: str) -> None:
    _job_baselines.pop(job_id, None)


def _running_jobs() -> List[Tuple[str, subprocess.Popen]]:
    if _running_jobs_provider is None:
        return []
    try:
        return list(_running_jobs_provider() or [])
    except Exception as e:
        # A broken provider must not turn into a fabricated "idle" — an idle
        # answer asserts held==0, which is exactly the over-grant we are here to
        # prevent. Re-raise so the caller resolves held as unknown.
        log.warning("vram: running-jobs provider failed (%r)", e)
        raise


####################
# NVML
####################


def _nvml():
    """The pynvml module with NVML initialised, or ``None`` if unavailable.

    Initialising per call is cheap next to the poll interval and keeps this
    correct across a driver restart, which a cached handle would not survive."""
    try:
        import pynvml
    except Exception:
        return None
    try:
        pynvml.nvmlInit()
    except Exception as e:
        log.debug("vram: nvmlInit failed (%r) — no card readings", e)
        return None
    return pynvml


def read_device_occupancy() -> Tuple[Optional[int], Optional[int]]:
    """``(device_used_bytes, device_total_bytes)`` for the card, or
    ``(None, None)`` when NVML cannot answer.

    This is CARD-level occupancy — every process on the device, ours or not
    (self.ai#74). It is never used as our held."""
    pynvml = _nvml()
    if pynvml is None:
        return (None, None)
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return (int(info.used), int(info.total))
    except Exception as e:
        log.debug("vram: device occupancy read failed (%r)", e)
        return (None, None)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _compute_process_memory() -> Optional[Dict[int, int]]:
    """``{pid: used_bytes}`` for every compute process on the card, or ``None``
    if NVML cannot enumerate them (common in containers, where the call is
    unsupported or the pids belong to the host namespace)."""
    pynvml = _nvml()
    if pynvml is None:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        procs = None
        for name in (
            "nvmlDeviceGetComputeRunningProcesses_v3",
            "nvmlDeviceGetComputeRunningProcesses_v2",
            "nvmlDeviceGetComputeRunningProcesses",
        ):
            fn = getattr(pynvml, name, None)
            if fn is None:
                continue
            try:
                procs = fn(handle)
                break
            except Exception:
                continue
        if procs is None:
            return None
        used: Dict[int, int] = {}
        for p in procs:
            mem = getattr(p, "usedGpuMemory", None)
            # NVML reports None for a process whose usage it cannot read (MIG,
            # permissions). Skip it rather than counting it as 0.
            if isinstance(mem, int):
                used[int(p.pid)] = mem
        return used
    except Exception as e:
        log.debug("vram: compute-process enumeration failed (%r)", e)
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


####################
# Process tree
####################


def _proc_parent(pid: int) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    # comm can contain spaces and parens; ppid is the field after the state char,
    # which follows the LAST ')'.
    close = data.rfind(b")")
    if close == -1:
        return None
    parts = data[close + 2 :].split()
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def process_tree(roots: Set[int]) -> Set[int]:
    """``roots`` plus every descendant currently on /proc.

    Ray runs the actual GPU work in worker processes spawned under the pipeline
    subprocess, so attributing only the root pid would under-report held — the
    dangerous direction."""
    tree = set(roots)
    try:
        pids = [int(name) for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return tree

    parents = {pid: _proc_parent(pid) for pid in pids}
    # Walk to a fixed point: a descendant may be listed before its parent.
    changed = True
    while changed:
        changed = False
        for pid, ppid in parents.items():
            if pid not in tree and ppid in tree:
                tree.add(pid)
                changed = True
    return tree


####################
# Held resolution
####################


class HeldReading(BaseModel):
    """One resolved answer to "how much of the card is ours right now"."""

    held_bytes: Optional[int]
    # How we know. Never omitted — a consumer of this endpoint should be able to
    # tell a certain 0 (`idle`) from an inferred one.
    attribution: str
    detail: Optional[str] = None


def resolve_held() -> HeldReading:
    """Current held VRAM, by the confidence ladder in the module docstring."""
    try:
        running = _running_jobs()
    except Exception:
        return HeldReading(
            held_bytes=None,
            attribution="unknown",
            detail="could not determine whether a pipeline is running",
        )

    # 1. Idle — certain.
    if not running:
        return HeldReading(held_bytes=0, attribution="idle", detail="no pipeline running")

    root_pids = {p.pid for _job_id, p in running if p is not None and p.pid}

    # 2. Measured — NVML per-process, over the whole tree.
    per_process = _compute_process_memory()
    if per_process:
        tree = process_tree(root_pids)
        mine = {pid: mem for pid, mem in per_process.items() if pid in tree}
        if mine:
            return HeldReading(
                held_bytes=sum(mine.values()),
                attribution="measured",
                detail=f"{len(mine)} compute process(es) in the pipeline tree",
            )

    # 3. Delta — NVML sees the card but not our pids (container pid namespace).
    used, _total = read_device_occupancy()
    baselines = [_job_baselines[job_id] for job_id, _p in running if job_id in _job_baselines]
    if used is not None and baselines:
        # Earliest baseline across the running jobs: everything that appeared on
        # the card since the first of them started is attributed to us.
        return HeldReading(
            held_bytes=max(0, used - min(baselines)),
            attribution="delta",
            detail=(
                "NVML could not attribute per-process usage (container pid "
                "namespace); reporting card occupancy above this job's start "
                "baseline, which over-reports if another tenant loaded meanwhile"
            ),
        )

    # 4. Unknown — say so.
    return HeldReading(
        held_bytes=None,
        attribution="unknown",
        detail="a pipeline is running but its VRAM could not be attributed",
    )


####################
# GET /api/system/vram-state
####################


class VramStateResponse(BaseModel):
    # `ok` when held is a real figure, `unknown` when it could not be resolved,
    # `no_gpu` when there is no card at all. Core reads held, not status — the
    # tri-state exists so a human reading the endpoint can tell them apart.
    status: str
    held_bytes: Optional[int] = None
    held_attribution: str
    held_detail: Optional[str] = None
    device_used_bytes: Optional[int] = None
    device_total_bytes: Optional[int] = None
    # Emitted so core's poller can read the card total off any consumer
    # (self.ai#74 treats total_capacity_bytes as the device total).
    total_capacity_bytes: Optional[int] = None
    running_job_ids: List[str] = Field(default_factory=list)


@router.get("/api/system/vram-state", response_model=VramStateResponse)
def vram_state(_auth=Depends(require_scope("system:read"))) -> VramStateResponse:
    """This pod's self-reported VRAM state (core's R6 poller reads this)."""
    reading = resolve_held()
    used, total = read_device_occupancy()

    try:
        running_ids = [job_id for job_id, _p in _running_jobs()]
    except Exception:
        running_ids = []

    if total is None and used is None:
        status = "no_gpu" if reading.attribution == "idle" else "unknown"
    elif reading.held_bytes is None:
        status = "unknown"
    else:
        status = "ok"

    return VramStateResponse(
        status=status,
        held_bytes=reading.held_bytes,
        held_attribution=reading.attribution,
        held_detail=reading.detail,
        device_used_bytes=used,
        device_total_bytes=total,
        total_capacity_bytes=total,
        running_job_ids=running_ids,
    )


####################
# POST /api/system/vram-release
####################


class VramReleaseRequest(BaseModel):
    target_bytes: int = 0
    timeout_seconds: float = 30.0
    # The e-stop switch. Absent/false is the polite ask, which a running pipeline
    # refuses; true is Admin > System > Unload All Models and is not negotiable.
    force: bool = False


class VramReleaseResponse(BaseModel):
    # `released` / `partial` are core's confirmed-release vocabulary; `denied` is
    # a real refusal (core keeps our held known and leaves us `steady`, not
    # stale). We never answer `busy` — a refusal we can explain is strictly more
    # useful than one core has to treat as an unknown.
    status: str
    freed_bytes: int = 0
    reason: str
    cancelled_job_ids: List[str] = Field(default_factory=list)


def _terminate_tree(proc: subprocess.Popen, grace: float) -> None:
    """SIGTERM the pipeline's process group, escalate to SIGKILL after ``grace``.

    Signals the GROUP, not just the root: Ray leaves worker processes behind that
    would keep holding VRAM if only the parent died — the exact half-released
    card the "confirmed or nothing" bar exists to prevent. Falls back to signalling
    the single process when there is no group to signal (e.g. the process was not
    started as a session leader)."""
    def _signal(sig) -> bool:
        try:
            os.killpg(os.getpgid(proc.pid), sig)
            return True
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.send_signal(sig)
                return True
            except Exception:
                return False

    _signal(signal.SIGTERM)
    try:
        proc.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    except Exception:
        return

    log.warning("vram: pipeline pid %s ignored SIGTERM after %.1fs — SIGKILL", proc.pid, grace)
    _signal(signal.SIGKILL)
    try:
        proc.wait(timeout=grace)
    except Exception:
        pass


def _settle_freed(before: Optional[int], deadline: float) -> int:
    """How much the card actually gave back, polling until it stops dropping.

    The driver reclaims asynchronously, so reading occupancy the instant after a
    kill under-reports — and an under-reported ``freed_bytes`` reads to core as a
    release that did not land."""
    if before is None:
        return 0
    freed = 0
    while time.monotonic() < deadline:
        used, _total = read_device_occupancy()
        if used is None:
            break
        freed = max(freed, before - used)
        if used <= 0 or freed > 0:
            # Occupancy has started dropping; give it one more short beat to
            # finish rather than returning the first partial figure.
            time.sleep(ESTOP_SETTLE_POLL_SECONDS)
            used2, _t = read_device_occupancy()
            if used2 is not None:
                freed = max(freed, before - used2)
            break
        time.sleep(ESTOP_SETTLE_POLL_SECONDS)
    return max(0, freed)


@router.post("/api/system/vram-release", response_model=VramReleaseResponse)
def vram_release(
    req: VramReleaseRequest,
    _auth=Depends(require_scope("system:write")),
) -> VramReleaseResponse:
    """Free VRAM on core's request — politely refusable, unless it is the e-stop."""
    try:
        running = _running_jobs()
    except Exception as e:
        # We cannot tell whether we are holding anything. Refusing is wrong (it
        # asserts we are busy) and confirming is worse (it asserts we freed
        # something). Deny WITH the reason: core keeps our last known held and
        # leaves us steady, and the poller will correct us on its next cycle.
        return VramReleaseResponse(
            status="denied",
            freed_bytes=0,
            reason=f"cannot determine pipeline state ({e!r}); refusing to claim a release",
        )

    if not running:
        # Nothing resident. This is a real, confirmed release of nothing.
        return VramReleaseResponse(
            status="released",
            freed_bytes=0,
            reason="no curation pipeline is running; this pod holds no VRAM",
        )

    if not req.force:
        # THE POLITE REFUSAL. A NeMo Curator run holds its classifier weights and
        # Ray object store for the whole run — there is no partial unload it
        # could honour, so naming that plainly is the useful answer.
        now = time.time()
        described = []
        for job_id, _proc in running:
            started = _job_start_times.get(job_id)
            if started is not None:
                described.append(f"{job_id} (running {int(now - started)}s)")
            else:
                described.append(job_id)
        return VramReleaseResponse(
            status="denied",
            freed_bytes=0,
            reason=(
                "curation pipeline in progress: "
                + ", ".join(described)
                + ". A NeMo Curator run holds its models and Ray object store for the "
                "length of the run and cannot partially unload. Cancel the job, wait "
                "for the curator window to end, or force via the e-stop."
            ),
        )

    # --- e-stop: no negotiation.
    before, _total = read_device_occupancy()
    killed: List[str] = []
    for job_id, proc in running:
        if proc is None:
            continue
        log.warning("vram: e-stop terminating curation job %s (pid %s)", job_id, proc.pid)
        _terminate_tree(proc, ESTOP_TERM_GRACE_SECONDS)
        killed.append(job_id)
        clear_job_baseline(job_id)
        if _job_killed_callback is not None:
            try:
                _job_killed_callback(job_id, "Terminated by VRAM e-stop (Unload All Models)")
            except Exception as e:
                log.error("vram: e-stop callback failed for job %s (%r)", job_id, e)

    freed = _settle_freed(before, time.monotonic() + ESTOP_SETTLE_TIMEOUT_SECONDS)

    return VramReleaseResponse(
        status="released",
        freed_bytes=freed,
        reason=f"e-stop: terminated {len(killed)} running curation pipeline(s)",
        cancelled_job_ids=killed,
    )


# job_id -> monotonic-ish wall start time, for the refusal reason. Populated by
# main._start_job via `record_job_baseline`'s sibling below so the polite refusal
# can say how long the run has been going.
_job_start_times: Dict[str, float] = {}


def record_job_start(job_id: str) -> None:
    """Note when a pipeline started, for the refusal reason and the delta
    baseline. Called by main._start_job."""
    _job_start_times[job_id] = time.time()
    record_job_baseline(job_id)


def clear_job_start(job_id: str) -> None:
    _job_start_times.pop(job_id, None)
    clear_job_baseline(job_id)
