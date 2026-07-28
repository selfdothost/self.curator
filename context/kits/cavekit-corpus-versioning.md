---
created: "2026-07-18"
last_edited: "2026-07-18"
---

# Cavekit: self.corpus Versioning — Nessie/Iceberg Registration for Curated Datasets

## Scope

Closes out `self.curator#3` ("Wire self.curator's datasets/checkpoints into
self.corpus (LakeFS + Nessie)"). The LakeFS blob-commit half of this issue is
already merged: `api/corpus.py`'s `commit_job_output(job_id, pipeline_name,
output_path)` uploads a completed job's output files to a LakeFS repo/branch
and commits them via the native `lakefs` Python client, and it **is already
being called** — unconditionally, for every job — from `api/main.py`'s
`_poll_jobs_once()`. This kit's real scope is the missing half: **Nessie/
Iceberg table registration**, so committed Parquet output becomes queryable
via SQL (Trino/Spark/DuckDB) instead of only blob-browsable through LakeFS.

**Note on wiring status (grounding this kit's scoping call):** `commit_job_output`
is not dangling plumbing. `api/main.py:305-308` calls it directly inside the
`RUNNING -> COMPLETED` transition of `_poll_jobs_once()`:

```python
else:
    from corpus import commit_job_output

    job.lakefs_commit_id = commit_job_output(
        job.job_id, job.name, job.output_path
    )
```

This fires for every successfully completed job regardless of pipeline
composition or `output_format` — there is no separate "dataset" vs. generic
"job output" code path today. That means R1-R3 below are about *adding* the
Nessie half and *protecting* the existing LakeFS call site, not building new
LakeFS wiring from scratch.

**Note on datasets vs. checkpoints:** the issue title names both, but
self.curator's current pipeline (a NeMo Curator text-curation wrapper —
filters, modifiers, dedup workflows, JSONL/Parquet writers) has **no
checkpoint-producing stage**. A repo-wide grep for "checkpoint" under `api/`
and `curator/` turns up only unrelated hits (a histogram filter's parameter
name, and NeMo ASR's pretrained-checkpoint load path) — nothing that emits a
model checkpoint as job output. Checkpoints are self.llamolotl's future
concern per `self.ai#29`'s umbrella framing (KB -> curation -> dataset ->
training -> model), not something to build speculative branching for here.
R2 makes that call explicit so a future reader doesn't mistake the omission
for an oversight.

## Requirements

### R1: Nessie/Iceberg Table Registration After LakeFS Commit

**Description:** After `commit_job_output()` successfully commits a job's
Parquet output to LakeFS, register that same output as an Iceberg table in
Nessie's catalog, scoped to a self.curator namespace, so it is queryable via
SQL without manual registration. This is the acceptance criterion in
`self.curator#3` that reads: "At least one self.curator Parquet output is
registered as a Nessie/Iceberg table, queryable end-to-end from a SQL
engine."

**Acceptance Criteria:**
- [ ] A new function exists (e.g. `register_nessie_table(job_id, pipeline_name, output_path, lakefs_commit_id)`), living either in `api/corpus.py` alongside `commit_job_output` or in a new sibling module (e.g. `api/nessie.py`) that mirrors `corpus.py`'s existing `is_configured()` / soft-fail / best-effort structure
- [ ] Registration is attempted only when the job's `output_format` is `"parquet"` — JSONL output has no Iceberg registration path in this kit; for JSONL jobs the function is a documented no-op (logged at `info`, not `warning`)
- [ ] Registration creates (or, on a schema-compatible append, updates) an Iceberg table under a namespace scoped to self.curator (e.g. `self_curator.<pipeline_name>` or `self_curator.datasets`) in Nessie's REST catalog
- [ ] The Iceberg table's data files reference the LakeFS-committed object location (the same physical Parquet bytes `commit_job_output` already uploaded), not a second duplicated copy written by the registration step
- [ ] A SQL query against the registered table via a SQL engine (DuckDB with the Iceberg REST catalog extension, or another documented equivalent) returns the same row count as the source Parquet file(s)
- [ ] Registration failure is soft-fail, matching `commit_job_output`'s posture: it must never fail or roll back the already-successful LakeFS commit, must log the exception, and must not raise out of the poll loop
- [ ] Registration is gated by its own `is_configured()`-equivalent check (e.g. `SELF_CORPUS_NESSIE_*` env vars), independently disableable from the LakeFS half — a deployment can have LakeFS committing without Nessie registration enabled, and vice versa is a config error worth logging but not crashing on
- [ ] An explicit test proves a JSONL-only job produces a LakeFS commit but zero Nessie registration attempts

**Dependencies:** none internal to this kit; external dependency on Nessie endpoint availability for end-to-end (non-mocked) testing — see R4
**Cross-reference:** self.ai's `context/kits/cavekit-curator-pipeline-integration.md` R8 (IO Format Matrix) is the authority on which `output_format` values exist and how they're produced; this kit's AC2 keys off that same field rather than re-deriving it.

### R2: Datasets vs. Checkpoints — Explicit Non-Scope for Checkpoints

**Description:** Document and hold the line that this kit's Nessie work is
dataset-only. self.curator has no checkpoint-producing capability today (see
Scope note above), so no checkpoint-specific commit path, prefix, or table
registration should be built speculatively against a capability that doesn't
exist yet.

**Acceptance Criteria:**
- [ ] `commit_job_output`'s existing LakeFS object prefix (`self.curator/{job_id}/...`) and this kit's new Nessie namespace (R1) are documented as dataset-only for the current self.curator pipeline
- [ ] No checkpoint-specific branch, prefix, or Nessie registration path is added in this kit's implementation
- [ ] If/when self.curator (or a future self.llamolotl integration point) gains a checkpoint-producing stage, the design note here is explicit that checkpoints get a distinct LakeFS prefix (e.g. `self.curator/checkpoints/{job_id}/...`) and are **not** registered in Nessie/Iceberg — checkpoints are binary blobs, not tabular data; Iceberg registration per R1 is for Parquet datasets only
- [ ] A one-line comment or docstring note in whatever module implements R1 states that checkpoint handling is out of scope and points to a future kit, so a future contributor doesn't graft checkpoint logic onto the dataset registration function by accident

**Dependencies:** none
**Cross-reference:** `self.ai#29` (umbrella "KB -> curation -> dataset -> training -> model" issue) frames checkpoints as downstream of self.curator, produced by training (self.llamolotl), not by self.curator itself.

### R3: commit_job_output Call-Site Regression Coverage

**Description:** `commit_job_output()` is already wired into
`_poll_jobs_once()` and fires unconditionally on every successful job
completion (see Scope note). This requirement is regression coverage, not
new wiring: protect the existing call site, and require that R1's new Nessie
registration call is added to the *same* site rather than left as a
separately-invoked, easy-to-forget path.

**Acceptance Criteria:**
- [ ] A test exercises `_poll_jobs_once()` (per the direct-invocation pattern established in self.ai's `cavekit-curator-api-contract.md` R13) with a mocked successful subprocess and asserts `commit_job_output` is called exactly once with `(job.job_id, job.name, job.output_path)`
- [ ] A test asserts `commit_job_output` is **not** called when the job's subprocess exits nonzero (the `FAILED` transition)
- [ ] A test asserts `job.lakefs_commit_id` is populated from `commit_job_output`'s return value on success, and remains `None` when `commit_job_output` returns `None` (not-configured / soft-fail case)
- [ ] R1's Nessie registration call is added inside the same `else` branch of `_poll_jobs_once()` immediately after (or alongside) the existing `commit_job_output` call — not a separately-scheduled task, not a second poll loop
- [ ] A test asserts the Nessie registration function is called with the `lakefs_commit_id` returned by `commit_job_output` (so the Iceberg table's provenance metadata can reference the exact LakeFS commit it was registered from)

**Dependencies:** existing test infra fixtures per self.ai's `cavekit-curator-test-infra.md` R2 (TestClient / job state factory) and R3 (markers)
**Cross-reference:** this requirement exists because this kit's own commissioning prompt explicitly asked "is `commit_job_output` actually called anywhere yet, or does it exist but sit unwired." The answer, confirmed by reading `api/main.py:298-309`, is: it is wired and called unconditionally. R3 turns that finding into a regression test so a future poll-loop refactor can't silently drop the call.

### R4: LakeFS/Nessie Credentials — Dependency Status

**Description:** self.curator's own write path is soft-disabled in
production today, for reasons more specific than the `corpus.py` docstring
states. Document the actual current state and define a path to build/test
R1-R3 without waiting on it.

**Acceptance Criteria:**
- [ ] Kit prose (this file) states plainly: as of 2026-07-18, `selfshipyard/self.corpus/gitlab-profile#2` — "Provision Data's LakeFS user + credentials + self-ai repo (unblocks self.curator#3)" — is **open**, with no delivery/resolution comment. It requests a captain-scoped `self-ai` LakeFS user, `Writers`-tier credentials, and the `self-ai` LakeFS repository via the `acl` sidecar.
- [ ] Kit prose states plainly: `self.ai/self.ai`'s `manifests/external-secrets/curator.yaml` currently ships `data: []` — self.curator's own `SELF_CORPUS_LAKEFS_*` env vars are **not populated** in the deployed curator container. `corpus.is_configured()` returns `False` in production today, so `commit_job_output` is presently a no-op skip on every real job run, and any R1 Nessie call would be too.
- [ ] Kit prose distinguishes this from `self.ai/self.ai` core's **separate** LakeFS connection (`manifests/external-secrets/corpus.yaml`, secret path `selfshipyard/selfai/self.ai/corpus`, wired into the `selfai-api` deployment, not the curator deployment). That connection exists for a different purpose — public Knowledge Base repo creation on `self.ai/self.ai#32` — and does not satisfy `self.curator#3`'s own credential requirement. The two were briefly conflated (a credential previously lived at `secret/selfshipyard/selfai/self.curator/corpus` but was "never actually consumed by core" and got moved to core's own path on 2026-07-11) — the manifest's own comments narrate this, worth reading directly in `manifests/external-secrets/{corpus,curator}.yaml` for the full history.
- [ ] Kit prose flags a documentation gap found while confirming this: both `external-secrets/curator.yaml` and `curator/10-deployment.yaml` (in `self.ai/self.ai`) cite `selfshipyard/selfai/gitlab-profile:context/treasuremaps/2026-07-11-selfai-corpus-connections.md`, but that file does not exist in the `selfai/gitlab-profile` repo as of this kit's writing (checked via the repository tree API against `main`). Named here as an open gap, not a blocker for this kit's code work.
- [ ] A local/dev integration test path for R1-R3 is defined that does **not** require the production credential grant: point `SELF_CORPUS_LAKEFS_*` and `SELF_CORPUS_NESSIE_*` at a disposable LakeFS + Nessie stack (self.corpus's own dev tooling, or a throwaway docker-compose pair) with test-scoped credentials, so this kit's requirements can be built and CI-tested before `#2` resolves
- [ ] Explicitly out of scope for this kit: threading delivered production credentials into `manifests/external-secrets/curator.yaml`'s currently-empty `data: []` block and the curator deployment's env — that manifest lives in `self.ai/self.ai`, not `self.curator`, and is a follow-up task once `#2` resolves

**Dependencies:** none (documentation/tracking requirement); blocks production activation of R1-R3, does not block building/testing them
**Cross-reference:** `selfshipyard/self.corpus/gitlab-profile#2`; `self.ai/self.ai` repo's `manifests/external-secrets/corpus.yaml` and `manifests/external-secrets/curator.yaml`; `self.curator`'s `api/corpus.py` module docstring (the source of the original, now slightly stale, dependency note)

## Out of Scope

- **Reciprocal cross-reference on Data's persona doc** (`self.crew/crew/captains/data/persona.md`) — this is `self.curator#3`'s acceptance criterion #4, but the file lives in the `self.crew` repo, not `self.curator`. Not actionable from this kit; tracked against the issue directly.
- **Provisioning the LakeFS user/credentials themselves** — that's `selfshipyard/self.corpus/gitlab-profile#2`, on giles's side of the fence, not a self.curator code change.
- **Threading delivered credentials into `self.ai/self.ai`'s manifests** once `#2` resolves — that repo's `manifests/` tree, not this one (see R4's last AC).
- **self.llamolotl checkpoint wiring** — no checkpoint-producing capability exists in or is planned for self.curator's own pipeline; see R2.
- **self.UI's "Knowledge" RAG feature / `_finalize_curator_job()`** — explicitly called out as a separate, complementary concern in `self.curator#3`'s own issue body ("query-time retrieval, not durable versioning"). Not touched here.
- **Nessie catalog schema conventions beyond a first working namespace** — final namespace/table naming is "Data's own call" per the issue text and may evolve; R1 picks a reasonable working default, not a locked-in final schema.
- **Nessie/LakeFS/Garage S3 deployment or operations** — self.corpus's own already-live infrastructure; consumed, not built or operated here.
- **Any change to self.curator's pipeline internals beyond adding the LakeFS/Nessie write path** — explicitly out of scope per the issue body.

## Cross-References

- See also (self.ai/self.ai repo): `context/kits/cavekit-curator-pipeline-integration.md` — R8 (IO Format Matrix) is the authority on `output_format` values this kit's R1 depends on; R1 (Config Round-Trip) governs how `output_format` reaches the running job in the first place.
- See also (self.ai/self.ai repo): `context/kits/cavekit-curator-api-contract.md` — R13 (`_poll_jobs_once` direct invocation) is the test pattern R3 reuses; R9 (Job Logs / poll behavior) documents the surrounding poll-loop contract.
- `api/corpus.py` (this repo) — the existing LakeFS blob-commit half; R1's new function should live alongside or beside it, following its `is_configured()` / soft-fail conventions.
- `api/main.py:298-309` (this repo) — the `_poll_jobs_once()` call site this kit's R3 protects and R1's new call joins.
- `selfshipyard/self.corpus/gitlab-profile#2` — "Provision Data's LakeFS user + credentials + self-ai repo (unblocks self.curator#3)", open, unresolved as of this kit.
- `selfshipyard/selfai/self.ai#29` — umbrella "version-control the self.ai lineage" issue this work is a slice of.
- `selfshipyard/gitlab-profile:context/treasuremaps/2026-07-06-self-corpus-data-versioning.md` — the "one repo per captain" convention and self.corpus stack description this kit builds against.
- `self.corpus/lakefs:src/README.md` — the `acl` sidecar mechanics referenced by `#2`.

## Changes

- 2026-07-18: Initial kit. Grounded directly in `api/corpus.py` (read in
  full) and `api/main.py`'s `_poll_jobs_once()` (confirmed `commit_job_output`
  is already wired and called unconditionally on every successful job — not
  dangling plumbing). Confirmed no checkpoint-producing capability exists in
  self.curator's current pipeline (repo-wide grep). Confirmed via GitLab API
  that `self.corpus/gitlab-profile#2` (LakeFS credential provisioning) is
  still open with no resolution comment, and that `self.ai/self.ai`'s
  `manifests/external-secrets/curator.yaml` ships `data: []` (self.curator's
  own env vars are unpopulated in production). Confirmed the
  `2026-07-11-selfai-corpus-connections.md` treasuremap cited by those
  manifests does not exist in `selfai/gitlab-profile` as of this writing.
