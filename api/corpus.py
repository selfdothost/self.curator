"""self.corpus (LakeFS) write path for curator job output.

Soft-disabled until SELF_CORPUS_LAKEFS_* env vars are set — Data's LakeFS
credentials are requested at selfshipyard/self.corpus/gitlab-profile#2, not
granted yet as of this writing. Nessie/Iceberg table registration (the
"queryable via SQL" half of self.curator#3's acceptance criteria) is a
separate follow-up, not implemented here — this module only covers the
LakeFS blob-commit half.

LAKEFS_REPO defaults to "self-ai": a shared, temporary project-deployment
repo, not Data's own captain-scoped repo (that convention — one repo per
captain, named after the captain identity — lands later; this repo will
accumulate ad hoc test commits in the meantime).
"""

import logging
import os
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

LAKEFS_ENDPOINT = os.environ.get("SELF_CORPUS_LAKEFS_ENDPOINT", "")
LAKEFS_REPO = os.environ.get("SELF_CORPUS_LAKEFS_REPO", "self-ai")
LAKEFS_BRANCH = os.environ.get("SELF_CORPUS_LAKEFS_BRANCH", "main")
LAKEFS_ACCESS_KEY_ID = os.environ.get("SELF_CORPUS_LAKEFS_ACCESS_KEY_ID")
LAKEFS_SECRET_ACCESS_KEY = os.environ.get("SELF_CORPUS_LAKEFS_SECRET_ACCESS_KEY")


def is_configured() -> bool:
    return bool(LAKEFS_ACCESS_KEY_ID and LAKEFS_SECRET_ACCESS_KEY)


def commit_job_output(
    job_id: str, pipeline_name: str, output_path: str
) -> Optional[str]:
    """Upload a completed job's output files to self.corpus and commit.

    Returns the new commit id, or None if self.corpus isn't configured,
    the output directory has nothing to upload, or the upload/commit
    itself fails. Always best-effort: a self.corpus write failure must
    never fail the curator job it's attached to (same soft-fail posture
    as self.ai/self.ai's _finalize_curator_job pulling curator output).
    """
    if not is_configured():
        log.info(
            "self.corpus not configured (SELF_CORPUS_LAKEFS_* unset) — "
            "skipping commit for job %s",
            job_id,
        )
        return None

    src = Path(output_path)
    if src.is_dir():
        files = [p for p in src.rglob("*") if p.is_file()]
    elif src.is_file():
        files = [src]
    else:
        files = []

    if not files:
        log.warning(
            "No output files at %s for job %s — nothing to commit to self.corpus",
            output_path,
            job_id,
        )
        return None

    try:
        import lakefs
        from lakefs.client import Client

        client = Client(
            host=LAKEFS_ENDPOINT,
            username=LAKEFS_ACCESS_KEY_ID,
            password=LAKEFS_SECRET_ACCESS_KEY,
        )
        branch = lakefs.Repository(LAKEFS_REPO, client=client).branch(LAKEFS_BRANCH)
        prefix = f"self.curator/{job_id}"

        for f in files:
            rel = f.relative_to(src) if src.is_dir() else f.name
            with open(f, "rb") as fh:
                branch.object(f"{prefix}/{rel}").upload(
                    data=fh.read(), mode="wb", content_type="application/octet-stream"
                )

        ref = branch.commit(
            message=f"self.curator job {job_id} ({pipeline_name})",
            metadata={
                "job_id": job_id,
                "pipeline": pipeline_name,
                "source": "self.curator",
            },
        )
        log.info(
            "Committed job %s output to self.corpus: %s@%s (%d files)",
            job_id,
            LAKEFS_REPO,
            ref.id,
            len(files),
        )
        return ref.id
    except Exception:
        log.exception(
            "Failed to commit job %s output to self.corpus (%s/%s)",
            job_id,
            LAKEFS_REPO,
            LAKEFS_BRANCH,
        )
        return None
