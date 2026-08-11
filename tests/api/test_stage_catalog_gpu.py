"""The stage catalog reaches the GPU-backed stages.

Stage registration is an IMPORT SIDE EFFECT: `StageMeta.__new__` populates
`_STAGE_REGISTRY` when a class is defined, so a stage whose module is never
imported simply does not exist as far as the catalog is concerned — silently,
with no error logged anywhere.

`_load_text_stages()` covered `curator.stages.text.deduplication` (the removal
helper) but never `curator.stages.deduplication`, where exact, fuzzy and
semantic dedup actually live, nor `curator.stages.text.embedders`.
`_is_text_stage()` already accepted both module paths, so nothing rejected them
— they were just never loaded. Measured against the live pod before the fix:
the whole `deduplication` category held ONE entry and the embedders were absent,
which is why the self.chat pipeline builder hardcodes its palette instead of
reading this catalog.

TWO TIERS OF TEST, ON PURPOSE
-----------------------------
The dedup and embedder stacks import heavy optional deps (cuDF/RAPIDS,
sentence-transformers). The CI image does not carry them, so those imports fail
and are skipped — which is the intended non-fatal behaviour, but it means an
"is KMeansStage in the catalog?" assertion can only run where the deps exist.

So the regression itself — *these module paths were missing from the load
list*, and *instance-declared GPU resources were invisible* — is pinned with
assertions that hold in ANY environment. The richer "the stage really did
register" checks are gated on the deps actually being importable, so they run
in the pod and on a GPU runner and skip honestly elsewhere rather than passing
vacuously.
"""

import importlib

import pytest

from api.stage_registry import (
    TEXT_STAGE_MODULES,
    _gpu_from_init_source,
    _requires_gpu,
    get_category_stages,
    get_text_stage_detail,
    get_text_stages_by_category,
)

pytestmark = pytest.mark.fast

# The module paths whose absence was the bug.
GPU_STAGE_MODULES = (
    "curator.stages.text.embedders",
    "curator.stages.deduplication.exact.workflow",
    "curator.stages.deduplication.fuzzy.workflow",
    "curator.stages.deduplication.semantic.workflow",
)


def _importable(*modules: str) -> bool:
    """Whether every named module actually imports here."""
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception:
            return False
    return True


# Gated SEPARATELY rather than as one "GPU stack" flag: CI carries
# sentence-transformers (so the embedders import fine and are worth asserting
# on there) but not cuDF/RAPIDS (so the dedup workflows are not). One combined
# gate would skip the embedder coverage CI can actually give us.
needs_dedup_stack = pytest.mark.skipif(
    not _importable(
        "curator.stages.deduplication.exact.workflow",
        "curator.stages.deduplication.fuzzy.workflow",
        "curator.stages.deduplication.semantic.workflow",
    ),
    reason="dedup workflow stack not installed (cuDF/RAPIDS)",
)

needs_embedder_stack = pytest.mark.skipif(
    not _importable("curator.stages.text.embedders"),
    reason="embedder stack not installed (sentence-transformers)",
)


def _ids(category: str) -> set[str]:
    return {s["id"] for s in (get_category_stages(category) or [])}


# --- tier 1: the regression, assertable anywhere --------------------------


@pytest.mark.parametrize("module", GPU_STAGE_MODULES)
def test_gpu_stage_modules_are_in_the_load_list(module):
    """The bug in one assertion: these paths were not being imported.

    Deliberately checks the LOAD LIST rather than the resulting registry, so it
    fails on a machine without RAPIDS too — the omission is in the source, and
    a test that could only catch it on a GPU box would not have caught it.
    """
    assert module in TEXT_STAGE_MODULES, f"{module} is not in TEXT_STAGE_MODULES"


def test_load_list_still_imports_the_original_modules():
    """Nothing that already loaded was dropped while adding the new paths."""
    for module in (
        "curator.stages.text.modules",
        "curator.stages.text.filters",
        "curator.stages.text.classifiers",
        "curator.stages.text.modifiers",
        "curator.stages.text.deduplication",
        "curator.stages.text.io.reader",
        "curator.stages.text.io.writer",
    ):
        assert module in TEXT_STAGE_MODULES


def test_a_missing_optional_module_does_not_break_the_catalog():
    """Import failures are per-module and non-fatal: a deployment without the
    heavy deps should lose those entries, not the whole catalog. CI is exactly
    that deployment, so this asserts the catalog is still usable here."""
    cats = get_text_stages_by_category()
    assert cats.get("classifiers"), "catalog collapsed when an optional import failed"


# --- tier 1: instance-declared GPU resources, without needing the stack ----


class _ClassAttrGpuStage:
    """Mirrors the LSHStage shape: resources declared as a class attribute."""

    resources = type("R", (), {"requires_gpu": True, "cpus": 1.0, "gpus": 1.0})()


class _InstanceAttrGpuStage:
    """Mirrors the KMeansStage shape — and the blind spot.

    `getattr(cls, "resources")` sees nothing here, because the attribute only
    exists once the object is constructed. Instantiating to find out is not an
    option (real stages load models in __init__), so detection is static.
    """

    def __init__(self):
        self.resources = Resources(cpus=1.0, gpus=1.0)  # noqa: F821


class _InstanceAttrCpuStage:
    def __init__(self):
        self.resources = Resources(cpus=2.0)  # noqa: F821


class _MemoryDeclaredGpuStage:
    def __init__(self):
        self.resources = Resources(gpu_memory_gb=16.0)  # noqa: F821


def test_detects_gpu_declared_on_the_instance():
    assert _gpu_from_init_source(_InstanceAttrGpuStage) is True


def test_detects_gpu_declared_as_memory():
    assert _gpu_from_init_source(_MemoryDeclaredGpuStage) is True


def test_does_not_flag_a_cpu_only_instance_declaration():
    assert _gpu_from_init_source(_InstanceAttrCpuStage) is False


def test_class_attribute_declaration_still_wins():
    assert _requires_gpu(_ClassAttrGpuStage) is True


def test_a_stage_with_no_resources_is_not_gpu():
    class _Bare:
        pass

    assert _requires_gpu(_Bare) is False


# --- tier 1: the flag is carried on the list at all ------------------------


def test_list_entries_carry_requires_gpu():
    """A palette marking which stages need the card must not have to fetch every
    stage's detail to find out."""
    entries = get_category_stages("classifiers") or []
    assert entries
    for entry in entries:
        assert "requires_gpu" in entry
        assert isinstance(entry["requires_gpu"], bool)


def test_list_and_detail_agree_on_requires_gpu():
    """Two sources of truth that disagree would be worse than one. They share a
    helper now, so this holds for every stage present, whatever is installed."""
    for category, stages in get_text_stages_by_category().items():
        for entry in stages:
            detail = get_text_stage_detail(entry["id"])
            assert detail is not None, f"{entry['id']} listed under {category} but has no detail"
            assert entry["requires_gpu"] == detail["resources"]["requires_gpu"], (
                f"{entry['id']}: list says {entry['requires_gpu']}, "
                f"detail says {detail['resources']['requires_gpu']}"
            )


# --- tier 2: the stages really registered (needs the optional stack) -------


@needs_dedup_stack
def test_semantic_dedup_stages_are_in_the_catalog():
    """Semantic dedup is embed -> k-means -> pairwise cosine; each pass is a
    stage, and all of them were missing."""
    assert {"KMeansStage", "PairwiseCosineSimilarityStage"} <= _ids("deduplication")


@needs_dedup_stack
def test_fuzzy_dedup_stages_are_in_the_catalog():
    assert {"MinHashStage", "LSHStage", "ConnectedComponentsStage"} <= _ids("deduplication")


@needs_dedup_stack
def test_exact_dedup_stage_is_in_the_catalog():
    assert "ExactDuplicateIdentification" in _ids("deduplication")


@needs_embedder_stack
def test_embedder_stages_are_in_the_catalog():
    assert "EmbeddingCreatorStage" in _ids("embedders")


@needs_dedup_stack
def test_instance_declared_gpu_resources_are_detected_on_a_real_stage():
    """The synthetic cases above pin the detector; this pins that it fires on
    the actual stage that motivated it."""
    detail = get_text_stage_detail("PairwiseCosineSimilarityStage")
    assert detail is not None
    assert detail["resources"]["requires_gpu"] is True


@needs_dedup_stack
def test_at_least_one_stage_actually_requires_a_gpu():
    """Guards the flag being uniformly False — which would pass every shape
    assertion above while telling the UI nothing."""
    gpu_stages = [
        s["id"]
        for stages in get_text_stages_by_category().values()
        for s in stages
        if s.get("requires_gpu")
    ]
    assert gpu_stages, "no stage reports requires_gpu; the flag is not being read"


# --- nothing that already worked was lost ---------------------------------


def test_previously_present_categories_survive():
    cats = get_text_stages_by_category()
    for expected in ("classifiers", "document_ops", "io"):
        assert cats.get(expected), f"category {expected} disappeared"


def test_classifier_stages_still_resolve():
    ids = _ids("classifiers")
    assert {"DomainClassifier", "QualityClassifier", "FineWebEduClassifier"} <= ids
