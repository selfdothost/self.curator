#!/usr/bin/env python3
"""
Pipeline execution script — spawned as a subprocess by the API.

Usage:
    python run_pipeline.py <config_path>

The config JSON has the shape:
{
    "name": "my-pipeline",
    "input_path": "/workspace/curator/data/input.jsonl",
    "output_path": "/workspace/curator/data/output.jsonl",
    "text_field": "text",
    "stages": [
        {"type": "ScoreFilter", "params": {...}},
        ...
    ]
}
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

from loguru import logger

from curator.backends.ray_data.executor import RayDataExecutor

from curator.stages.text.filters.heuristic.string import (
    WordCountFilter,
    NonAlphaNumericFilter,
    UrlsFilter,
    NumbersFilter,
    WhiteSpaceFilter,
    BulletsFilter,
    LongWordFilter,
    BoilerPlateStringFilter,
    SymbolsToWordsFilter,
    ParenthesesFilter,
    MeanWordLengthFilter,
    PunctuationFilter,
    EllipsisFilter,
    CommonEnglishWordsFilter,
    WordsWithoutAlphabetsFilter,
    PornographicUrlsFilter,
    SubstringFilter,
)
from curator.stages.text.filters.heuristic.repetition.repetition import (
    RepeatedLinesFilter,
    RepeatedParagraphsFilter,
    RepeatedLinesByCharFilter,
    RepeatedParagraphsByCharFilter,
    RepeatingTopNGramsFilter,
    RepeatingDuplicateNGramsFilter,
)
from curator.stages.text.filters.heuristic.code.code import (
    PythonCommentToCodeFilter,
    GeneralCommentToCodeFilter,
    NumberOfLinesOfCodeFilter,
    XMLHeaderFilter,
    AlphaFilter,
    HTMLBoilerplateFilter,
    TokenizerFertilityFilter,
    PerExtensionFilter,
)
from curator.stages.text.filters.fasttext.fasttext_filters import (
    FastTextQualityFilter,
    FastTextLangId,
)
from curator.stages.text.modifiers.fasttext.fasttext_label import FastTextLabelModifier
from curator.stages.text.filters.histogram.histogram import HistogramFilter
from curator.stages.text.filters.token.token_count import TokenCountFilter
from curator.stages.text.filters.score_filter import ScoreFilter

from curator.stages.text.modifiers.string.c4 import BoilerPlateStringModifier
from curator.stages.text.modifiers.string.quotation_remover import QuotationRemover
from curator.stages.text.modifiers.string.markdown_remover import MarkdownRemover
from curator.stages.text.modifiers.string.newline_normalizer import NewlineNormalizer
from curator.stages.text.modifiers.string.slicer import Slicer
from curator.stages.text.modifiers.string.line_remover import LineRemover
from curator.stages.text.modifiers.string.url_remover import UrlRemover
from curator.stages.text.modifiers.unicode.unicode_reformatter import UnicodeReformatter
from curator.stages.text.modifiers.modifier import Modify
from curator.stages.text.classifiers.quality import QualityClassifier
from curator.stages.text.classifiers.domain import DomainClassifier, MultilingualDomainClassifier
from curator.stages.text.classifiers.content_type import ContentTypeClassifier
from curator.stages.text.classifiers.fineweb_edu import (
    FineWebEduClassifier,
    FineWebMixtralEduClassifier,
    FineWebNemotronEduClassifier,
)
from curator.stages.text.classifiers.prompt_task_complexity import PromptTaskComplexityClassifier

_FILTER_CLASS_REGISTRY = {
    'WordCountFilter': WordCountFilter,
    'NonAlphaNumericFilter': NonAlphaNumericFilter,
    'UrlsFilter': UrlsFilter,
    'NumbersFilter': NumbersFilter,
    'WhiteSpaceFilter': WhiteSpaceFilter,
    'BulletsFilter': BulletsFilter,
    'LongWordFilter': LongWordFilter,
    'BoilerPlateStringFilter': BoilerPlateStringFilter,
    'SymbolsToWordsFilter': SymbolsToWordsFilter,
    'ParenthesesFilter': ParenthesesFilter,
    'MeanWordLengthFilter': MeanWordLengthFilter,
    'PunctuationFilter': PunctuationFilter,
    'EllipsisFilter': EllipsisFilter,
    'CommonEnglishWordsFilter': CommonEnglishWordsFilter,
    'WordsWithoutAlphabetsFilter': WordsWithoutAlphabetsFilter,
    'PornographicUrlsFilter': PornographicUrlsFilter,
    'SubstringFilter': SubstringFilter,
    'RepeatedLinesFilter': RepeatedLinesFilter,
    'RepeatedParagraphsFilter': RepeatedParagraphsFilter,
    'RepeatedLinesByCharFilter': RepeatedLinesByCharFilter,
    'RepeatedParagraphsByCharFilter': RepeatedParagraphsByCharFilter,
    'RepeatingTopNGramsFilter': RepeatingTopNGramsFilter,
    'RepeatingDuplicateNGramsFilter': RepeatingDuplicateNGramsFilter,
    # Code quality filters
    'PythonCommentToCodeFilter': PythonCommentToCodeFilter,
    'GeneralCommentToCodeFilter': GeneralCommentToCodeFilter,
    'NumberOfLinesOfCodeFilter': NumberOfLinesOfCodeFilter,
    'XMLHeaderFilter': XMLHeaderFilter,
    'AlphaFilter': AlphaFilter,
    'HTMLBoilerplateFilter': HTMLBoilerplateFilter,
    'TokenizerFertilityFilter': TokenizerFertilityFilter,
    'PerExtensionFilter': PerExtensionFilter,
    # FastText filters
    'FastTextQualityFilter': FastTextQualityFilter,
    'FastTextLangId': FastTextLangId,
    # Language / token filters
    'HistogramFilter': HistogramFilter,
    'TokenCountFilter': TokenCountFilter,
}

_SCORE_FILTER_WRAPPER_KEYS = {'text_field', 'score_field', 'invert'}

_MODIFIER_CLASS_REGISTRY = {
    'BoilerPlateStringModifier': BoilerPlateStringModifier,
    'QuotationRemover': QuotationRemover,
    'MarkdownRemover': MarkdownRemover,
    'NewlineNormalizer': NewlineNormalizer,
    'Slicer': Slicer,
    'LineRemover': LineRemover,
    'UrlRemover': UrlRemover,
    'UnicodeReformatter': UnicodeReformatter,
    'FastTextLabelModifier': FastTextLabelModifier,
}

_CLASSIFIER_CLASS_REGISTRY = {
    'QualityClassifier': QualityClassifier,
    'DomainClassifier': DomainClassifier,
    'MultilingualDomainClassifier': MultilingualDomainClassifier,
    'ContentTypeClassifier': ContentTypeClassifier,
    'FineWebEduClassifier': FineWebEduClassifier,
    'FineWebMixtralEduClassifier': FineWebMixtralEduClassifier,
    'FineWebNemotronEduClassifier': FineWebNemotronEduClassifier,
    'PromptTaskComplexityClassifier': PromptTaskComplexityClassifier,
}

_DEDUP_TYPES = { 'ExactDedup', 'FuzzyDedup' }


def build_pipeline(config: dict):
    """Construct a NeMo Curator Pipeline from config."""
    from curator.pipeline.pipeline import Pipeline
    from curator.stages.base import _STAGE_REGISTRY

    # Trigger text stage registration
    from api.stage_registry import _load_text_stages
    _load_text_stages()

    pipeline = Pipeline(
        name=config.get("name", "curation-job"),
        description=config.get("description"),
    )

    # Build IO stages
    input_path = config["input_path"]
    output_path = config["output_path"]
    text_field = config.get("text_field", "text")

    # Add reader stage
    if input_path.endswith(".jsonl"):
        from curator.stages.text.io.reader.jsonl import JsonlReaderStage
        from curator.stages.file_partitioning import FilePartitioningStage

        pipeline.add_stage(FilePartitioningStage(
            file_paths=input_path,
        ))
        # fields=None: read ALL columns. Projecting to [text_field] silently
        # dropped id + every metadata column from the whole run (and broke
        # DocumentJoiner, which regroups segments by id). Column projection
        # should only ever be an explicit job option, never a hidden default.
        pipeline.add_stage(JsonlReaderStage(
            fields=None,
        ))
    elif input_path.endswith(".parquet"):
        from curator.stages.text.io.reader.parquet import ParquetReaderStage
        from curator.stages.file_partitioning import FilePartitioningStage

        pipeline.add_stage(FilePartitioningStage(
            file_paths=input_path,
        ))
        # fields=None: read ALL columns (see jsonl reader above).
        pipeline.add_stage(ParquetReaderStage(
            fields=None,
        ))
    else:
        raise ValueError(f"Unsupported input format: {input_path}")

    # Add user-configured processing stages
    for stage_config in config.get("stages", []):
        stage_type = stage_config["type"]
        # Copy params dict so .pop() in the modifier branch does not mutate
        # the caller's config (which may be inspected or serialized later).
        stage_params = dict(stage_config.get("params", {}))

        if stage_type in _FILTER_CLASS_REGISTRY:
            filter_cls = _FILTER_CLASS_REGISTRY[stage_type]
            filter_params = {k: v for k, v in stage_params.items() if k not in _SCORE_FILTER_WRAPPER_KEYS and v is not None}
            wrapper_params = {k: stage_params[k] for k in _SCORE_FILTER_WRAPPER_KEYS if k in stage_params}
            if wrapper_params.get('score_field') == '':
                wrapper_params['score_field'] = None
            stage_instance = ScoreFilter(filter_obj=filter_cls(**filter_params), **wrapper_params)
        elif stage_type in _MODIFIER_CLASS_REGISTRY:
            modifier_cls = _MODIFIER_CLASS_REGISTRY[stage_type]
            text_field = stage_params.pop('text_field', 'text')
            stage_instance = Modify(modifier_fn=modifier_cls(**stage_params), input_fields=text_field)
        elif stage_type in _CLASSIFIER_CLASS_REGISTRY:
            classifier_cls = _CLASSIFIER_CLASS_REGISTRY[stage_type]
            if not stage_params.get('filter_by'):
                stage_params['filter_by'] = None
            if stage_params.get('score_field') == '':
                stage_params['score_field'] = None
            stage_instance = classifier_cls(**stage_params)
        else:
            cls = _STAGE_REGISTRY.get(stage_type)
            if cls is None:
                raise ValueError(f"Unknown stage type: {stage_type}")
            try:
                stage_instance = cls(**stage_params)
            except TypeError as e:
                raise ValueError(f"Failed to instantiate {stage_type}: {e}") from e
        pipeline.add_stage(stage_instance)



    # Add writer stage
    import os
    # `or` (not a .get default): the API writes output_format explicitly as
    # null when the caller omits it, so the key always exists.
    output_format = config.get("output_format") or "jsonl"
    os.makedirs(output_path, exist_ok=True)

    if output_format == "jsonl":
        from curator.stages.text.io.writer.jsonl import JsonlWriter
        pipeline.add_stage(JsonlWriter(path=output_path))
    elif output_format == "parquet":
        from curator.stages.text.io.writer.parquet import ParquetWriter
        pipeline.add_stage(ParquetWriter(path=output_path))
    else:
        raise ValueError(f"Unsupported output format: {output_format}")


    return pipeline


def _detect_filetype(path: str) -> str:
    """Infer file format from a file path or directory contents.

    Accepts either:
      - a file path (uses the extension)
      - a directory path (scans for .jsonl/.parquet files)

    Raises FileNotFoundError for nonexistent paths so the caller
    surfaces a clear error instead of silently defaulting to "parquet"
    (which produced confusing "Parquet magic bytes not found" errors
    downstream in NeMo Curator).
    """
    import glob
    p = Path(path)
    if p.is_file():
        if str(p).endswith(".jsonl"):
            return "jsonl"
        if str(p).endswith(".parquet"):
            return "parquet"
        # File exists but unknown extension — keep the "parquet" default
        # so callers that have already validated the extension upstream
        # don't regress. build_pipeline() rejects unknown extensions before
        # reaching here.
        return "parquet"
    if p.is_dir():
        if glob.glob(os.path.join(str(p), "*.jsonl")):
            return "jsonl"
        if glob.glob(os.path.join(str(p), "*.parquet")):
            return "parquet"
        # Empty directory — default to parquet (nothing to detect).
        return "parquet"
    # Path does not exist: don't silently mislabel as parquet.
    raise FileNotFoundError(f"Input path does not exist: {path}")


def run_exact_dedup(input_path: str, output_path: str, cache_path: str,
                    text_field: str = "text", assign_id: bool = True) -> None:
    """Two-phase exact dedup: ID identification + document removal."""
    import glob
    import os
    import shutil
    from curator.stages.deduplication.exact.workflow import ExactDeduplicationWorkflow
    from curator.stages.text.deduplication.removal_workflow import TextDuplicatesRemovalWorkflow
    from curator.backends.experimental.ray_actor_pool import RayActorPoolExecutor

    input_filetype = _detect_filetype(input_path)
    # Identification writes parquets into {output_path}/ExactDuplicateIds/
    # and `exact_id_generator.json` into {output_path}/ directly.
    # TextDuplicatesRemovalStage reads `ids_to_remove_path` with
    # pandas.read_parquet — which scans every file in that dir — so we
    # must point it at the parquet-only subdirectory, NOT the sibling
    # that contains the JSON.
    id_output_path = os.path.join(cache_path, "exact_identification")
    os.makedirs(id_output_path, exist_ok=True)
    ids_path = os.path.join(id_output_path, "ExactDuplicateIds")

    executor = RayActorPoolExecutor()

    # Phase A: identify duplicates → write IDs to id_output_path
    id_workflow = ExactDeduplicationWorkflow(
        output_path=id_output_path,
        input_path=input_path,
        input_filetype=input_filetype,
        text_field=text_field,
        assign_id=assign_id,
        perform_removal=False,
    )
    id_result = id_workflow.run(executor=executor)
    id_generator_path = id_result.metadata.get("id_generator_path") if assign_id else None

    # Zero-duplicate shortcut: if identification wrote no parquets, the
    # ExactDuplicateIds subdir may be missing or empty. Phase B's
    # pandas.read_parquet() would raise on that. Handle by copying the
    # input verbatim to output_path and skipping phase B.
    removal_parquets = glob.glob(os.path.join(ids_path, "*.parquet")) if os.path.isdir(ids_path) else []
    if not removal_parquets:
        logger.info("No exact duplicates found — copying input to output unchanged.")
        os.makedirs(output_path, exist_ok=True)
        if os.path.isfile(input_path):
            shutil.copy(input_path, output_path)
        elif os.path.isdir(input_path):
            for name in os.listdir(input_path):
                src = os.path.join(input_path, name)
                if os.path.isfile(src):
                    shutil.copy(src, output_path)
        logger.info(f"ExactDedup complete (no-op) → {output_path}")
        return

    # Phase B: remove duplicates → write clean data to output_path.
    #
    # When assign_id=True, the identification phase writes a parquet of
    # removal IDs whose ONLY column is named by its own id_field. That
    # defaults to CURATOR_DEDUP_ID_STR ("_curator_dedup_id") — see
    # curator/stages/deduplication/exact/identification.py:94,120.
    #
    # TextDuplicatesRemovalWorkflow reads that parquet using
    # `duplicate_id_field` and must match the column name in the file,
    # which is _curator_dedup_id (NOT "id"). The workflow default of
    # "id" is tailored to upstream test fixtures that hand-craft ids
    # files with an "id" column — that path does not apply here.
    from curator.stages.deduplication.id_generator import CURATOR_DEDUP_ID_STR
    id_col = CURATOR_DEDUP_ID_STR if assign_id else "id"
    removal_workflow = TextDuplicatesRemovalWorkflow(
        input_path=input_path,
        ids_to_remove_path=ids_path,
        output_path=output_path,
        input_filetype=input_filetype,
        output_filetype=input_filetype,
        id_generator_path=id_generator_path,
        id_field=id_col,
        duplicate_id_field=id_col,
    )
    removal_workflow.run(executor=executor)
    logger.info(f"ExactDedup complete → {output_path}")


def run_fuzzy_dedup(input_path: str, output_path: str, cache_path: str,
                    text_field: str = "text", assign_id: bool = True,
                    char_ngrams: int = 24, num_bands: int = 20,
                    minhashes_per_band: int = 13, use_64_bit_hash: bool = False,
                    seed: int = 42) -> None:
    """Multi-phase fuzzy (MinHash/LSH) dedup: minhash → LSH → connected components → removal."""
    import os
    import shutil
    from curator.stages.deduplication.fuzzy.workflow import FuzzyDeduplicationWorkflow
    from curator.stages.text.deduplication.removal_workflow import TextDuplicatesRemovalWorkflow
    from curator.backends.experimental.ray_actor_pool import RayActorPoolExecutor

    input_filetype = _detect_filetype(input_path)
    fuzzy_cache = os.path.join(cache_path, "fuzzy_cache")
    # Fuzzy identification writes parquets into
    # {output_path}/FuzzyDuplicateIds/ and a sibling
    # fuzzy_id_generator.json. Point removal at the parquet-only subdir.
    id_output_path = os.path.join(cache_path, "fuzzy_identification")
    os.makedirs(fuzzy_cache, exist_ok=True)
    os.makedirs(id_output_path, exist_ok=True)
    ids_path = os.path.join(id_output_path, "FuzzyDuplicateIds")

    executor = RayActorPoolExecutor()

    # Phase A: MinHash → LSH → connected components → identify duplicate IDs
    fuzzy_workflow = FuzzyDeduplicationWorkflow(
        cache_path=fuzzy_cache,
        output_path=id_output_path,
        input_path=input_path,
        input_filetype=input_filetype,
        text_field=text_field,
        perform_removal=False,
        char_ngrams=char_ngrams,
        num_bands=num_bands,
        minhashes_per_band=minhashes_per_band,
        use_64_bit_hash=use_64_bit_hash,
        seed=seed,
    )
    fuzzy_result = fuzzy_workflow.run(executor=executor)
    id_generator_path = fuzzy_result.metadata.get("id_generator_path")

    # Phase B: remove near-duplicates — same column-name logic as exact
    # dedup. See run_exact_dedup() for the reasoning.
    from curator.stages.deduplication.id_generator import CURATOR_DEDUP_ID_STR
    id_col = CURATOR_DEDUP_ID_STR if assign_id else "id"
    removal_workflow = TextDuplicatesRemovalWorkflow(
        input_path=input_path,
        ids_to_remove_path=ids_path,
        output_path=output_path,
        input_filetype=input_filetype,
        output_filetype=input_filetype,
        id_generator_path=id_generator_path,
        id_field=id_col,
        duplicate_id_field=id_col,
    )
    removal_workflow.run(executor=executor)
    logger.info(f"FuzzyDedup complete → {output_path}")


import contextlib


@contextlib.contextmanager
def _external_ray_cluster():
    """Run a Ray head process for the duration of a dedup job.

    The dedup workflows create a DETACHED id-generator actor and expect it to
    survive across their internal pipeline phases — but the actor-pool
    executor calls ray.shutdown() after every phase. On the default
    per-process local Ray instance that tears down the whole cluster, actor
    included, and the next phase dies with "Failed to look up actor
    'curator_deduplication_id_generator'". Against a real head process,
    shutdown() only disconnects the driver and the detached actor survives.
    """
    import subprocess
    subprocess.run(
        ["ray", "start", "--head", "--include-dashboard=false", "--disable-usage-stats"],
        check=True, capture_output=True, text=True,
    )
    os.environ["RAY_ADDRESS"] = "auto"
    try:
        yield
    finally:
        os.environ.pop("RAY_ADDRESS", None)
        subprocess.run(["ray", "stop", "--force"], check=False, capture_output=True)


def _predownload_models(pipeline) -> None:
    """Fetch every HF model the pipeline needs into the local cache.

    NeMo Curator's model/tokenizer stages call snapshot_download with
    local_files_only=True in setup_on_node — they REQUIRE the model to be
    pre-cached and fail with "Failed to download <model>" otherwise. Upstream
    expects a separate download step to have run; this worker is that step.
    Composite stages (classifiers) only expose model_identifier after
    decompose().
    """
    from huggingface_hub import snapshot_download

    seen = set()
    for stage in pipeline.stages:
        decompose = getattr(stage, "decompose", None)
        substages = decompose() if callable(decompose) else [stage]
        for s in substages:
            model_id = getattr(s, "model_identifier", None)
            if not model_id or model_id in seen:
                continue
            seen.add(model_id)
            logger.info(f"Pre-downloading model: {model_id}")
            snapshot_download(
                repo_id=model_id,
                cache_dir=getattr(s, "cache_dir", None),
                token=getattr(s, "hf_token", None),
                local_files_only=False,
            )


def main():
    if len(sys.argv) < 2:
        print("Usage: run_pipeline.py <config_path>", file=sys.stderr)
        sys.exit(1)

    config_path = Path(sys.argv[1])
    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        sys.exit(1)

    config = json.loads(config_path.read_text())

    logger.info(f"Starting curation pipeline: {config.get('name', 'unnamed')}")
    logger.info(f"Input: {config.get('input_path')}")
    logger.info(f"Output: {config.get('output_path')}")
    logger.info(f"Stages: {len(config.get('stages', []))}")

    start_time = time.time()

    try:
    # Split dedup stages (whole-dataset, run post-streaming) from streaming stages
        all_stages = config.get("stages", [])
        dedup_stages = [s for s in all_stages if s["type"] in _DEDUP_TYPES]
        stream_stages = [s for s in all_stages if s["type"] not in _DEDUP_TYPES]

        if dedup_stages:
            # Two-phase: stream → intermediate, then dedup → final output
            intermediate_path = config["output_path"] + "_pre_dedup"
            stream_input = intermediate_path if stream_stages else config["input_path"]

            if stream_stages:
                stream_config = {**config, "output_path": intermediate_path, "stages": stream_stages}
                pipeline = build_pipeline(stream_config)
                logger.info(f"Pipeline built: {pipeline}")
                executor = RayDataExecutor()
                pipeline.run(executor=executor)

            # Run the dedup workflow
            dedup_cfg = dedup_stages[0]
            params = dict(dedup_cfg.get("params", {}))
            text_field = params.pop("text_field", config.get("text_field", "text"))
            cache_path = config["output_path"] + "_dedup_cache"
            os.makedirs(cache_path, exist_ok=True)

            try:
                with _external_ray_cluster():
                    if dedup_cfg["type"] == "ExactDedup":
                        run_exact_dedup(
                            input_path=stream_input,
                            output_path=config["output_path"],
                            cache_path=cache_path,
                            text_field=text_field,
                            **params,
                        )
                    elif dedup_cfg["type"] == "FuzzyDedup":
                        run_fuzzy_dedup(
                            input_path=stream_input,
                            output_path=config["output_path"],
                            cache_path=cache_path,
                            text_field=text_field,
                            **params,
                        )
            finally:
                # Cleanup runs on both success and failure — transient
                # cache and intermediate dirs should never leak to disk
                # across pipeline retries (finding F-103).
                import shutil
                if stream_stages and os.path.exists(intermediate_path):
                    shutil.rmtree(intermediate_path, ignore_errors=True)
                if os.path.exists(cache_path):
                    shutil.rmtree(cache_path, ignore_errors=True)

        else:
            # Normal streaming-only pipeline (no dedup)
            pipeline = build_pipeline(config)
            logger.info(f"Pipeline built: {pipeline}")
            _predownload_models(pipeline)
            executor = RayDataExecutor()
            result = pipeline.run(executor=executor)

    except Exception:
        elapsed = time.time() - start_time
        logger.error(f"Pipeline failed after {elapsed:.1f}s")
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
