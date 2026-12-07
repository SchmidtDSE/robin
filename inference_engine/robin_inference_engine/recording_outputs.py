"""Each recording's output files: its window artifacts, then the detections selected from them."""

from pathlib import Path
from typing import get_args

import pyarrow as pa

from robin_contracts.output_contracts import (
    DetectionsContractId,
    EmbeddingsContractId,
    ScoresContractId,
)
from robin_contracts.layout import FILE_NAMES
from robin_contracts.registry import TaxonRegistry
from robin_contracts.results import ArtifactContractId, SilentWindows
from robin_contracts.specs import Recipe
from robin_contracts.work import REGISTRY_ROLE, InferenceWork, RecordingRef
from robin_inference_engine.accept_window import AcceptedWindow
from robin_inference_engine.artifacts.embeddings import EmbeddingsWriter
from robin_inference_engine.artifacts.metadata import (
    detection_metadata,
    embedding_metadata,
    required_metadata,
    score_metadata,
)
from robin_inference_engine.artifacts.scores import ScoresWriter
from robin_inference_engine.artifacts.staging import StagedArtifact
from robin_inference_engine.detections import registry_table, write_detections
from robin_inference_engine.requested_outputs import (
    detections_request,
    embeddings_request,
    get_staged_scores_request,
    scores_request,
)

SCORES_CONTRACT_ID: ScoresContractId = get_args(ScoresContractId)[0]
EMBEDDINGS_CONTRACT_ID: EmbeddingsContractId = get_args(EmbeddingsContractId)[0]
DETECTIONS_CONTRACT_ID: DetectionsContractId = get_args(DetectionsContractId)[0]


class RecordingOutputs:
    """Opens each recording's window writers and stages its detections, with the headers all its
    files share. Built once per work, for a backbone or a head.
    """

    def __init__(
        self,
        work: InferenceWork,
        *,
        recipe: Recipe,
        registry: TaxonRegistry | None,
        staging: Path,
    ) -> None:
        self._work = work
        self._card = work.model.card
        self._recipe = recipe
        self._staging = staging
        self._scores = get_staged_scores_request(work)
        self._publishes_scores = scores_request(work) is not None
        self._embeddings = embeddings_request(work)
        self.registry_uri = work.model.files[REGISTRY_ROLE].uri if registry is not None else None
        self.registry_fingerprint = registry.fingerprint if registry is not None else None
        self.detections = detections_request(work)
        self._labels = (
            tuple(entry.label for entry in registry.entries) if registry is not None else ()
        )
        self._registry_table: pa.Table | None = None
        if self.detections is not None:
            if registry is None:
                raise RuntimeError("detections were requested without a registry to name them")
            self._registry_table = registry_table(registry)

    def open_window_writers(self, position: int, recording: RecordingRef) -> "_WindowWriters":
        """The recording's window writers, in a staging folder of its own."""
        folder = self._staging / str(position)
        folder.mkdir()
        writers = _WindowWriters()
        try:
            if self._scores is not None:
                writers.add(self._create_scores_writer(folder, recording))
            if self._embeddings is not None:
                writers.add(self._create_embeddings_writer(folder, recording))
        except BaseException:
            writers.release()
            raise
        return writers

    def stage_detections(self, staged: tuple[StagedArtifact, ...]) -> StagedArtifact | None:
        """The detections file selected from a recording's staged scores file.

        Returns None when detections were not requested, the recording has no scores
        file, or the policy selects nothing.
        """
        scores = next((one for one in staged if one.kind == "scores"), None)
        if self.detections is None or self._registry_table is None or scores is None:
            return None
        folder = scores.path.parent
        return write_detections(
            scores,
            folder / "detections.parquet",
            work=self._work,
            recipe=self._recipe,
            policy=self.detections.policy,
            registry=self._registry_table,
            metadata=self._detections_header(scores),
            temporary=folder,
        )

    def drop_unpublished_scores(
        self, staged: tuple[StagedArtifact, ...]
    ) -> tuple[StagedArtifact, ...]:
        """Return the staged files to publish.

        When the work asked for no scores, the staged scores file was only the source of
        the detections. This deletes it and returns the other files.
        """
        if self._publishes_scores:
            return staged
        for scores in (one for one in staged if one.kind == "scores"):
            scores.path.unlink()
        return tuple(one for one in staged if one.kind != "scores")

    def _create_scores_writer(self, folder: Path, recording: RecordingRef) -> ScoresWriter:
        return ScoresWriter(
            folder / FILE_NAMES["scores"],
            labels=self._labels,
            recording=recording,
            metadata=self._header(SCORES_CONTRACT_ID, recording) | self._score_keys(),
        )

    def _create_embeddings_writer(self, folder: Path, recording: RecordingRef) -> EmbeddingsWriter:
        # Emitted at the card's embedding_dtype and stored at the recipe's width, which
        # is inside the recipe fingerprint; a request naming a different storage width
        # was refused before inference.
        storage_dtype = self._recipe.dtype
        return EmbeddingsWriter(
            folder / FILE_NAMES["embeddings"],
            recording=recording,
            dim=self._card.embedding_dim,
            storage_dtype=storage_dtype,
            metadata=self._header(EMBEDDINGS_CONTRACT_ID, recording)
            | embedding_metadata(
                self._work,
                dim=self._card.embedding_dim,
                source_dtype=self._card.embedding_dtype,
                storage_dtype=storage_dtype,
            ),
        )

    def _detections_header(self, scores: StagedArtifact) -> dict[bytes, bytes]:
        if self.detections is None:
            raise RuntimeError("no detections were requested, so there is no header for them")
        return (
            self._header(DETECTIONS_CONTRACT_ID, scores.recording)
            # These describe the scores the detections were ranked among, not the selection.
            | self._score_keys()
            | detection_metadata(
                self.detections.policy,
                source_contract_id=scores.contract_id,
                source_checksum=scores.checksum,
            )
        )

    def _header(
        self, contract_id: ArtifactContractId, recording: RecordingRef
    ) -> dict[bytes, bytes]:
        return required_metadata(
            contract_id=contract_id,
            work=self._work,
            recording=recording,
            recipe=self._recipe,
            registry_uri=self.registry_uri,
            registry_fingerprint=self.registry_fingerprint,
        )

    def _score_keys(self) -> dict[bytes, bytes]:
        if self._scores is None:
            raise RuntimeError("no scores were requested, so there are no score keys")
        return score_metadata(self._scores, score_domain=self._card.score_domain)


# ---------------------------------------------------------------------------
# The two window artifacts, written as windows are accepted.
# ---------------------------------------------------------------------------


class _WindowWriters:
    """One recording's open writers, one per requested window kind."""

    def __init__(self) -> None:
        self._writers: list[ScoresWriter | EmbeddingsWriter] = []

    def add(self, writer: ScoresWriter | EmbeddingsWriter) -> None:
        self._writers.append(writer)

    def write(self, window: AcceptedWindow) -> None:
        for writer in self._writers:
            writer.write(window)

    def finish(self, silence: SilentWindows | None) -> tuple[StagedArtifact, ...]:
        """Finish every file, and keep only those holding rows.

        `silence` is the recording's silent windows, which the embeddings file records.
        A recording with no rows of a kind has no file, so an empty one is deleted here
        and never reaches the writer port.
        """
        staged = tuple(
            writer.close(silence) if isinstance(writer, EmbeddingsWriter) else writer.close()
            for writer in self._writers
        )
        for empty in (one for one in staged if not one.rows):
            empty.path.unlink()
        return tuple(one for one in staged if one.rows)

    def release(self) -> None:
        """Close every file handle, finished or not."""
        for writer in self._writers:
            writer.__exit__(None, None, None)

    def __enter__(self) -> "_WindowWriters":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
