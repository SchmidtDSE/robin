"""The checks on each window an adapter yields. The engine accepts no window without them."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from robin_contracts.cards import HeadCard, ModelCard
from robin_contracts.output_contracts import ScoresRequest
from robin_contracts.records import WindowOutput
from robin_contracts.registry import TaxonRegistry
from robin_contracts.request_checks import SCORE_RANGE
from robin_contracts.specs import WindowGeometry
from robin_contracts.work import RecordingRef
from robin_inference_engine import errors

# Relative to the hop or window. Covers binary rounding in i * hop, nothing more.
GRID_ALLOWANCE = 1e-9

# The row dtypes the engine accepts. Each converts to float64 exactly.
_ROW_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _get_read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


# The kept scores of a window whose work requested none.
_NO_SCORES = _get_read_only(np.empty(0, dtype=np.float64))
_NO_POSITIONS = _get_read_only(np.empty(0, dtype=np.intp))


@dataclass(frozen=True, slots=True)
class AcceptedWindow:
    """A validated window the engine owns outright, including its arrays.

    `recording` is the recording that was open when the window arrived. `scores` holds
    the kept scores as float64, and `score_indices` their positions in the registry.
    Both are empty when the work requested no scores. A `silent` window has no scores
    and no embedding.
    """

    recording: RecordingRef
    start: float
    end: float
    scores: np.ndarray
    score_indices: np.ndarray
    embedding: np.ndarray | None
    silent: bool = False


class AcceptanceBoundary:
    """Validates every window of one work, one recording at a time, against its card.

    Every check refuses and none repairs. A clamped score, a cast embedding or a sorted
    window stream would each turn a producer defect into a plausible published value.
    A model emits every label for every window, so each scored window must carry one
    row with a score for each registry entry. The row is copied before it is checked, so
    a value cannot change after its check. The request's own floor and k are applied
    after this, so they are not checked here.
    """

    def __init__(
        self,
        *,
        geometry: WindowGeometry,
        card: ModelCard | HeadCard,
        recordings: Sequence[RecordingRef],
        registry: TaxonRegistry | None = None,
        scores: ScoresRequest | None = None,
        expect_embeddings: bool = False,
    ) -> None:
        self._card = card
        self._geometry = geometry
        self._recordings = tuple(recordings)
        self._registry = registry
        self._scores = scores
        # Every window of a work keeps the positions of the whole row, so it shares one array.
        self._all_positions = (
            _get_read_only(np.arange(len(registry.entries), dtype=np.intp))
            if scores is not None and registry is not None
            else _NO_POSITIONS
        )
        self._expect_embeddings = expect_embeddings
        self._embedding_dtype = np.dtype(card.embedding_dtype) if expect_embeddings else None
        self._open_recording: int | None = None
        self._processed: set[int] = set()
        self._last_start: float | None = None
        self._expected: tuple[np.ndarray, np.ndarray] | None = None
        self._accepted = 0

    def begin_recording(self, position: int) -> None:
        """Open the recording at this position in the work, and close the one before it."""
        if not 0 <= position < len(self._recordings):
            raise RuntimeError(f"position {position} is not one of this work's recordings")
        if position in self._processed:
            raise RuntimeError(
                f"recording {errors.get_recording_name(self._recordings[position])} at "
                f"position {position} was already processed"
            )
        self._processed.add(position)
        self._open_recording = position
        self._last_start = None
        self._expected = None
        self._accepted = 0

    def expect_windows(self, starts: np.ndarray, ends: np.ndarray) -> None:
        """Require the open recording's windows to be exactly these, one per row, in order."""
        if self._open_recording is None:
            raise RuntimeError("no recording is open, so no windows can be expected")
        self._expected = (np.array(starts, dtype=np.float64), np.array(ends, dtype=np.float64))

    def end_recording(self) -> None:
        """Refuse a recording that returned fewer windows than it was expected to."""
        if self._open_recording is None:
            raise RuntimeError("no recording is open, so none can end")
        if self._expected is None:
            return
        starts, _ = self._expected
        if self._accepted < len(starts):
            missing = float(starts[self._accepted])
            raise errors.EngineError(
                errors.HEAD_WINDOWS_DISAGREE_WITH_INPUT,
                errors.ACCEPT_WINDOW,
                f"recording {errors.get_recording_name(self._open())} returned "
                f"{self._accepted} windows for an input of {len(starts)} rows; none was "
                f"returned for the row "
                f"starting at {missing}",
                recording=self._open(),
                window_start_s=missing,
            )

    def accept(self, window: WindowOutput) -> AcceptedWindow:
        """Validate one window and return the engine's own copy of it."""
        if self._open_recording is None:
            raise RuntimeError("no recording is open, so no window can be accepted")

        # First, so a moved window is reported as moved and not as off the grid.
        self._check_expected_window(window)
        self._check_bounds(window)
        self._check_order(window)
        self._check_geometry(window)
        self._check_within_recording(window)
        if window.silent:
            return self._accept_silent(window)
        # A model that cannot skip its scores may return them when none are wanted. That
        # is not a defect: they are dropped before any score check applies.
        if self._scores is None:
            scores, positions = _NO_SCORES, _NO_POSITIONS
        else:
            scores, positions = self._check_scores(window), self._all_positions
        self._check_embedding(window)

        # Only now, so a refused window leaves nothing for the next one to be
        # compared against and no array the adapter still owns.
        self._last_start = window.start
        self._accepted += 1
        return AcceptedWindow(
            recording=self._open(),
            start=window.start,
            end=window.end,
            scores=scores,
            score_indices=positions,
            embedding=None if window.embedding is None else window.embedding.copy(),
        )

    def _accept_silent(self, window: WindowOutput) -> AcceptedWindow:
        """Accept a window the adapter marked silent, which must carry nothing."""
        # A head has no audio, so it has no silent window of its own. One here would take
        # the place of a row that has an embedding.
        if isinstance(self._card, HeadCard):
            raise self._refuse(
                errors.SILENT_HEAD_WINDOW,
                window,
                "a head cannot mark a window silent; its input rows all have embeddings",
            )
        # Refused even when the work requested no scores: an adapter that marks a window
        # silent and also scores it has a defect.
        if window.scores is not None or window.embedding is not None:
            raise self._refuse(
                errors.SILENT_WINDOW_HAS_OUTPUTS,
                window,
                "a silent window carries no scores and no embedding",
            )
        self._last_start = window.start
        self._accepted += 1
        return AcceptedWindow(
            recording=self._open(),
            start=window.start,
            end=window.end,
            scores=_NO_SCORES,
            score_indices=_NO_POSITIONS,
            embedding=None,
            silent=True,
        )

    def _open(self) -> RecordingRef:
        return self._recordings[self._open_recording]

    def _check_expected_window(self, window: WindowOutput) -> None:
        # Exact: the window's bounds are the row's float64 values copied, so any
        # difference is a moved window.
        if self._expected is None:
            return
        starts, ends = self._expected
        row = self._accepted
        if row >= len(starts):
            raise self._refuse(
                errors.HEAD_WINDOWS_DISAGREE_WITH_INPUT,
                window,
                f"the input has {len(starts)} rows, so there is no row for the window "
                f"at {window.start}",
            )
        if window.start != starts[row] or window.end != ends[row]:
            raise self._refuse(
                errors.HEAD_WINDOWS_DISAGREE_WITH_INPUT,
                window,
                f"window {row} spans {window.start} to {window.end}, but row {row} of the "
                f"input spans {float(starts[row])} to {float(ends[row])}",
            )

    def _check_bounds(self, window: WindowOutput) -> None:
        if not math.isfinite(window.start) or not math.isfinite(window.end):
            raise self._refuse(
                errors.WINDOW_BOUNDS_INVALID,
                window,
                f"window bounds must be finite, got {window.start} to {window.end}",
            )
        if window.end <= window.start:
            raise self._refuse(
                errors.WINDOW_BOUNDS_INVALID,
                window,
                f"window end must be past its start, got {window.start} to {window.end}",
            )

    def _check_order(self, window: WindowOutput) -> None:
        if self._last_start is None or window.start > self._last_start:
            return
        if window.start == self._last_start:
            raise self._refuse(
                errors.DUPLICATE_WINDOW,
                window,
                f"recording {errors.get_recording_name(self._open())} already produced a window at "
                f"{window.start}",
            )
        raise self._refuse(
            errors.WINDOW_OUT_OF_ORDER,
            window,
            f"window at {window.start} arrived after {self._last_start}",
        )

    def _check_geometry(self, window: WindowOutput) -> None:
        # A start just below a multiple leaves a remainder of nearly a whole hop, so
        # measure to the nearer multiple. Python's %, unlike math.fmod, is never negative.
        hop = self._geometry.hop
        remainder = window.start % hop
        off_grid = min(remainder, hop - remainder)
        if off_grid > GRID_ALLOWANCE * hop:
            raise self._refuse(
                errors.WINDOW_OFF_GEOMETRY,
                window,
                f"start {window.start} is {off_grid} from a multiple of hop {hop}",
            )

        span = window.end - window.start
        declared = self._geometry.window_duration
        if abs(span - declared) > GRID_ALLOWANCE * declared:
            raise self._refuse(
                errors.WINDOW_OFF_GEOMETRY,
                window,
                f"window spans {span}, not the {declared} the recipe declares",
            )

    def _check_within_recording(self, window: WindowOutput) -> None:
        if window.start < 0:
            raise self._refuse(
                errors.WINDOW_OUTSIDE_RECORDING,
                window,
                f"start {window.start} is before the recording",
            )
        duration = self._recordings[self._open_recording].duration_seconds
        if duration is None:
            return
        if window.start >= duration:
            raise self._refuse(
                errors.WINDOW_OUTSIDE_RECORDING,
                window,
                f"start {window.start} is at or past the recording's {duration} s",
            )
        if self._geometry.pad == "drop" and window.end > duration:
            raise self._refuse(
                errors.WINDOW_OUTSIDE_RECORDING,
                window,
                f"end {window.end} is past the recording's {duration} s "
                "under the drop policy",
            )

    def _check_scores(self, window: WindowOutput) -> np.ndarray:
        """Return the engine's own float64 copy of the window's row, after checking it."""
        row = window.scores
        if not isinstance(row, np.ndarray) or row.ndim != 1 or row.dtype not in _ROW_DTYPES:
            raise self._refuse_row(window, row)
        # Checked as a copy, so the adapter can reuse its array once this returns.
        scores = np.array(row, dtype=np.float64, copy=True)
        # The values first, so a bad value is reported before a wrong length.
        self._check_score_values(window, scores)
        if len(scores) != len(self._registry.entries):
            raise self._refuse_row(window, row)
        return scores

    def _check_score_values(self, window: WindowOutput, scores: np.ndarray) -> None:
        low, high = SCORE_RANGE
        # A NaN fails both comparisons, so it is outside the range too.
        outside = ~((scores >= low) & (scores <= high))
        if not outside.any():
            return
        position = int(np.argmax(outside))
        entries = self._registry.entries
        where = (
            f"for {entries[position].label!r}"
            if position < len(entries)
            else f"at position {position}, past the registry's {len(entries)} labels,"
        )
        raise self._refuse(
            errors.SCORE_OUT_OF_DOMAIN,
            window,
            f"score {float(scores[position])} {where} is outside the score range "
            f"[{low}, {high}]",
        )

    def _refuse_row(self, window: WindowOutput, row: object) -> errors.EngineError:
        if row is None:
            given = "none"
        elif isinstance(row, np.ndarray):
            given = f"shape {row.shape} and dtype {row.dtype}"
        else:
            given = f"a {type(row).__name__}"
        return self._refuse(
            errors.INCOMPLETE_FULL_SCORES,
            window,
            f"this model emits every label, so each window must carry a 1-D float32 or "
            f"float64 row with one score for each of registry "
            f"{self._registry.fingerprint}'s {len(self._registry.entries)} labels, "
            f"got {given}",
        )

    def _check_embedding(self, window: WindowOutput) -> None:
        if window.embedding is None:
            return
        self._check_embedding_was_asked_for(window)
        self._check_embedding_shape(window)
        if not np.isfinite(window.embedding).all():
            raise self._refuse(
                errors.EMBEDDING_NOT_FINITE,
                window,
                "embedding carries a value that is not finite",
            )

    def _check_embedding_was_asked_for(self, window: WindowOutput) -> None:
        if not self._expect_embeddings:
            raise self._refuse(
                errors.UNEXPECTED_EMBEDDING,
                window,
                "this work requested no embeddings",
            )

    def _check_embedding_shape(self, window: WindowOutput) -> None:
        """Refuse a mismatch rather than cast, reshape or copy it into shape."""
        embedding = window.embedding
        if embedding.ndim != 1:
            raise self._refuse(
                errors.MALFORMED_EMBEDDING,
                window,
                f"embedding must be 1-D, got shape {embedding.shape}",
            )
        declared = self._embedding_dtype
        # Compared as dtypes, not as dtype names: a non-native byte order reports the
        # same name, passes every other check here and narrows through astype, so a
        # name comparison would let it reach storage as bytes in the wrong order.
        if embedding.dtype != declared:
            raise self._refuse(
                errors.MALFORMED_EMBEDDING,
                window,
                f"embedding must be {declared}, got {embedding.dtype}",
            )
        if not embedding.flags["C_CONTIGUOUS"]:
            raise self._refuse(
                errors.MALFORMED_EMBEDDING, window, "embedding must be C-contiguous"
            )
        if embedding.size != self._card.embedding_dim:
            raise self._refuse(
                errors.MALFORMED_EMBEDDING,
                window,
                f"embedding must be {self._card.embedding_dim} values wide, "
                f"got {embedding.size}",
            )

    def _refuse(self, code: str, window: WindowOutput, detail: str) -> errors.EngineError:
        return errors.EngineError(
            code,
            errors.ACCEPT_WINDOW,
            detail,
            recording=self._open(),
            window_start_s=window.start,
        )
