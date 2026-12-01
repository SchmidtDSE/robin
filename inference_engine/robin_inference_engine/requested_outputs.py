"""Find each kind of requested output in a work, and the scores request it stages."""

from typing import get_args

from robin_contracts.cards import SCORE_RANGE
from robin_contracts.output_contracts import (
    DetectionsRequest,
    EmbeddingsRequest,
    ScoresContractId,
    ScoresRequest,
    ThresholdPolicy,
)
from robin_contracts.work import InferenceWork


def scores_request(work: InferenceWork) -> ScoresRequest | None:
    """The work's scores request, or None if it asks for no scores."""
    return next((one for one in work.outputs if isinstance(one, ScoresRequest)), None)


def embeddings_request(work: InferenceWork) -> EmbeddingsRequest | None:
    """The work's embeddings request, or None if it asks for no embeddings."""
    return next((one for one in work.outputs if isinstance(one, EmbeddingsRequest)), None)


def detections_request(work: InferenceWork) -> DetectionsRequest | None:
    """The work's detections request, or None if it asks for no detections."""
    return next((one for one in work.outputs if isinstance(one, DetectionsRequest)), None)


def get_staged_scores_request(work: InferenceWork) -> ScoresRequest | None:
    """Return the scores request whose scores the engine keeps and stages for the work.

    This is the work's own scores request, if it has one. For detections alone, it is a
    request derived from the detection policy, which keeps exactly the scores the policy
    can select. A top-k policy with no floor gets the lowest score, `0.0`, as its floor,
    because `top_k` retention needs one. Returns None when the work asks for neither
    scores nor detections.
    """
    requested = scores_request(work)
    if requested is not None:
        return requested
    detections = detections_request(work)
    if detections is None:
        return None
    contract_id: ScoresContractId = get_args(ScoresContractId)[0]
    policy = detections.policy
    if isinstance(policy, ThresholdPolicy):
        return ScoresRequest(
            contract_id=contract_id, retention="thresholded", min_score=policy.min_score
        )
    floor = SCORE_RANGE[0] if policy.min_score is None else policy.min_score
    return ScoresRequest(
        contract_id=contract_id, retention="top_k", top_k=policy.k, min_score=floor
    )
