"""Hybrid retrieval: fuse keyword and embedding rankings."""

import logging
from collections import defaultdict

from medical_chatbot.chat import Language
from medical_chatbot.knowledge.interfaces import MedicalRetriever, RetrievedPassage


logger = logging.getLogger(__name__)


class HybridMedicalRetriever:
    """Combine a lexical and a dense retriever with reciprocal rank fusion.

    Each retriever contributes ``weight / (rrf_k + rank)`` for every passage it
    returns, so a passage both agree on rises to the top, and a passage only
    one of them found can still be included. RRF uses ranks, not raw scores,
    so BM25 scores and cosine similarities never need to be calibrated
    against each other.

    The lexical retriever is local and deterministic. If the dense one fails
    (embedding service down, bad output), its results are skipped and the
    lexical ranking is returned on its own.
    """

    def __init__(
        self,
        lexical: MedicalRetriever,
        dense: MedicalRetriever,
        *,
        rrf_k: int = 60,
        candidates: int = 10,
        lexical_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1")
        if candidates < 1:
            raise ValueError("candidates must be at least 1")
        self._lexical = lexical
        self._dense = dense
        self._rrf_k = rrf_k
        self._candidates = candidates
        self._lexical_weight = lexical_weight
        self._dense_weight = dense_weight

    def retrieve(
        self,
        query: str,
        language: Language,
        limit: int = 3,
    ) -> list[RetrievedPassage]:
        if limit < 1:
            raise ValueError("retrieval limit must be at least 1")

        candidates = max(self._candidates, limit)
        rankings = [
            (
                self._lexical_weight,
                self._lexical.retrieve(query, language, candidates),
            )
        ]
        try:
            dense_results = self._dense.retrieve(query, language, candidates)
        except Exception:
            logger.warning(
                "dense retrieval failed; using lexical results only",
                exc_info=True,
            )
        else:
            rankings.append((self._dense_weight, dense_results))

        scores: dict[str, float] = defaultdict(float)
        passages: dict[str, RetrievedPassage] = {}
        for weight, ranking in rankings:
            for rank, passage in enumerate(ranking, start=1):
                scores[passage.id] += weight / (self._rrf_k + rank)
                passages[passage.id] = passage

        ordered = sorted(scores, key=lambda passage_id: (-scores[passage_id], passage_id))
        return [passages[passage_id] for passage_id in ordered[:limit]]
