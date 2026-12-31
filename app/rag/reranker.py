"""Optional cross-encoder scoring of retrieved candidates."""

import numpy as np

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossEncoderReranker:
    """Pin a model commit; returned scores are logits, not probabilities.

    Reject oversized pairs so scoring never silently drops document content.
    """

    def __init__(
        self,
        model: str = DEFAULT_RERANKER,
        revision: str = DEFAULT_RERANKER_REVISION,
        local_files_only: bool = False,
    ) -> None:
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Use an immutable 40-character model commit SHA")
        from sentence_transformers import CrossEncoder

        self.model_name = model
        self.revision = revision
        self._model = CrossEncoder(
            model,
            revision=revision,
            device="cpu",
            trust_remote_code=False,
            local_files_only=local_files_only,
        )
        self._max_tokens = min(
            int(self._model.tokenizer.model_max_length),
            int(self._model.model.config.max_position_embeddings),
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        import torch

        pairs = [(query, text) for text in texts]
        for _, text in pairs:
            ids = self._model.tokenizer(
                query,
                text,
                truncation=False,
                add_special_tokens=True,
            )["input_ids"]
            if len(ids) > self._max_tokens:
                raise ValueError("Reranker query/document pair exceeds model token limit")
        scores = np.asarray(
            self._model.predict(
                pairs,
                batch_size=32,
                show_progress_bar=False,
                activation_fn=torch.nn.Identity(),
            )
        )
        if scores.shape != (len(texts),) or not np.isfinite(scores).all():
            raise ValueError("Use a single-output relevance cross-encoder")
        return [float(score) for score in scores]
