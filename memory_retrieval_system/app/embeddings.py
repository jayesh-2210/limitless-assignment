"""
embeddings.py -- optional embedding provider wrapper (graceful degradation).

REVIEW ITEM 6 (embedding dimension hardcoded to 1536):
    The `messages.embedding` column in schema.sql is `vector(1536)` --
    pgvector requires a fixed dimensionality, so this can't be made
    "generic" at the database layer. 1536 matches OpenAI's
    text-embedding-3-small / text-embedding-ada-002.

    What we CAN do at the application layer is make that assumption loud
    and centralized: `EMBEDDING_DIM` lives in exactly one place, every
    provider implementation must assert its output matches it, and the
    module docstring + schema.sql comment both spell out that switching
    models with a different output size is a MIGRATION (new column,
    backfill, cutover), not a config change. Future maintainers should hit
    this comment before they hit a runtime shape-mismatch error.
"""

from __future__ import annotations

from typing import Optional, Protocol


# Single source of truth for the dimensionality baked into schema.sql's
# `vector(1536)` column. If you change embedding models to one with a
# different output size, you MUST: add a new `embedding_<dim>` column,
# backfill it, dual-write/cutover, then drop the old column -- updating
# this constant alone will just produce insert-time dimension errors.
EMBEDDING_DIM = 1536


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> list[float]:
        ...


class NullEmbeddingProvider:
    """
    The "no API key configured" provider -- always returns None, which
    causes retrieval.py to skip the vector path entirely and rely on FTS.
    This is what keeps the system "runs with no API keys" true by default.
    """

    def embed(self, text: str) -> Optional[list[float]]:
        return None


class OpenAIEmbeddingProvider:
    """
    Thin wrapper around an OpenAI-compatible embeddings client. Validates
    the returned vector's length against EMBEDDING_DIM so a model/config
    mismatch fails loudly at the call site instead of as a cryptic pgvector
    insert error three layers away.
    """

    def __init__(self, client, model: str = "text-embedding-3-small"):
        self._client = client
        self._model = model

    def embed(self, text: str) -> list[float]:
        response = self._client.embeddings.create(model=self._model, input=text)
        vector = response.data[0].embedding
        if len(vector) != EMBEDDING_DIM:
            raise ValueError(
                f"Embedding model '{self._model}' returned {len(vector)}-dim vectors, "
                f"but schema.sql commits to vector({EMBEDDING_DIM}). "
                f"Changing models with a different dimensionality requires a schema "
                f"migration -- see the EMBEDDING_DIM comment in embeddings.py."
            )
        return vector


def get_embedding_provider(api_key: Optional[str], client_factory=None) -> EmbeddingProvider:
    """
    Degradation entry point: no key -> NullEmbeddingProvider (FTS-only,
    matches the plan's "runs with no API keys" requirement); key present ->
    real provider. `client_factory` is injectable for tests.
    """
    if not api_key:
        return NullEmbeddingProvider()
    if client_factory is None:
        import openai  # imported lazily so the dependency is optional

        client_factory = lambda: openai.OpenAI(api_key=api_key)
    return OpenAIEmbeddingProvider(client_factory())
