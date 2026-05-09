"""MinHash + LSH near-duplicate detection for RAG corpora at index time.

The native module ``lshdedup._native`` does the hashing and LSH banding
in Rust. This module wraps it in a typed dataclass-shaped facade.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from typing import Final

from lshdedup._native import (
    Config as _NativeConfig,
)
from lshdedup._native import (
    Index as _NativeIndex,
)
from lshdedup._native import (
    LshdedupError,
    jaccard,
)


def _read_version() -> str:
    try:
        return metadata.version("lshdedup")
    except metadata.PackageNotFoundError:
        return "0.0.0"


__version__: Final[str] = _read_version()

__all__ = [
    "Config",
    "Hit",
    "Index",
    "LshdedupError",
    "__version__",
    "jaccard",
]


@dataclass(frozen=True)
class Config:
    """Index configuration."""

    num_hashes: int = 128
    bands: int = 32
    shingle_size: int = 5
    shingle_unit: str = "char"
    seed: int = 0


@dataclass(frozen=True)
class Hit:
    """One match returned by [`Index.near_duplicates`]."""

    id: str
    similarity: float


class Index:
    """MinHash + LSH index. Insert documents, then query."""

    def __init__(self, config: Config | None = None) -> None:
        cfg = config or Config()
        native_cfg = _NativeConfig(
            num_hashes=cfg.num_hashes,
            bands=cfg.bands,
            shingle_size=cfg.shingle_size,
            shingle_unit=cfg.shingle_unit,
            seed=cfg.seed,
        )
        self._inner = _NativeIndex(native_cfg)

    def insert(self, id: str, text: str) -> None:
        """Add a document. Duplicate ids are allowed but discouraged."""
        self._inner.insert(id, text)

    def signature(self, text: str) -> list[int]:
        """Compute the MinHash signature for `text` (no insertion)."""
        return list(self._inner.signature(text))

    def near_duplicates(self, text: str, *, min_similarity: float = 0.7) -> list[Hit]:
        """Return indexed docs above `min_similarity`, sorted desc."""
        raw = self._inner.near_duplicates(text, min_similarity=min_similarity)
        return [Hit(id=h.id, similarity=h.similarity) for h in raw]

    def __len__(self) -> int:
        return len(self._inner)

    def __repr__(self) -> str:
        return repr(self._inner)
