# lshdedup

MinHash + LSH near-duplicate detection for RAG corpora at index time.
Rust core, Python frontend.

## The problem

Your RAG corpus has near-duplicate documents — the same article scraped from
two sites, the same FAQ rewritten with whitespace differences, the same
contract page across product variants. Indexing all of them wastes vector
storage and dilutes retrieval quality.

All-pairs cosine similarity over embeddings finds them, but is O(n²) and
expensive in API calls. The classical answer is **MinHash + LSH**: a fixed-
size signature per document and a banded hash index that finds candidate
near-duplicates in roughly O(n) at corpus build time.

`lshdedup` is that, in Rust, fast enough to dedupe a million-document corpus
in seconds.

## Install

```bash
pip install lshdedup
```

## 30-second quickstart

```python
from lshdedup import Index, Config

idx = Index(Config(num_hashes=128, bands=32, shingle_size=5))

idx.insert("doc-1", "the quick brown fox jumps over the lazy dog")
idx.insert("doc-2", "a quick brown fox jumps over a lazy dog")          # near-dup
idx.insert("doc-3", "completely unrelated text about gardening")

for hit in idx.near_duplicates("the quick brown fox jumps over the lazy dog", min_similarity=0.5):
    print(hit.id, hit.similarity)
```

## API

```python
@dataclass
class Config:
    num_hashes: int = 128            # MinHash signature length
    bands: int = 32                  # LSH bands; rows-per-band = num_hashes / bands
    shingle_size: int = 5            # k for k-shingle (chars or words)
    shingle_unit: str = "char"       # "char" or "word"
    seed: int = 0                    # for reproducibility

class Index:
    def __init__(self, config: Config) -> None: ...
    def insert(self, id: str, text: str) -> None: ...
    def signature(self, text: str) -> list[int]: ...
    def near_duplicates(self, text: str, *, min_similarity: float = 0.7) -> list[Hit]: ...
    def __len__(self) -> int: ...

@dataclass
class Hit:
    id: str
    similarity: float
```

## License

Dual-licensed under MIT or Apache-2.0 at your option.
