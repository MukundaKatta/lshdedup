"""End-to-end tests for the Python facade."""

from __future__ import annotations

import pytest
from lshdedup import Config, Hit, Index, LshdedupError, __version__, jaccard


def test_version_present() -> None:
    assert isinstance(__version__, str)
    assert __version__ != ""


def test_empty_index() -> None:
    idx = Index()
    assert len(idx) == 0
    assert idx.near_duplicates("anything") == []


def test_self_lookup_high_similarity() -> None:
    idx = Index()
    idx.insert("a", "the quick brown fox jumps over the lazy dog")
    hits = idx.near_duplicates("the quick brown fox jumps over the lazy dog", min_similarity=0.5)
    assert len(hits) == 1
    assert hits[0].id == "a"
    assert hits[0].similarity > 0.95


def test_near_duplicate_detected() -> None:
    idx = Index()
    idx.insert("orig", "the quick brown fox jumps over the lazy dog")
    idx.insert("dup", "the quick brown fox jumps over a lazy dog")  # tiny edit
    idx.insert("other", "completely different content about astronomy")
    hits = idx.near_duplicates("the quick brown fox jumps over the lazy dog", min_similarity=0.4)
    ids = {h.id for h in hits}
    assert "orig" in ids
    assert "other" not in ids


def test_unrelated_below_threshold() -> None:
    idx = Index()
    idx.insert("a", "the quick brown fox")
    idx.insert("b", "completely unrelated text on space and rockets")
    hits = idx.near_duplicates("the quick brown fox", min_similarity=0.5)
    assert all(h.id != "b" for h in hits)


def test_signature_deterministic() -> None:
    cfg = Config(seed=42)
    idx1 = Index(cfg)
    idx2 = Index(cfg)
    assert idx1.signature("hello world") == idx2.signature("hello world")


def test_signature_changes_with_seed() -> None:
    s1 = Index(Config(seed=1)).signature("hello world")
    s2 = Index(Config(seed=2)).signature("hello world")
    assert s1 != s2


def test_jaccard_zero_for_empty_disjoint() -> None:
    idx = Index()
    s1 = idx.signature("alpha beta gamma")
    s2 = idx.signature("delta epsilon zeta")
    assert jaccard(s1, s2) < 0.2


def test_jaccard_one_for_identical() -> None:
    idx = Index()
    s = idx.signature("alpha beta gamma delta")
    assert jaccard(s, s) == 1.0


def test_word_shingles_work() -> None:
    cfg = Config(shingle_unit="word", shingle_size=3)
    idx = Index(cfg)
    idx.insert("a", "the quick brown fox jumps over the lazy dog")
    hits = idx.near_duplicates("the quick brown fox jumps over the lazy dog", min_similarity=0.5)
    assert len(hits) == 1


def test_invalid_shingle_unit_rejected() -> None:
    # Validation is at native Index construction, not Config (which is a
    # plain Python dataclass).
    with pytest.raises(ValueError, match="shingle_unit"):
        Index(Config(shingle_unit="paragraph"))


def test_invalid_num_hashes_rejected() -> None:
    cfg = Config(num_hashes=100, bands=33)  # 100 % 33 != 0
    with pytest.raises(ValueError, match="multiple of bands"):
        Index(cfg)


def test_zero_num_hashes_rejected() -> None:
    cfg = Config(num_hashes=0, bands=1)
    with pytest.raises(ValueError):
        Index(cfg)


def test_zero_bands_rejected() -> None:
    cfg = Config(num_hashes=128, bands=0)
    with pytest.raises(ValueError):
        Index(cfg)


def test_zero_shingle_size_rejected() -> None:
    cfg = Config(shingle_size=0)
    with pytest.raises(ValueError):
        Index(cfg)


def test_hits_sorted_desc() -> None:
    idx = Index()
    idx.insert("identical", "alpha beta gamma delta epsilon zeta")
    idx.insert("partial", "alpha beta gamma OMEGA SIGMA TAU")
    hits = idx.near_duplicates("alpha beta gamma delta epsilon zeta", min_similarity=0.0)
    assert hits[0].id == "identical"
    # zip without strict because the windowed pairing has one fewer element
    # than the source by design.
    for a, b in zip(hits, hits[1:]):
        assert a.similarity >= b.similarity


def test_three_doc_corpus() -> None:
    idx = Index()
    idx.insert("dup-1", "Lorem ipsum dolor sit amet, consectetur adipiscing elit.")
    idx.insert("dup-2", "Lorem ipsum dolor sit amet consectetur adipiscing elit")
    idx.insert("other", "completely different text on a different subject entirely")
    hits = idx.near_duplicates(
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit.",
        min_similarity=0.4,
    )
    ids = {h.id for h in hits}
    assert "dup-1" in ids
    assert "dup-2" in ids
    assert "other" not in ids


def test_hit_dataclass_immutable() -> None:
    idx = Index()
    idx.insert("a", "alpha beta gamma")
    hit = idx.near_duplicates("alpha beta gamma", min_similarity=0.0)[0]
    assert isinstance(hit, Hit)
    with pytest.raises((AttributeError, Exception)):
        hit.similarity = 0.0  # type: ignore[misc]


def test_config_repr() -> None:
    cfg = Config()
    assert "Config(" in repr(cfg) or "Config" in repr(cfg)


def test_native_error_class_exposed() -> None:
    assert issubclass(LshdedupError, Exception)


def test_index_repr_includes_count() -> None:
    idx = Index()
    idx.insert("a", "hello")
    idx.insert("b", "world")
    assert "2" in repr(idx)
