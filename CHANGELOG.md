# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-05-10

### Added
- `Index::save(path)` / `Index::load(path)` for JSON persistence.
  Stores `cfg`, the hash family `(a, b)`, and per-doc signatures. The
  runtime band-hash map is rebuilt on load. Signatures round-trip
  identically because seed and hash family are preserved.

## [0.1.0] - 2026-05-09

### Added

- Initial public release.
- Rust core crate `lshdedup-core` with MinHash + LSH banded indexing.
- Configurable signature length (default 128 hashes), bands (default 32),
  shingle size (default 5 chars), shingle unit (`Char` or `Word`).
- Deterministic via explicit `seed` parameter.
- `Index::insert(id, text)`, `Index::near_duplicates(text)`, `Index::signature(text)`,
  `Index::jaccard(sig_a, sig_b)`.
- Python package `lshdedup` with PyO3 bindings.
- abi3-py310 wheel: one wheel for CPython 3.10 through 3.13.

[Unreleased]: https://github.com/MukundaKatta/lshdedup/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/MukundaKatta/lshdedup/releases/tag/v0.1.1
[0.1.0]: https://github.com/MukundaKatta/lshdedup/releases/tag/v0.1.0
