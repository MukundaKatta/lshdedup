//! PyO3 bindings exposing `lshdedup_core` as `lshdedup._native`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use lshdedup_core::{Config, DedupError, Hit, Index, ShingleUnit};

pyo3::create_exception!(_native, LshdedupError, pyo3::exceptions::PyException);

fn map_err(e: DedupError) -> PyErr {
    match e {
        DedupError::InvalidConfig(_) => PyValueError::new_err(e.to_string()),
    }
}

fn shingle_unit_from_str(s: &str) -> PyResult<ShingleUnit> {
    Ok(match s {
        "char" => ShingleUnit::Char,
        "word" => ShingleUnit::Word,
        other => {
            return Err(PyValueError::new_err(format!(
                "shingle_unit must be 'char' or 'word', got {other:?}"
            )));
        }
    })
}

#[pyclass(name = "Config", module = "lshdedup._native", frozen)]
#[derive(Clone)]
struct PyConfig {
    inner: Config,
}

#[pymethods]
impl PyConfig {
    #[new]
    #[pyo3(signature = (*, num_hashes=128, bands=32, shingle_size=5, shingle_unit="char", seed=0))]
    fn new(
        num_hashes: usize,
        bands: usize,
        shingle_size: usize,
        shingle_unit: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let inner = Config {
            num_hashes,
            bands,
            shingle_size,
            shingle_unit: shingle_unit_from_str(shingle_unit)?,
            seed,
        };
        Ok(Self { inner })
    }

    #[getter]
    fn num_hashes(&self) -> usize {
        self.inner.num_hashes
    }
    #[getter]
    fn bands(&self) -> usize {
        self.inner.bands
    }
    #[getter]
    fn shingle_size(&self) -> usize {
        self.inner.shingle_size
    }
    #[getter]
    fn shingle_unit(&self) -> &'static str {
        match self.inner.shingle_unit {
            ShingleUnit::Char => "char",
            ShingleUnit::Word => "word",
        }
    }
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    fn __repr__(&self) -> String {
        format!(
            "Config(num_hashes={}, bands={}, shingle_size={}, shingle_unit={:?}, seed={})",
            self.inner.num_hashes,
            self.inner.bands,
            self.inner.shingle_size,
            self.shingle_unit(),
            self.inner.seed,
        )
    }
}

#[pyclass(name = "Hit", module = "lshdedup._native", frozen)]
#[derive(Clone)]
struct PyHit {
    inner: Hit,
}

#[pymethods]
impl PyHit {
    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }
    #[getter]
    fn similarity(&self) -> f64 {
        self.inner.similarity
    }
    fn __repr__(&self) -> String {
        format!(
            "Hit(id={:?}, similarity={:.4})",
            self.inner.id, self.inner.similarity
        )
    }
}

#[pyclass(name = "Index", module = "lshdedup._native")]
struct PyIndex {
    inner: Index,
}

#[pymethods]
impl PyIndex {
    #[new]
    #[pyo3(signature = (config=None))]
    fn new(config: Option<&PyConfig>) -> PyResult<Self> {
        let cfg = config.map(|c| c.inner.clone()).unwrap_or_default();
        let inner = Index::new(cfg).map_err(map_err)?;
        Ok(Self { inner })
    }

    fn insert(&mut self, py: Python<'_>, id: &str, text: &str) -> PyResult<()> {
        let id = id.to_owned();
        let text = text.to_owned();
        py.allow_threads(move || self.inner.insert(id, &text))
            .map_err(map_err)
    }

    fn signature(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        let text = text.to_owned();
        py.allow_threads(move || self.inner.signature(&text))
    }

    #[pyo3(signature = (text, *, min_similarity=0.7))]
    fn near_duplicates(&self, py: Python<'_>, text: &str, min_similarity: f64) -> Vec<PyHit> {
        let text = text.to_owned();
        let raw = py.allow_threads(move || self.inner.near_duplicates(&text, min_similarity));
        raw.into_iter().map(|inner| PyHit { inner }).collect()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyString>> {
        Ok(PyString::new(
            py,
            &format!("Index(docs={})", self.inner.len()),
        ))
    }
}

/// Module-level helper: Jaccard similarity between two signatures.
#[pyfunction]
fn jaccard(sig_a: Vec<u32>, sig_b: Vec<u32>) -> f64 {
    Index::jaccard(&sig_a, &sig_b)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("LshdedupError", m.py().get_type::<LshdedupError>())?;
    m.add_class::<PyConfig>()?;
    m.add_class::<PyHit>()?;
    m.add_class::<PyIndex>()?;
    m.add_function(wrap_pyfunction!(jaccard, m)?)?;
    Ok(())
}
