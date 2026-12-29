//! # tenspile._native: the Rust half of the Python package
//!
//! The compiled module that the Python package `tenspile` (in `python/tenspile/`) imports: tenslib's converter, which
//! the `tenspile` program uses too, so that the two write the same files.
//!
//! ```text
//!   Python caller
//!     |  tenspile.save(model, "out.gguf", choose, change=merge)
//!     v
//!   python/tenspile/__init__.py     what the formats are given as (a name, a function, a recipe) to a format a tensor
//!     |  choices(path): the tensors to choose for    save(path, out, formats, change, ...)
//!     v
//!   this module                     calls the converter, and Python's function for each tensor's new values
//!     |
//!     v
//!   tenslib::convert::Source        reads, renames, converts and writes a tensor at a time
//! ```
//!
//! A tensor's *GGUF name* (`blk.0.attn_q.weight`) is the one it is written under; its *origin* is the name it has in
//! the model's own files (`model.layers.0.self_attn.q_proj.weight`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;
use tenslib::canonical::{ArrayValue, TensorData, TypedValue};
use tenslib::convert::imatrix::ImportanceMatrix;
use tenslib::convert::presets::file_type_code;
use tenslib::convert::{Recipe, Source, TypePlan, fitting_type};
use tenslib::dtype::DTypeId;
use tenslib::error::Error;

pyo3::create_exception!(tenspile, TenspileError, PyValueError, "A file that cannot be made, and why.");

/// A tenslib error as Python's: an `OSError` with its number for a file the system would not give (so that a missing one
/// is a `FileNotFoundError`), else `TenspileError`.
fn to_python(error: Error) -> PyErr {
    match &error {
        Error::Io { path, source } => match source.raw_os_error() {
            Some(number) => PyOSError::new_err((number, source.to_string(), path.display().to_string())),
            None => PyOSError::new_err(error.to_string()),
        },
        _ => TenspileError::new_err(error.to_string()),
    }
}

/// The format GGUF calls `name`, in any case.
fn format(name: &str) -> PyResult<DTypeId> {
    DTypeId::from_ggml_name(&name.to_uppercase())
        .map(|g| g.dtype)
        .ok_or_else(|| TenspileError::new_err(format!("{name:?} is not a GGUF number format (Q6_K, IQ4_XS, F16, ...)")))
}

/// GGUF's name for a format.
fn name_of(dtype: DTypeId) -> &'static str {
    dtype.ggml_type().map_or(dtype.name(), |g| g.name)
}

/// The formats of a file: a recipe's, or one for each GGUF name.
enum Formats {
    Recipe(Recipe),
    Named(HashMap<String, DTypeId>),
}

impl Formats {
    fn new(recipe: Option<&str>, named: Option<HashMap<String, String>>) -> PyResult<Self> {
        match (recipe, named) {
            (Some(text), _) => Recipe::parse(text).map(Formats::Recipe).map_err(to_python),
            (None, named) => {
                let named = named.unwrap_or_default().into_iter();
                Ok(Formats::Named(named.map(|(n, f)| Ok((n, format(&f)?))).collect::<PyResult<_>>()?))
            }
        }
    }

    /// The format for a tensor, as a recipe gives it: one that fits its rows, where the one asked for does not.
    fn of(&self, name: &str, shape: &[u64], stored: DTypeId) -> DTypeId {
        match self {
            Formats::Recipe(recipe) => recipe.format_for(name, shape),
            Formats::Named(named) => {
                fitting_type(named.get(name).copied().unwrap_or(stored), shape.last().copied().unwrap_or(1))
            }
        }
    }

    fn file_type(&self) -> Option<u32> {
        match self {
            Formats::Recipe(recipe) => recipe.file_type(),
            Formats::Named(_) => None,
        }
    }
}

/// A tensor whose format is chosen: its GGUF name, its origin (the first of them, where several are joined), its
/// dimensions (outermost first) and its format in the model's files.
type Choice = (String, Option<String>, Vec<u64>, &'static str);

/// The tensors of the model at `path` whose format is chosen, in the order of the file. The others (norms and other
/// small ones) are written F32, or as the model needs them.
#[pyfunction]
fn choices(py: Python<'_>, path: PathBuf) -> PyResult<Vec<Choice>> {
    let choices = py.detach(|| Source::open(&path)?.choices()).map_err(to_python)?;
    Ok(choices.into_iter().map(|c| (c.name, c.origin, c.shape, name_of(c.stored))).collect())
}

/// A tensor of a file: its GGUF name, its dimensions (outermost first), its format and its bytes.
type Written = (String, Vec<u64>, &'static str, usize);

/// Every tensor of the file [`save`] would write, in its order.
#[pyfunction]
#[pyo3(signature = (path, recipe, formats))]
fn plan(
    py: Python<'_>,
    path: PathBuf,
    recipe: Option<&str>,
    formats: Option<HashMap<String, String>>,
) -> PyResult<Vec<Written>> {
    let formats = Formats::new(recipe, formats)?;
    let choose = |name: &str, shape: &[u64], stored: DTypeId| formats.of(name, shape, stored);
    let plan = TypePlan::Each { choose: &choose, file_type: formats.file_type() };
    let planned = py.detach(|| Source::open(&path)?.plan(&plan)).map_err(to_python)?;
    let bytes = |shape: &[u64], d: DTypeId| d.bytes_for(shape.iter().product::<u64>() as usize).unwrap_or(0);
    Ok(planned.tensors.into_iter().map(|(n, s, d)| (n, s.clone(), name_of(d), bytes(&s, d))).collect())
}

/// What Python's `change` gave for a tensor: None, its new values' bytes as a uint8 array, which is copied, or the path
/// of a file that holds them, which is mapped.
fn new_values(given: &Bound<'_, PyAny>) -> PyResult<Option<TensorData>> {
    if given.is_none() {
        return Ok(None);
    }
    if let Ok(path) = given.extract::<PathBuf>() {
        let mapped = tensmem::mmap::map_file(&path).map_err(|e| to_python(e.into()))?;
        let len = mapped.len();
        return TensorData::new(Arc::new(mapped), 0, len).map(Some).map_err(to_python);
    }
    let bytes: PyReadonlyArray1<'_, u8> = given.extract()?;
    TensorData::from_bytes(bytes.as_slice()?).map(Some).map_err(to_python)
}

/// A header key's value: text, true or false, a whole number (uint32, as GGUF's descriptive keys have them), another
/// number (float32) or a list of texts.
fn header_value(key: &str, v: &Bound<'_, PyAny>) -> PyResult<TypedValue> {
    if v.is_instance_of::<PyBool>() {
        return Ok(TypedValue::Bool(v.extract()?));
    }
    if let Ok(text) = v.extract::<String>() {
        return Ok(TypedValue::String(text));
    }
    if let Ok(number) = v.extract::<u32>() {
        return Ok(TypedValue::U32(number));
    }
    if let Ok(number) = v.extract::<f32>() {
        return Ok(TypedValue::F32(number));
    }
    if let Ok(texts) = v.extract::<Vec<String>>() {
        return Ok(TypedValue::Array(ArrayValue::String(texts)));
    }
    Err(PyTypeError::new_err(format!("metadata {key}: {} is not text, a number or a list of texts", v.repr()?)))
}

/// Writes the GGUF file `out` from the model at `path`: the formats a recipe's text gives, or `formats` (GGUF name to
/// format). `change(origin)` gives a tensor's new values ([`new_values`]); `metadata` are keys for the file's
/// header; `file_type` names the mix there, in place of a recipe's. Returns the number of tensors and the file's bytes.
#[pyfunction]
#[pyo3(signature = (path, out, recipe, formats, change, imatrix, metadata, file_type))]
#[expect(clippy::too_many_arguments, reason = "each is an argument of the Python function this serves")]
fn save(
    py: Python<'_>,
    path: PathBuf,
    out: PathBuf,
    recipe: Option<&str>,
    formats: Option<HashMap<String, String>>,
    change: Option<Py<PyAny>>,
    imatrix: Option<PathBuf>,
    metadata: Vec<(String, Bound<'_, PyAny>)>,
    file_type: Option<&str>,
) -> PyResult<(usize, u64)> {
    let formats = Formats::new(recipe, formats)?;
    let file_type = match file_type {
        Some(name) => Some(file_type_code(name).ok_or_else(|| {
            TenspileError::new_err(format!("{name:?} is not a file type GGUF has a number for (Q4_K_M, Q8_0, ...)"))
        })?),
        None => formats.file_type(),
    };
    let keys = metadata.iter().map(|(k, v)| Ok((k.clone(), header_value(k, v)?))).collect::<PyResult<Vec<_>>>()?;
    // What Python raised inside the conversion, which ends with an error of tenslib's in its place.
    let raised: Mutex<Option<PyErr>> = Mutex::new(None);
    let change = |name: &str| -> tenslib::error::Result<Option<TensorData>> {
        Python::attach(|py| {
            // A Ctrl-C is seen between tensors.
            py.check_signals()?;
            match &change {
                Some(change) => new_values(&change.bind(py).call1((name,))?),
                None => Ok(None),
            }
        })
        .map_err(|e: PyErr| {
            *raised.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
            Error::Unsupported { path: PathBuf::new(), detail: "stopped by Python".into() }
        })
    };
    let run = || {
        let choose = |name: &str, shape: &[u64], stored: DTypeId| formats.of(name, shape, stored);
        let plan = TypePlan::Each { choose: &choose, file_type };
        let matrix = imatrix.as_deref().map(ImportanceMatrix::read).transpose()?;
        let matrix = matrix.as_ref().zip(imatrix.as_deref());
        Source::open(&path)?.convert(&out, &plan, matrix, &keys, Some(&change))
    };
    // Other Python threads run meanwhile: the GIL is taken only for the calls into `change`.
    let done = py.detach(run);
    match (raised.into_inner().unwrap_or_else(|p| p.into_inner()), done) {
        (Some(e), _) => Err(e),
        (None, Ok(done)) => Ok((done.tensors, done.bytes)),
        (None, Err(e)) => Err(to_python(e)),
    }
}

/// The formats a tensor can be written in, by GGUF's names.
#[pyfunction]
fn formats() -> Vec<&'static str> {
    let floats = [DTypeId::Float32, DTypeId::Float16, DTypeId::Bfloat16];
    let written =
        |d: DTypeId| floats.contains(&d) || tenslib::quant::can_quantize(d) || tenslib::quant::can_quantize_weighted(d);
    DTypeId::ALL.iter().filter(|d| written(**d)).filter_map(|d| d.ggml_type()).map(|t| t.name).collect()
}

/// The module `tenspile._native`.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("TenspileError", module.py().get_type::<TenspileError>())?;
    module.add_function(wrap_pyfunction!(formats, module)?)?;
    module.add_function(wrap_pyfunction!(choices, module)?)?;
    module.add_function(wrap_pyfunction!(plan, module)?)?;
    module.add_function(wrap_pyfunction!(save, module)?)
}
