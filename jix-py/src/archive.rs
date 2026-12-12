use std::borrow::Cow;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use jix_core::Array;
use jix_core::StorageBase;
use jix_core::storage::{CompactParams, StorageReadParamsMut};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::inspect::{PyStaticConstant, PyStaticExpr};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict};
use pyo3::{type_hint_identifier, type_hint_subscript};

use crate::PyArray;
use crate::array::{ResolvedParams, resolve_array_params};
use crate::ops::asarray;
use crate::util::IntoPyResult;

/// Load a compressed array from a `.jix` file or a file-like object.
///
/// Reading always runs constant-time (O(1)) sanity checks on the archive metadata: the file magic
/// header, the archive type tag, declared shape and block-shape consistency, and similar
/// fixed-size fields. Checks that scan structures growing with the array (O(data_size), most
/// notably the per-block offset table, one entry per block) can be costly for very large arrays,
/// and run only in `strict` mode.
///
/// Files written by earlier version of jix are readable.
///
/// Args:
///     path_or_reader: A file path or any seekable binary file-like object with `.read()`,
///         `.seek()`, and `.tell()` methods (e.g. `io.BytesIO`, an open file handle).
///     offset: Byte offset within the file to start reading from. Only supported when
///         `path_or_reader` is a file path. Defaults to `0`.
///     len: Number of bytes to read. Defaults to the file size minus `offset`. Must not run past
///         the end of the file or file-like object.
///     mmap: If `True`, maps the file into virtual address space instead of copying bytes onto
///         the heap; blocks are paged in on demand. Defaults to `False`. **Caution:** modifying
///         the file while the returned array is live has undefined behavior. Not supported for
///         file-like objects.
///     params: A dictionary with the optional key `read_size`, see
///         [`jix.compact()`][jix.compact]; other keys raise `TypeError`. The block shape, codec,
///         compression level and filters come from the archive, and arrays later compacted from
///         the result inherit them.
///     validation: How strictly the archive is validated:
///
///         - `None` (default): currently the same as `strict`; this may change.
///         - `minimal`: only the O(1) checks. For archives from a trusted source, where the
///             O(data_size) scans would add measurable overhead.
///         - `strict`: all checks, including the O(data_size) scans. Use it whenever the
///             archive's origin is untrusted or unverified.
///     mutable: If `True`, the result can be mutated with `a[index] = value`. Reads and
///         writes of a mutable array take a lock, so they cost a little more. Not supported
///         with `mmap=True`. Defaults to `False`.
///
/// Returns:
///     A [`jix.Array`][jix.Array] loaded from the file.
///
/// Examples:
///     ```python
///     import jix
///     import io
///
///     # Read the whole file
///     a = jix.read_array("data.jix")
///     assert a.shape == (4, 4)
///
///     # Read two arrays packed back-to-back in one file
///     with open("packed.jix", "wb") as f:
///         jix.write_array(a, f)
///         offset = f.tell()
///         jix.write_array(a, f)
///         total = f.tell()
///     b2 = jix.read_array("packed.jix", offset=offset, len=total - offset)
///
///     # Memory-mapped read (zero-copy, fast startup)
///     c = jix.read_array("large.jix", mmap=True)
///
///     # Read from an in-memory buffer
///     buf = io.BytesIO()
///     jix.write_array(a, buf)
///     buf.seek(0)
///     d = jix.read_array(buf)
///     ```
#[pyfunction]
#[pyo3(signature = (
    path_or_reader,
    *,
    params=None,
    offset=None,
    len=None,
    mmap=false,
    mutable=false,
    validation=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn read_array(
    py: Python,
    path_or_reader: &Bound<'_, PyAny>,
    params: Option<Bound<'_, PyDict>>,
    offset: Option<u64>,
    len: Option<u64>,
    mmap: bool,
    mutable: bool,
    validation: Option<ArchiveValidation>,
) -> PyResult<PyArray> {
    let params = resolve_array_params(py, params, &["read_size"])?;
    let validation = validation.map(|v| v.0).unwrap_or_default();
    if mmap && mutable {
        return Err(PyValueError::new_err(
            "mmap=True is not supported for mutable arrays",
        ));
    }

    if let Ok(path) = path_or_reader.extract::<Cow<'_, Path>>() {
        py.detach(|| {
            let offset = offset.unwrap_or(0);
            let len = match len {
                Some(len) => len,
                None => {
                    let file_len = path.metadata()?.len();
                    file_len
                        .checked_sub(offset)
                        .ok_or_else(|| PyValueError::new_err("offset is out of bounds"))?
                }
            };

            Ok(if !mmap {
                let mut array =
                    Array::read_from_file_with(&path, offset, len, validation).into_py_result()?;
                apply_read_params(&mut array, &params);
                PyArray::new_mut_maybe(array, mutable)
            } else {
                let mut array = unsafe {
                    Array::read_from_file_mmap(&path, offset, len, validation).into_py_result()?
                };
                apply_read_params(&mut array, &params);
                debug_assert!(!mutable);
                PyArray::new(array.into_any())
            })
        })
    } else if path_or_reader.hasattr("read")? {
        if offset.is_some() {
            return Err(PyValueError::new_err(
                "offset is not supported for file-like readers",
            ));
        }
        if mmap {
            return Err(PyValueError::new_err(
                "mmap=True is not supported for file-like readers",
            ));
        }
        // Can't detach the GIL since the reader is a Python object.
        let mut reader = BufReader::new(PyReader::new(path_or_reader.clone())?);
        let mut array = Array::read_from(&mut reader, len, validation).into_py_result()?;
        apply_read_params(&mut array, &params);

        // Leave the reader at the current position after reading the array, BufReader may have read ahead
        let read_ahead = reader.buffer().len() as i64;
        if read_ahead > 0 {
            reader.into_inner().seek(SeekFrom::Current(-read_ahead))?;
        }

        Ok(PyArray::new_mut_maybe(array, mutable))
    } else {
        Err(PyTypeError::new_err(format!(
            "Expected a file path or a file-like object with a 'read' method, got {path_or_reader:?}"
        )))
    }
}

/// Applies the `read_size` key of a parsed `params` dict.
pub(crate) fn apply_read_params<S: StorageBase + StorageReadParamsMut>(
    array: &mut Array<S>,
    params: &ResolvedParams,
) {
    if let Some(read_size) = params.read_size {
        array.read_params_mut().set_read_size(read_size);
    }
}

/// The `validation` mode of [`crate::archive::read_array`].
pub struct ArchiveValidation(pub jix_core::storage::ArchiveValidation);

impl<'a, 'py> FromPyObject<'a, 'py> for ArchiveValidation {
    type Error = PyErr;

    const INPUT_TYPE: PyStaticExpr = type_hint_subscript!(
        type_hint_identifier!("typing", "Literal"),
        PyStaticExpr::Constant {
            value: PyStaticConstant::Str("minimal")
        },
        PyStaticExpr::Constant {
            value: PyStaticConstant::Str("strict")
        }
    );

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        match obj.extract::<&str>()? {
            "minimal" => Ok(Self(jix_core::storage::ArchiveValidation::Minimal)),
            "strict" => Ok(Self(jix_core::storage::ArchiveValidation::Strict)),
            other => Err(PyValueError::new_err(format!(
                "invalid validation value: '{other}', expected 'minimal' or 'strict'"
            ))),
        }
    }
}

/// Write a compressed array to a file or a file-like object.
///
/// A compact array (the result of [`jix.compact()`][jix.compact] or
/// [`jix.read_array()`][jix.read_array]) streams its compressed blocks to the destination as they
/// are, with no decompression or re-compression. A lazy view (slice, arithmetic op chain, etc.)
/// is compressed on the fly, so the full data (compressed or decompressed) is never held in memory.
///
/// Args:
///     array: The array to write.
///     path_or_writer: A file path or any seekable binary file-like object with `.write()`,
///         `.seek()`, and `.tell()` methods (e.g. `io.BytesIO`, an open file handle). The writer
///         must support seeking backwards, so a file object opened in append mode (`"ab"`)
///         raises; use `append=True` with a path instead. As with `io.RawIOBase`,
///         `.write(b)` must only access `b` during the call, and must not keep `b` or any view of
///         it (a slice, `np.frombuffer(b)`, ...) after it returns. `b` points into jix's memory and
///         its release after the call is best effort: a view kept past it reads freed memory.
///     append: When `False` (default), the file is created and must not already exist.
///         When `True`, the array is appended to an existing file (or a new one is created).
///         Ignored when `path_or_writer` is a file-like object.
///     params: A dictionary with the optional keys `block_shape`, `block_size`, `codec`,
///         `compression_level`, `filters` and `split_byte_planes`, see
///         [`jix.compact()`][jix.compact]; other keys raise `TypeError` (`read_size` too, as it is
///         not stored in the file). Unset keys are inherited from the source array, except that
///         setting any of `codec`, `compression_level` or `filters` resets the other two to their
///         defaults. Ignored when the source is already compact.
///
/// Examples:
///     ```python
///     import jix
///     import io
///
///     a = jix.compact([[1.0, 2.0], [3.0, 4.0]])
///
///     # Write to a new file (file must not exist)
///     jix.write_array(a, "output.jix")
///
///     # Pack two arrays back-to-back into the same file
///     b = jix.compact([10, 20, 30])
///     jix.write_array(a, "packed.jix")
///     jix.write_array(b, "packed.jix", append=True)
///
///     # Write to an in-memory buffer
///     buf = io.BytesIO()
///     jix.write_array(a, buf)
///
///     # Streaming pipeline: read via mmap, apply a lazy op, write without materializing
///     src = jix.read_array("large.jix", mmap=True)
///     view = src.exp() + 1.0
///     with open("modified.jix", "wb") as f:
///         jix.write_array(view, f)
///     ```
#[pyfunction]
#[pyo3(signature = (array, path_or_writer, *, append=false, params=None))]
pub fn write_array(
    array: &Bound<'_, PyAny>,
    path_or_writer: &Bound<'_, PyAny>,
    append: bool,
    params: Option<Bound<'_, PyDict>>,
) -> PyResult<()> {
    let array = asarray(array, None, None)?;
    let py = array.py();
    let array = array.get();
    let params = resolve_array_params(
        py,
        params,
        &[
            "block_shape",
            "block_size",
            "codec",
            "compression_level",
            "filters",
            "split_byte_planes",
        ],
    )?
    .params;

    if let Ok(path) = path_or_writer.extract::<Cow<'_, Path>>() {
        py.detach(|| {
            let path = std::path::absolute(&path)?;
            let (file, original_file_size) = match std::fs::File::create_new(&path) {
                Ok(file) => (file, None),
                Err(err) if append && err.kind() == std::io::ErrorKind::AlreadyExists => {
                    // O_APPEND would force every write to EOF, breaking the
                    // seek-then-write used to patch the block TOC placeholder.
                    // Instead, open for writing and seek to the end manually.
                    let mut file = std::fs::OpenOptions::new()
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(&path)?;
                    let original_size = file.seek(std::io::SeekFrom::End(0))?;
                    (file, Some(original_size))
                }
                Err(err) => return Err(err.into()),
            };
            let result = write_array_impl(array, BufWriter::new(&file), params);
            if result.is_err() {
                // Don't leave a partial archive behind
                let revert_result = match original_file_size {
                    Some(original_size) => file.set_len(original_size),
                    None => {
                        drop(file);
                        std::fs::remove_file(&path)
                    }
                };
                if let Err(err) = revert_result {
                    eprintln!("Error cleaning up partial archive: {err}");
                }
            }
            result
        })
    } else if path_or_writer.hasattr("write")? {
        // cant detach the GIL here since the writer is a Python object
        let mut writer = BufWriter::new(PyWriter::new(path_or_writer.clone())?);
        let result = write_array_impl(array, &mut writer, params);
        // Drop the buffer of a failed write instead of writing it again on drop
        let _ = writer.into_parts();
        result
    } else {
        Err(PyTypeError::new_err(
            "Expected a file path or a file-like object with a 'write' method",
        ))
    }
}
fn write_array_impl(
    array: &PyArray,
    mut writer: impl Write + Seek,
    params: CompactParams,
) -> PyResult<()> {
    array.arr.write_to(&mut writer, params).into_py_result()?;
    Ok(writer.flush()?)
}

/// Wraps any Python file-like object that has `.read()`, `.seek()`, and `.tell()` methods.
struct PyReader<'py> {
    read_fn: Bound<'py, PyAny>,
    seek_fn: Bound<'py, PyAny>,
    tell_fn: Bound<'py, PyAny>,
}

impl<'py> PyReader<'py> {
    fn new(inner: Bound<'py, PyAny>) -> PyResult<Self> {
        let read_fn = inner
            .getattr("read")
            .map_err(|_| PyTypeError::new_err("Object must have a 'read' method"))?;
        let seek_fn = inner
            .getattr("seek")
            .map_err(|_| PyTypeError::new_err("Object must have a 'seek' method"))?;
        let tell_fn = inner
            .getattr("tell")
            .map_err(|_| PyTypeError::new_err("Object must have a 'tell' method"))?;
        Ok(Self {
            read_fn,
            seek_fn,
            tell_fn,
        })
    }
}

impl Read for PyReader<'_> {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let result = self.read_fn.call1((buf.len(),)).map_err(py_to_io_err)?;
        if result.is_none() {
            return Ok(0); // EOF signalled by None
        }

        let bytes_vec;
        let bytes = if let Ok(bytes) = result.cast::<PyBytes>() {
            bytes.as_bytes()
        } else {
            bytes_vec = result.extract::<Vec<u8>>().map_err(py_to_io_err)?;
            bytes_vec.as_slice()
        };

        let n = bytes.len();
        if n > buf.len() {
            return Err(io::Error::other(format!(
                "read() returned {n} bytes for a request of {}",
                buf.len()
            )));
        }
        buf[..n].copy_from_slice(bytes);
        Ok(n)
    }
}

impl Seek for PyReader<'_> {
    #[inline]
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let (offset, whence): (i128, i32) = match pos {
            SeekFrom::Start(n) => (n.into(), 0),
            SeekFrom::Current(n) => (n.into(), 1),
            SeekFrom::End(n) => (n.into(), 2),
        };
        let result = self.seek_fn.call1((offset, whence)).map_err(py_to_io_err)?;
        if !result.is_none() {
            result.extract::<u64>().map_err(py_to_io_err)
        } else {
            self.stream_position()
        }
    }

    #[inline]
    fn stream_position(&mut self) -> io::Result<u64> {
        self.tell_fn
            .call0()
            .map_err(py_to_io_err)?
            .extract::<u64>()
            .map_err(py_to_io_err)
    }
}

/// Wraps any Python file-like object that has `.write()`, `.seek()`, `.tell()` and optionally
/// `.flush()` methods.
struct PyWriter<'py> {
    write_fn: Bound<'py, PyAny>,
    seek_fn: Bound<'py, PyAny>,
    tell_fn: Bound<'py, PyAny>,
    flush_fn: Option<Bound<'py, PyAny>>,
}

impl<'py> PyWriter<'py> {
    fn new(inner: Bound<'py, PyAny>) -> PyResult<Self> {
        Ok(Self {
            write_fn: inner
                .getattr("write")
                .map_err(|_| PyTypeError::new_err("Object must have a 'write' method"))?,
            seek_fn: inner
                .getattr("seek")
                .map_err(|_| PyTypeError::new_err("Object must have a 'seek' method"))?,
            tell_fn: inner
                .getattr("tell")
                .map_err(|_| PyTypeError::new_err("Object must have a 'tell' method"))?,
            flush_fn: inner.getattr("flush").ok(),
        })
    }
}

impl Write for PyWriter<'_> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let py = self.write_fn.py();

        // SAFETY: A read-only memoryview pointing directly into `buf`. Python's write() must not
        // keep the memoryview or any view derived from it after returning, the same contract
        // CPython's BufferedWriter puts on raw.write() (documented in write_array). A view that
        // holds a buffer export makes release() fail, which is reported as an error below.
        let py_buf: Bound<'_, PyAny> = unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                pyo3::ffi::PyMemoryView_FromMemory(
                    buf.as_ptr().cast_mut().cast::<std::ffi::c_char>(), // cast away const - we mark readonly below
                    buf.len() as pyo3::ffi::Py_ssize_t,
                    pyo3::ffi::PyBUF_READ, // read-only access
                ),
            )
            .map_err(py_to_io_err)?
        };

        let result = self.write_fn.call1((&py_buf,));

        static MEMORY_VIEW_RELEASE_FN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        let memory_view_release_fn = MEMORY_VIEW_RELEASE_FN.get_or_init(py, || {
            py.get_type::<pyo3::types::PyMemoryView>()
                .getattr("release")
                .expect("Failed to get memoryview release function")
                .into()
        });
        memory_view_release_fn
            .bind(py)
            .call1((&py_buf,))
            .map_err(|_| {
                py_to_io_err(PyRuntimeError::new_err(
                    "write() kept a reference to its buffer after returning",
                ))
            })?;

        let result = result.map_err(py_to_io_err)?;
        if result.is_none() {
            return Ok(buf.len());
        }
        let n = result.extract::<usize>().map_err(py_to_io_err)?;
        if n > buf.len() {
            return Err(io::Error::other(format!(
                "write() reported {n} bytes written for a buffer of {}",
                buf.len()
            )));
        }
        Ok(n)
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        // flush() is optional on the Python side.
        if let Some(flush_fn) = &self.flush_fn {
            flush_fn.call0().map_err(py_to_io_err)?;
        }
        Ok(())
    }
}

impl Seek for PyWriter<'_> {
    #[inline]
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        // Python's seek(offset, whence) where whence:
        //   0 = SEEK_SET, 1 = SEEK_CUR, 2 = SEEK_END
        let (offset, whence): (i128, i32) = match pos {
            SeekFrom::Start(n) => (n.into(), 0),
            SeekFrom::Current(n) => (n.into(), 1),
            SeekFrom::End(n) => (n.into(), 2),
        };

        // seek() may return the new absolute position, or None.
        let result = self.seek_fn.call1((offset, whence)).map_err(py_to_io_err)?;

        if !result.is_none() {
            result.extract::<u64>().map_err(py_to_io_err)
        } else {
            // Fall back to tell() to get the position.
            self.stream_position()
        }
    }

    #[inline]
    fn stream_position(&mut self) -> io::Result<u64> {
        // Python's tell() returns the current position.
        self.tell_fn
            .call0()
            .map_err(py_to_io_err)?
            .extract::<u64>()
            .map_err(py_to_io_err)
    }
}

/// Convert a PyErr into std::io::Error.
fn py_to_io_err(e: PyErr) -> io::Error {
    io::Error::other(e)
}
