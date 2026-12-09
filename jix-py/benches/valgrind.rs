//! Instruction-count benchmarks of the Python bindings, run under Valgrind by Gungraun, for the
//! regression CI job. The Python counterpart of `jix/benches/valgrind.rs`.
//!
//! Each bench calls a binding through PyO3 as Python would, but without running any bytecode, so
//! the counts cover argument parsing, dtype dispatch and wrapping the result, on top of the core
//! work. The `jix` module is the one built into this binary, not the one installed in the venv;
//! numpy is imported from the venv at `VIRTUAL_ENV`. Needs Linux, valgrind and `gungraun-runner`
//! matching the `gungraun` version in Cargo.toml.

use std::ffi::CStr;
use std::hint::black_box;

use gungraun::{LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// Puts the venv's site-packages first on the path (an embedded interpreter does not detect the
/// venv), and imports numpy from it.
const IMPORT_NUMPY: &CStr = cr#"
import os, sys, sysconfig
venv = os.environ.get("VIRTUAL_ENV")
if venv:
    sys.path.insert(0, sysconfig.get_path("purelib", "venv", vars={"base": venv, "platbase": venv}))
import numpy as np
"#;

/// The arrays the benches share.
const ARRAYS: &CStr = cr#"
import functools, io, operator
import jix

def data(shape, seed, dtype=np.int32):
    return np.random.default_rng(seed).integers(0, 100, shape).astype(dtype)

def new_file(name):
    path = os.path.join(tmp_dir, name)
    if os.path.exists(path):
        os.remove(path)
    return path

a = jix.asarray(data((256, 256), 0x4a6f45fc439de6e7))
b = jix.asarray(data((256, 256), 0x62e3c8ad0497e036))
b_f32 = jix.asarray(data((256, 256), 0x62e3c8ad0497e036, np.float32))
c = jix.compact(a, params={"block_shape": (30, 30)})
t = jix.asarray(data((4, 4), 0x70e9a3c42837df23))
"#;

/// The calls made in the setup before the measured one, as in the core bench.
const WARMUP_CALLS: usize = 9;

/// A Python callable and the arguments to call it with.
struct Call {
    f: Py<PyAny>,
    args: Py<PyTuple>,
}

impl Call {
    fn call(&self) -> Py<PyAny> {
        Python::attach(|py| self.f.bind(py).call1(self.args.bind(py)).unwrap().unbind())
    }
}

/// Starts Python with the `jix` module of this binary, and runs `code` in a new namespace.
fn start_python(code: &[&CStr]) -> Py<PyDict> {
    pyo3::append_to_inittab!(jix);
    Python::initialize();
    Python::attach(|py| {
        let globals = PyDict::new(py);
        globals
            .set_item("tmp_dir", env!("CARGO_TARGET_TMPDIR"))
            .unwrap();
        for code in code {
            py.run(code, Some(&globals), None).unwrap();
        }
        globals.unbind()
    })
}

/// Runs `code` after the shared setup, and returns the call it sets in `f` and `args`, warmed up
/// and leaked, so the measured function only borrows it and its drop is not counted.
fn warm_up(code: &CStr) -> &'static Call {
    let globals = start_python(&[IMPORT_NUMPY, ARRAYS, code]);
    let call = Python::attach(|py| {
        let globals = globals.bind(py).as_any();
        Call {
            f: globals.get_item("f").unwrap().unbind(),
            args: globals
                .get_item("args")
                .unwrap()
                .cast_into()
                .unwrap()
                .unbind(),
        }
    });
    let call = Box::leak(Box::new(call));
    for _ in 0..WARMUP_CALLS {
        black_box(call.call());
    }
    call
}

#[library_benchmark]
#[bench::asarray(setup = warm_up, args = (c"f, args = jix.asarray, (data((256, 256), 1),)"))]
#[bench::asarray_tiny(setup = warm_up, args = (c"f, args = jix.asarray, (data((4, 4), 1),)"))]
#[bench::plain_to_numpy(setup = warm_up, args = (c"f, args = a.numpy, ()"))]
#[bench::compact_to_numpy(setup = warm_up, args = (c"f, args = c.numpy, ()"))]
#[bench::compact(setup = warm_up, args = (c"f, args = jix.compact, (a,)"))]
fn numpy_io(call: &'static Call) -> Py<PyAny> {
    black_box(call.call())
}

#[library_benchmark]
#[bench::add_tiny(setup = warm_up, args = (c"f, args = operator.add, (t, t)"))]
#[bench::add_scalar_tiny(setup = warm_up, args = (c"f, args = operator.add, (t, 1)"))]
#[bench::add_full(setup = warm_up, args = (c"f, args = (a + b).numpy, ()"))]
#[bench::add_promote_full(setup = warm_up, args = (c"f, args = (a + b_f32).numpy, ()"))]
#[bench::neg_compact_full(setup = warm_up, args = (c"f, args = (-c).numpy, ()"))]
fn elementwise(call: &'static Call) -> Py<PyAny> {
    black_box(call.call())
}

#[library_benchmark]
#[bench::sum_tiny(setup = warm_up, args = (c"f, args = t.sum, ()"))]
#[bench::sum_dim_full(setup = warm_up, args = (c"f, args = a.sum(dim=1).numpy, ()"))]
fn reduction(call: &'static Call) -> Py<PyAny> {
    black_box(call.call())
}

#[library_benchmark]
#[bench::reshape_tiny(setup = warm_up, args = (c"f, args = t.reshape, ((16,),)"))]
#[bench::transpose_full(setup = warm_up, args = (c"f, args = a.T.numpy, ()"))]
fn shape(call: &'static Call) -> Py<PyAny> {
    black_box(call.call())
}

#[library_benchmark]
#[bench::get_compact_item(setup = warm_up, args = (c"f, args = operator.getitem, (c, (100, 100))"))]
#[bench::get_compact_slice(
    setup = warm_up,
    args = (c"f, args = operator.getitem, (c, (slice(90, 130), slice(90, 130)))")
)]
#[bench::set_plain_item(
    setup = warm_up,
    args = (c"f, args = operator.setitem, (a.plain(mutable=True), (100, 100), 7)")
)]
fn index(call: &'static Call) -> Py<PyAny> {
    black_box(call.call())
}

#[library_benchmark]
// A path is never overwritten, so each call appends one more array to the file.
#[bench::write_compact_file(
    setup = warm_up,
    args = (c"f, args = functools.partial(jix.write_array, append=True), (c, new_file('write.jix'))")
)]
#[bench::write_compact_buffer(
    setup = warm_up,
    args = (c"f, args = jix.write_array, (c, io.BytesIO())")
)]
#[bench::read_compact_file(
    setup = warm_up,
    args = (c"
path = new_file('read.jix')
jix.write_array(c, path)
f, args = jix.read_array, (path,)
")
)]
fn archive(call: &'static Call) -> Py<PyAny> {
    black_box(call.call())
}

// The first `import jix` of the process, which runs the module's init. numpy is imported in the
// setup, so its import is left out.
#[library_benchmark]
#[bench::default(setup = start_python, args = (&[IMPORT_NUMPY]))]
fn import(_globals: Py<PyDict>) -> Py<PyModule> {
    Python::attach(|py| black_box(py.import("jix").unwrap().unbind()))
}

library_benchmark_group!(
    name = bindings,
    benchmarks = [
        numpy_io,
        elementwise,
        reduction,
        shape,
        index,
        archive,
        import
    ]
);

main!(
    // The embedded interpreter reads `VIRTUAL_ENV` to find numpy and may need `LD_LIBRARY_PATH` to
    // find libpython, and a fixed hash seed keeps the counts of dict and set operations the same
    // between runs.
    config = LibraryBenchmarkConfig::default()
        .pass_through_env("VIRTUAL_ENV")
        .pass_through_env("LD_LIBRARY_PATH")
        .env("PYTHONHASHSEED", "0"),
    library_benchmark_groups = bindings
);
