use crate::dtype::Dtype;
use crate::storage::BlockSize;
use crate::util::{NdCopier, PtrMutNoalias, PtrNoalias};

/// Copy `shape` elements from `src` to `dst`, using the given strides and data type.
///
/// # Safety
///
/// The caller must ensure that `src`/`dst` are byte slices covering every byte the copy touches for
/// the given shape and strides (the region spans `strided_span_bytes` bytes forward from each slice
/// start), and that the source and destination regions do not overlap.
#[doc(hidden)]
pub unsafe fn nd_copy(
    src: &[u8],
    dst: &mut [u8],
    shape: &[usize],
    src_strides: &[usize],
    dst_strides: &[usize],
    dtype: &Dtype,
) {
    unsafe {
        NdCopier::new(dtype).copy(
            PtrNoalias::from_slice(src),
            PtrMutNoalias::from_slice(dst),
            shape,
            src_strides,
            dst_strides,
            dtype,
        )
    }
}

/// The [`Delta`](crate::codec::Filter::Delta) filter's encode of a C-order block of `shape`, of
/// elements of `itemsize` bytes, along `dim`.
#[doc(hidden)]
pub fn delta_encode(src: &[u8], dst: &mut [u8], itemsize: usize, shape: &[BlockSize], dim: usize) {
    crate::codec::delta::encode(src, dst, itemsize, shape, dim);
}

/// Reverses [`delta_encode`].
#[doc(hidden)]
pub fn delta_decode(src: &[u8], dst: &mut [u8], itemsize: usize, shape: &[BlockSize], dim: usize) {
    crate::codec::delta::decode(src, dst, itemsize, shape, dim);
}
