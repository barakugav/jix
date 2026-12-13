use crate::dimension::{DimArray, dim_arr};
use crate::dtype::Dtype;
use crate::storage::BlockSize;
use crate::util::{DimPermutation, NdCopier, PtrMutNoalias, PtrNoalias, default_strides_slice};

/// Writes the C-order block of `shape` to `dst` with its dims reordered: dim `i` of `dst` is dim
/// `dims[i]` of `src`.
pub(super) fn encode(
    src: &[u8],
    dst: &mut [u8],
    dtype: &Dtype,
    shape: &[BlockSize],
    dims: DimPermutation,
) {
    assert_eq!(src.len(), dst.len());
    let (encoded_shape, src_strides, encoded_strides) = layout(dtype, shape, dims, src.len());
    // SAFETY: both strides cover exactly the block, and the slices hold it
    unsafe {
        NdCopier::new(dtype).copy(
            PtrNoalias::from_slice(src),
            PtrMutNoalias::from_slice(dst),
            &encoded_shape,
            &src_strides,
            &encoded_strides,
            dtype,
        );
    }
}

/// Reverses [`encode`]. `shape` is the block shape before the permutation.
pub(super) fn decode(
    src: &[u8],
    dst: &mut [u8],
    dtype: &Dtype,
    shape: &[BlockSize],
    dims: DimPermutation,
) {
    assert_eq!(src.len(), dst.len());
    let (encoded_shape, dst_strides, encoded_strides) = layout(dtype, shape, dims, src.len());
    // SAFETY: both strides cover exactly the block, and the slices hold it
    unsafe {
        NdCopier::new(dtype).copy(
            PtrNoalias::from_slice(src),
            PtrMutNoalias::from_slice(dst),
            &encoded_shape,
            &encoded_strides,
            &dst_strides,
            dtype,
        );
    }
}

/// The permuted shape, the byte strides of the unpermuted block in the permuted dims order, and
/// the C-order byte strides of the permuted block. Panics if the block is not `nbytes` long.
fn layout(
    dtype: &Dtype,
    shape: &[BlockSize],
    dims: DimPermutation,
    nbytes: usize,
) -> (DimArray<usize>, DimArray<usize>, DimArray<usize>) {
    let itemsize = dtype.itemsize() as usize;
    let shape = dim_arr(shape.len(), |d| shape[d] as usize);
    assert_eq!(nbytes, shape.iter().product::<usize>() * itemsize);
    let strides = default_strides_slice(&shape, itemsize);
    let out_shape = dims.iter().map(|d| shape[d]).collect::<DimArray<_>>();
    let src_strides = dims.iter().map(|d| strides[d]).collect();
    let out_strides = default_strides_slice(&out_shape, itemsize);
    (out_shape, src_strides, out_strides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Dtyped;

    #[test]
    fn transposes_a_matrix() {
        // A (2, 3) block of u16
        let src = [1u16, 2, 3, 4, 5, 6]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        let mut encoded = vec![0u8; src.len()];
        encode(
            &src,
            &mut encoded,
            &u16::DTYPE,
            &[2, 3],
            DimPermutation::from_slice(&[1, 0]).unwrap(),
        );
        let got = encoded
            .chunks(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect::<Vec<_>>();
        assert_eq!(got, [1, 4, 2, 5, 3, 6]);
        let mut decoded = vec![0u8; src.len()];
        decode(
            &encoded,
            &mut decoded,
            &u16::DTYPE,
            &[2, 3],
            DimPermutation::from_slice(&[1, 0]).unwrap(),
        );
        assert_eq!(decoded, src);
    }

    #[test]
    fn round_trips_3d() {
        let src = (0..60u32).flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        for dims in [[0, 1, 2], [2, 1, 0], [1, 2, 0], [2, 0, 1]] {
            let mut encoded = vec![0u8; src.len()];
            encode(
                &src,
                &mut encoded,
                &u32::DTYPE,
                &[3, 4, 5],
                DimPermutation::from_slice(&dims).unwrap(),
            );
            let mut decoded = vec![0u8; src.len()];
            decode(
                &encoded,
                &mut decoded,
                &u32::DTYPE,
                &[3, 4, 5],
                DimPermutation::from_slice(&dims).unwrap(),
            );
            assert_eq!(decoded, src, "dims {dims:?}");
        }
    }

    #[test]
    fn matches_array_permute_dims() {
        // [1, 2, 0] is not its own inverse, so this tells it apart from its inverse
        let nd = ndarray::Array::from_iter(0..60u32)
            .into_shape_with_order((3, 4, 5))
            .unwrap();
        let src = nd.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let mut encoded = vec![0u8; src.len()];
        encode(
            &src,
            &mut encoded,
            &u32::DTYPE,
            &[3, 4, 5],
            DimPermutation::from_slice(&[1, 2, 0]).unwrap(),
        );
        let permuted = crate::Array::compact_ndarray(&nd)
            .unwrap()
            .permute_dims(&[1, 2, 0]);
        let permuted = permuted.to_ndarray::<ndarray::Ix3>().unwrap();
        let expected = permuted
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(encoded, expected);
    }
}
