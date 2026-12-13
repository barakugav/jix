//! Internal block codec implementation: filter pipeline plus the codec (Zstd) used to compress and
//! decompress each array block. The user-facing documentation lives on
//! [`Compact`](crate::storage::Compact); configuration is exposed through
//! [`CompactParams`](crate::storage::CompactParams).

mod filter;

pub use filter::*;
mod bit_shuffle;
mod byte_shuffle;
mod delta;
mod dim_permute;

use std::num::NonZero;

use crate::Context;
use crate::dtype::Alignment;
use crate::error::{Result, ensure, error};
use crate::storage::BlockSize;
use crate::util::AlternatingBuffers;
use crate::util::arrayvec::ArrayVec;

/// The compression algorithm applied to each block.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Codec {
    /// [Zstandard](https://facebook.github.io/zstd/) - a fast general-purpose compressor.
    /// Compression level is controlled by
    /// [`CompactParams::level`](crate::storage::CompactParams::level).
    Zstd,
}

/// How array blocks are encoded: codec, compression level, and filter pipeline.
///
/// A block table stores the params its blocks were encoded with, next to their dtype. They are
/// written to the archive, decode the blocks (which ignores the level), and encode them again when
/// the blocks are mutated.
///
/// Filters rearrange the raw element bytes or bits into a more compressible layout before
/// compression, and are reversed after decompression.
///
/// [`CodecParams::default()`] is Zstd level 3 with [`Filter::ByteShuffle`], a fast and good
/// baseline for numeric data.
#[derive(Debug, Clone)]
pub(crate) struct CodecParams {
    pub(crate) codec: Codec,
    pub(crate) level: i8,
    pub(crate) filters: ArrayVec<Filter, MAX_FILTERS>,
    pub(crate) split_byte_planes: bool,
}
impl Default for CodecParams {
    fn default() -> Self {
        let codec = Codec::Zstd;
        let level = Self::default_level(&codec);
        Self {
            codec,
            level,
            filters: ArrayVec::from_slice([Filter::ByteShuffle].as_slice()).unwrap(),
            split_byte_planes: false,
        }
    }
}
impl CodecParams {
    /// Set the compression codec.
    pub fn codec(&mut self, codec: Codec) -> &mut Self {
        self.codec = codec;
        self
    }

    /// Set the compression level.
    ///
    /// Higher levels trade CPU time for better compression ratios. For zstd, level 3 is the
    /// default.
    ///
    /// Fails with `InvalidArgument` if `level` does not fit in an `i8`.
    pub fn level(&mut self, level: i32) -> Result<&mut Self> {
        self.level = level.try_into().map_err(|_| {
            error!(
                InvalidArgument,
                "compression level {level} is out of the supported range"
            )
        })?;
        Ok(self)
    }

    pub(crate) fn default_level(codec: &Codec) -> i8 {
        match codec {
            Codec::Zstd => 3,
        }
    }

    /// Set the pre-compression filter pipeline (up to 4 filters).
    ///
    /// Filters are applied in order before compression and reversed after decompression.
    /// For most numeric dtypes [`Filter::ByteShuffle`] (the default) gives a good ratio
    /// improvement at low cost; [`Filter::BitShuffle`] can do better on low-entropy data at
    /// higher CPU cost. Pass an empty slice to disable filtering.
    ///
    /// Not every combination helps: a bit shuffle after a byte shuffle still round-trips, but it
    /// works on the already shuffled bytes and is unlikely to improve the ratio.
    ///
    /// # Errors
    ///
    /// Returns `InvalidArgument` if `filters` contains more than 4 elements.
    pub fn filters(&mut self, filters: &[Filter]) -> Result<&mut Self> {
        ensure!(
            filters.len() <= MAX_FILTERS,
            InvalidArgument,
            "At most {MAX_FILTERS} filters are supported"
        );
        self.filters = ArrayVec::from_slice(filters).unwrap();
        Ok(self)
    }

    /// Set whether to compress each plane, a slice along dim 0 of the data Zstd gets, on its own,
    /// see [`CompactParams::split_byte_planes`](crate::storage::CompactParams::split_byte_planes).
    pub fn split_byte_planes(&mut self, split: bool) -> &mut Self {
        self.split_byte_planes = split;
        self
    }

    /// Updates the params a view inherits from an op that changes the dims (a reduction or a shape
    /// op such as a reshape): the filters that name dims of the block, which would not fit the
    /// view, are reset to the default filters.
    pub(crate) fn update_filters_on_shape_op(&mut self) {
        let names_dims = |f: &Filter| matches!(f, Filter::Delta { .. } | Filter::DimPermute { .. });
        if self.filters.iter().any(names_dims) {
            self.filters = Self::default().filters;
        }
    }
}

pub(crate) struct Encoder<'a> {
    context: &'a Context,

    filters: &'a [Filter],
    filters_input_layout: &'a [FilterLayout<'a>],
    level: i32,
    /// The number of planes, the slices along dim 0 of the data Zstd gets, compressed each on its
    /// own, see [`Self::compress`]; 1 to compress the data as a whole
    n_planes: NonZero<u16>,
}
impl<'a> Encoder<'a> {
    #[inline]
    pub(crate) fn new(
        context: &'a Context,
        params: &'a CodecParams,
        filters_input_layout: &'a [FilterLayout<'a>],
    ) -> Self {
        match params.codec {
            Codec::Zstd => {}
        }

        let filters = params.filters.as_slice();
        debug_assert_eq!(filters_input_layout.len(), filters.len().max(1));

        let mut n_planes = const { NonZero::new(1).unwrap() };
        if params.split_byte_planes {
            // The shape of the data Zstd gets, the output of the last filter
            let last_layout = filters_input_layout.last().unwrap();
            let (itemsize, shape) = (last_layout.dtype.itemsize(), last_layout.shape);
            let (ndim, dim0) = match filters.last() {
                Some(Filter::ByteShuffle) => (shape.len() + 1, itemsize as BlockSize),
                Some(Filter::BitShuffle) => (1, 0),
                Some(Filter::DimPermute { dims }) => {
                    (shape.len(), dims.first().map_or(0, |&d| shape[d]))
                }
                _ => (shape.len(), shape.first().copied().unwrap_or(0)),
            };
            // A 1-d block would split into single items, and too many planes are not split at all
            if ndim >= 2
                && let Some(new_n_planes) = u16::try_from(dim0).ok().and_then(NonZero::new)
            {
                n_planes = new_n_planes;
            }
        }

        Self {
            context,
            filters,
            filters_input_layout,
            level: params.level as i32,
            n_planes,
        }
    }

    pub(crate) fn encode(&self, data: &[u8], dst: &mut [u8]) -> Result<usize> {
        let itemsize = self.filters_input_layout[0].dtype.itemsize() as usize;
        ensure!(
            data.len().is_multiple_of(itemsize),
            InvalidArgument,
            "Data length is not a multiple of item size"
        );

        let (mut tmp_buf1, mut tmp_buf2) = (None, None);
        let data = if self.filters.is_empty() {
            data
        } else {
            let buf_pool = &self.context.buffer_pool;
            let tmp_buf1 = tmp_buf1.insert(buf_pool.allocate(data.len(), Alignment::cache_line()));
            let tmp_buf1 = &mut tmp_buf1.as_mut_slice()[..data.len()];
            if self.filters.len() == 1 {
                self.filters[0].encode(data, tmp_buf1, &self.filters_input_layout[0], buf_pool);
                tmp_buf1
            } else {
                let tmp_buf2 =
                    tmp_buf2.insert(buf_pool.allocate(data.len(), Alignment::cache_line()));
                let tmp_buf2 = &mut tmp_buf2.as_mut_slice()[..data.len()];
                let mut buffers = AlternatingBuffers::with_const_src(data, tmp_buf1, tmp_buf2);
                for (filter, layout) in self.filters.iter().zip(self.filters_input_layout) {
                    let (data, buf) = buffers.edit();
                    filter.encode(data, buf, layout, buf_pool);
                }
                buffers.into_data()
            }
        };

        let result = if !cfg!(miri) {
            self.compress(data, dst)
        } else {
            dst[..data.len()].copy_from_slice(data);
            Ok(data.len())
        };
        #[allow(clippy::manual_flatten)]
        for tmp_buf in [tmp_buf1, tmp_buf2] {
            if let Some(tmp_buf) = tmp_buf {
                self.context.return_buf(tmp_buf);
            }
        }
        result
    }

    fn compress(&self, data: &[u8], dst: &mut [u8]) -> Result<usize> {
        // SAFETY: `Context` is `!Sync`, and the reference does not outlive this function
        let compressor = unsafe { &mut *self.context.compressor.get() };
        if compressor.is_none() {
            let inner = zstd::bulk::Compressor::new(self.level)
                .map_err(|e| error!(CodecError, "Failed to create Zstd compressor: {e}"))?;
            *compressor = Some(Box::new((inner, self.level)));
        }
        let (compressor, level) = &mut **compressor.as_mut().unwrap();
        if *level != self.level {
            compressor
                .set_compression_level(self.level)
                .map_err(|e| error!(CodecError, "Failed to set the Zstd level: {e}"))?;
            *level = self.level;
        }
        if self.n_planes.get() == 1 {
            compressor
                .compress_to_buffer(data, dst)
                .map_err(|e| error!(CodecError, "Failed to compress data with Zstd: {e}"))
        } else {
            let cctx = compressor.context_mut();
            Self::compress_planes(cctx, data, dst, self.n_planes.get() as usize).inspect_err(|_| {
                // A failed stream leaves its frame open, so abandon it for the next block
                let _ = cctx.reset(zstd::zstd_safe::ResetDirective::SessionOnly);
            })
        }
    }

    /// Compresses `data` into one Zstd frame, flushed at the end of each of its `nplanes` equal parts.
    fn compress_planes(
        cctx: &mut zstd::zstd_safe::CCtx<'_>,
        data: &[u8],
        dst: &mut [u8],
        nplanes: usize,
    ) -> Result<usize> {
        use zstd::zstd_safe::zstd_sys::ZSTD_EndDirective::{ZSTD_e_end, ZSTD_e_flush};
        use zstd::zstd_safe::{InBuffer, OutBuffer, get_error_name};

        let zstd_err = |code| {
            let name = get_error_name(code);
            error!(CodecError, "Failed to compress data with Zstd: {name}")
        };

        cctx.set_pledged_src_size(Some(data.len() as u64))
            .map_err(zstd_err)?;
        let dst_len = dst.len();
        let mut out = OutBuffer::around(dst);
        let plane_len = data.len() / nplanes;
        for i in 0..nplanes {
            let mut input = InBuffer::around(&data[i * plane_len..(i + 1) * plane_len]);
            let end = if i + 1 == nplanes {
                ZSTD_e_end
            } else {
                ZSTD_e_flush
            };
            loop {
                let left = cctx.compress_stream2(&mut out, &mut input, end);
                if left.map_err(zstd_err)? == 0 {
                    break;
                }
                ensure!(
                    out.pos() < dst_len,
                    CodecError,
                    "Failed to compress data with Zstd: the destination is too small"
                );
            }
        }
        Ok(out.pos())
    }

    pub(crate) fn encode_bound(&self, src_size: usize) -> usize {
        if !cfg!(miri) {
            let n_planes = self.n_planes.get() as usize;
            n_planes * zstd::zstd_safe::compress_bound(src_size.div_ceil(n_planes))
        } else {
            src_size
        }
    }
}

pub(crate) const MAX_FILTERS: usize = 4;

pub(crate) struct Decoder<'a> {
    context: &'a Context,

    filters: &'a [Filter],
    filters_input_layout: &'a [FilterLayout<'a>],
}
impl<'a> Decoder<'a> {
    #[inline]
    pub(crate) fn new(
        context: &'a Context,
        params: &'a CodecParams,
        filters_input_layout: &'a [FilterLayout<'a>],
    ) -> Self {
        match params.codec {
            Codec::Zstd => {}
        }
        let filters = params.filters.as_slice();
        debug_assert_eq!(filters_input_layout.len(), filters.len().max(1));
        Self {
            context,
            filters,
            filters_input_layout,
        }
    }

    pub(crate) fn decode(&self, src: &[u8], dst: &mut [u8]) -> Result<()> {
        let dst_len = dst.len();
        let mut buffers = None;
        let mut tmp_buf = None;
        let decompress_out = if self.filters.is_empty() {
            dst
        } else {
            let tmp_buf = tmp_buf.insert(
                self.context
                    .allocate_buf(dst.len(), Alignment::cache_line()),
            );
            let tmp_buf = &mut tmp_buf.as_mut_slice()[..dst.len()];

            let dst_ptr = dst.as_mut_ptr();
            let dst_buf_odd = self.filters.len().is_multiple_of(2);
            let (buf1, buf2) = if dst_buf_odd {
                // we have 1 decompression + even number of filter, so we are going to write to a
                // total of odd number of buffers. For the last buffer to be dst, he also need to
                // be the first.
                // the 'secondary_buf' of AlternatingBuffers is the one returned as mut on the
                // first edit.
                (tmp_buf, dst)
            } else {
                (dst, tmp_buf)
            };

            buffers = Some(AlternatingBuffers::new(buf1, buf2));

            let (_, tmp_buf) = buffers.as_mut().unwrap().edit();
            debug_assert_eq!(dst_buf_odd, tmp_buf.as_mut_ptr() == dst_ptr);
            tmp_buf
        };

        let nbytes = if !cfg!(miri) {
            // SAFETY: `Context` is `!Sync`, and the reference does not outlive this block
            let inner = unsafe { &mut *self.context.decompressor.get() };
            let inner = inner.get_or_insert_with(|| zstd::bulk::Decompressor::new().unwrap());
            inner
                .decompress_to_buffer(src, decompress_out)
                .map_err(|e| error!(InvalidArchive, "Failed to decompress data with Zstd: {e}"))?
        } else {
            decompress_out.copy_from_slice(src);
            src.len()
        };
        ensure!(
            nbytes == dst_len,
            InvalidArchive,
            "Unexpected decoded block size: got {nbytes}, expected {dst_len}"
        );

        // Apply filters in reverse order
        for (filter, layout) in self.filters.iter().zip(self.filters_input_layout).rev() {
            let (data, buf) = buffers.as_mut().unwrap().edit();
            filter.decode(data, buf, layout, &self.context.buffer_pool);
        }
        if let Some(tmp_buf) = tmp_buf {
            self.context.return_buf(tmp_buf);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dtype::Dtype, error::ErrorKind};

    #[test]
    fn level_out_of_i8_range_errors() {
        for level in [128, 1000, i32::MAX, -129, -1000, i32::MIN] {
            let err = CodecParams::default().level(level).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidArgument);
            assert!(err.message().contains("compression level"), "{err}");
        }
    }

    #[test]
    fn level_in_i8_range_is_accepted() {
        for level in [i8::MIN, -5, 0, 3, 19, 22, i8::MAX] {
            let mut params = CodecParams::default();
            params.level(level as i32).unwrap();
            assert_eq!(params.level, level);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // the miri stand-in for zstd needs equal lengths
    fn a_short_decode_errors_before_the_filters_touch_dst() {
        let src = zstd::bulk::compress(&[1u8; 8], 3).unwrap();
        let ctx = Context::default();
        for nfilters in [0, 1, 3] {
            let mut params = CodecParams::default();
            params
                .filters(&vec![Filter::ByteShuffle; nfilters])
                .unwrap();
            let mut dst = [0xEEu8; 64];
            let layout =
                compute_filters_input_layout(&params.filters, Dtype::new_ref::<u8>(), &[64]);
            let layout = layout.unwrap();
            let layout = layout.layouts();
            let decoder = ctx.decoder(&params, &layout);
            let err = decoder.decode(&src, &mut dst).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidArchive);
            assert!(dst[8..].iter().all(|&b| b == 0xEE));
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // zstd
    fn split_byte_planes_splits_along_dim_0() {
        use crate::dtype::Dtyped;
        use Filter::{BitShuffle, ByteShuffle, Delta, DimPermute};

        // Noisy low bytes and skewed high bytes, which code best with a table per plane
        let mut x = 0xe05431c3107381a9u64;
        let data = (0..4096)
            .flat_map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x as u32 & 0xffff) | ((x >> 32) as u32 % 4) << 16).to_le_bytes()
            })
            .collect::<Vec<_>>();
        let dtype = u32::DTYPE;
        let ctx = Context::default();
        // Whether the data Zstd gets has 2+ dims to split along dim 0
        for (block_shape, filters, splits) in [
            (&[4096][..], vec![ByteShuffle], true),
            (&[4096], vec![BitShuffle], false),
            (&[4096], vec![ByteShuffle, BitShuffle], false),
            (&[4096], vec![ByteShuffle, Delta { dim: 1 }], true),
            (&[4096], vec![Delta { dim: 0 }, ByteShuffle], true),
            (&[4096], vec![], false),
            (&[64, 64], vec![], true),
            (&[64, 64], vec![Delta { dim: 1 }], true),
            (&[64, 64], vec![DimPermute { dims: vec![1, 0] }], true),
            (&[64, 64], vec![BitShuffle], false),
        ] {
            let encoded = [false, true].map(|split| {
                let mut params = CodecParams::default();
                params.filters(&filters).unwrap().split_byte_planes(split);
                let layout = compute_filters_input_layout(&params.filters, &dtype, block_shape);
                let layout = layout.unwrap();
                let layout = layout.layouts();
                let encoder = ctx.encoder(&params, &layout);
                let mut encoded = vec![0u8; encoder.encode_bound(data.len())];
                let len = encoder.encode(&data, &mut encoded).unwrap();
                encoded.truncate(len);

                // Always one frame
                let frame_len = zstd::zstd_safe::find_frame_compressed_size(&encoded);
                assert_eq!(frame_len, Ok(len), "{filters:?}");

                let mut decoded = vec![0u8; data.len()];
                let decoder = ctx.decoder(&params, &layout);
                decoder.decode(&encoded, &mut decoded).unwrap();
                assert_eq!(decoded, data, "{filters:?}");
                encoded
            });
            assert_eq!(encoded[0] != encoded[1], splits, "{filters:?}");
        }

        // A table per plane codes the skewed plane in fewer bits
        let size = |split| {
            let mut params = CodecParams::default();
            params.split_byte_planes(split);
            let layout = compute_filters_input_layout(&params.filters, &dtype, &[4096]).unwrap();
            let layout = layout.layouts();
            let encoder = ctx.encoder(&params, &layout);
            let mut encoded = vec![0u8; encoder.encode_bound(data.len())];
            encoder.encode(&data, &mut encoded).unwrap()
        };
        assert!(size(true) < size(false), "{} {}", size(true), size(false));
    }

    #[test]
    fn a_two_filter_pipeline_round_trips() {
        use crate::Array;
        use crate::codec::filter::Filter;
        use crate::storage::CompactParams;

        let nd = ndarray::Array2::from_shape_fn((16, 16), |(i, j)| (i * 16 + j) as i32);
        let params = CompactParams::new()
            .block_shape(&[4, 4])
            .unwrap()
            .filters(&[Filter::ByteShuffle, Filter::BitShuffle])
            .unwrap();

        let array = Array::compact_ndarray_with(&nd, params).unwrap();
        assert_eq!(array.to_ndarray().unwrap(), nd);
    }

    #[test]
    fn dim_filters_round_trip_through_an_archive() {
        use std::io::Cursor;

        use crate::Array;
        use crate::storage::{ArchiveValidation, CompactParams};

        // (time, channels), with edge blocks along both dims
        let nd = ndarray::Array2::from_shape_fn((50, 7), |(t, c)| (t * t) as f32 - c as f32);
        let filters = [
            Filter::Delta { dim: 0 },
            Filter::DimPermute { dims: vec![1, 0] },
            Filter::Delta { dim: 0 },
            Filter::ByteShuffle,
        ];
        let params = CompactParams::new()
            .block_shape(&[16, 4])
            .unwrap()
            .filters(&filters)
            .unwrap();
        let array = Array::compact_ndarray_with(&nd, params).unwrap();
        assert_eq!(array.to_ndarray().unwrap(), nd);

        let mut buf = Cursor::new(Vec::new());
        array.write_to(&mut buf, CompactParams::default()).unwrap();
        buf.set_position(0);
        let loaded = Array::read_from(buf, None, ArchiveValidation::Strict).unwrap();
        assert!(matches!(
            loaded.compression_filters(),
            [Filter::Delta { dim: 0 }, Filter::DimPermute { dims }, ..] if dims == &[1, 0]
        ));
        assert_eq!(
            loaded.into_typed::<f32>().unwrap().to_ndarray().unwrap(),
            nd
        );
    }

    #[test]
    fn dim_filters_after_a_byte_shuffle_round_trip() {
        use crate::Array;
        use crate::storage::CompactParams;

        // (time, channels): the byte shuffle gives (bytes, time, channels)
        let nd = ndarray::Array2::from_shape_fn((50, 7), |(t, c)| (t * t) as f32 - c as f32);
        let filters = [
            Filter::ByteShuffle,
            Filter::Delta { dim: 1 },
            Filter::DimPermute {
                dims: vec![0, 2, 1],
            },
        ];
        let params = CompactParams::new()
            .block_shape(&[16, 4])
            .unwrap()
            .filters(&filters)
            .unwrap();
        let array = Array::compact_ndarray_with(&nd, params).unwrap();
        assert_eq!(array.to_ndarray().unwrap(), nd);

        // The block has 2 dims, but the filters after the byte shuffle get 3
        let params = CompactParams::new()
            .filters(&[Filter::DimPermute { dims: vec![1, 0] }, Filter::ByteShuffle])
            .unwrap();
        assert!(Array::compact_ndarray_with(&nd, params).is_ok());
        let params = CompactParams::new()
            .filters(&[Filter::ByteShuffle, Filter::DimPermute { dims: vec![1, 0] }])
            .unwrap();
        assert!(Array::compact_ndarray_with(&nd, params).is_err());
    }

    #[test]
    fn dim_filters_that_do_not_fit_the_block_error() {
        use crate::Array;
        use crate::storage::CompactParams;

        let nd = ndarray::Array2::<u16>::zeros((8, 8));
        for filters in [
            vec![Filter::DimPermute { dims: vec![0] }],
            vec![Filter::DimPermute { dims: vec![0, 0] }],
            vec![Filter::Delta { dim: 2 }],
        ] {
            let params = CompactParams::new().filters(&filters).unwrap();
            let err = Array::compact_ndarray_with(&nd, params).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidArgument, "{filters:?}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // zstd
    fn one_context_encodes_at_each_level_as_a_new_one() {
        use crate::dtype::Dtyped;

        let data = (0..4096u32)
            .flat_map(|i| (i * i % 251).to_le_bytes())
            .collect::<Vec<_>>();
        let dtype = u32::DTYPE;
        let encode = |context: &Context, level: i32, nfilters: usize| {
            let mut params = CodecParams::default();
            params.level(level).unwrap();
            params
                .filters(&vec![Filter::ByteShuffle; nfilters])
                .unwrap();
            let layout = compute_filters_input_layout(&params.filters, &dtype, &[4096]).unwrap();
            let layout = layout.layouts();
            let encoder = context.encoder(&params, &layout);
            let mut dst = vec![0u8; encoder.encode_bound(data.len())];
            let len = encoder.encode(&data, &mut dst).unwrap();
            dst.truncate(len);
            dst
        };

        let context = Context::default();
        assert!(unsafe { &*context.compressor.get() }.is_none());
        for (level, nfilters) in [(1, 0), (19, 1), (1, 2), (3, 1), (3, 0)] {
            let got = encode(&context, level, nfilters);
            assert_eq!(got, encode(&Context::default(), level, nfilters));
            assert_eq!(
                unsafe { &*context.compressor.get() }.as_ref().unwrap().1,
                level
            );
        }
        // The levels compress differently, so a level change took effect.
        assert_ne!(encode(&context, 1, 0), encode(&context, 19, 0));
    }
}
