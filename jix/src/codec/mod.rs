//! Internal block codec implementation: filter pipeline plus the codec (Zstd) used to compress and
//! decompress each array block. The user-facing documentation lives on
//! [`Compact`](crate::storage::Compact); configuration is exposed through
//! [`CompactParams`](crate::storage::CompactParams).

mod filter;
pub use filter::*;
mod bit_shuffle;
mod byte_shuffle;

use crate::Context;
use crate::dtype::{Alignment, Dtype};
#[allow(unused_imports)]
use crate::error::{Result, ensure, error};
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

/// Compression configuration used when encoding array blocks: codec, compression level, and
/// filter pipeline.
///
/// Filters rearrange the raw element bytes or bits into a more compressible layout before
/// compression, and are reversed after decompression.
///
/// [`EncoderParams::default()`] is Zstd level 3 with [`Filter::ByteShuffle`], a fast and good
/// baseline for numeric data.
#[derive(Debug, Clone)]
pub(crate) struct EncoderParams {
    pub(crate) codec: Codec,
    pub(crate) level: i8,
    pub(crate) filters: ArrayVec<Filter, MAX_FILTERS>,
}
impl Default for EncoderParams {
    fn default() -> Self {
        Self {
            codec: Codec::Zstd,
            level: 3,
            filters: ArrayVec::from_slice([Filter::ByteShuffle].as_slice()).unwrap(),
        }
    }
}
impl EncoderParams {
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
}

pub(crate) struct Encoder<'a> {
    context: &'a Context,

    dtype: &'a Dtype,
    filters: &'a [Filter],
    level: i32,
}
impl<'a> Encoder<'a> {
    #[inline]
    pub(crate) fn new(context: &'a Context, params: &'a EncoderParams, dtype: &'a Dtype) -> Self {
        match params.codec {
            Codec::Zstd => {}
        }
        Self {
            context,
            dtype,
            filters: &params.filters,
            level: params.level as i32,
        }
    }

    pub(crate) fn encode(&self, data: &[u8], dst: &mut [u8]) -> Result<usize> {
        let itemsize = self.dtype.itemsize() as usize;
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
                self.filters[0].encode(data, tmp_buf1, self.dtype, buf_pool);
                tmp_buf1
            } else {
                let tmp_buf2 =
                    tmp_buf2.insert(buf_pool.allocate(data.len(), Alignment::cache_line()));
                let tmp_buf2 = &mut tmp_buf2.as_mut_slice()[..data.len()];
                let mut buffers = AlternatingBuffers::with_const_src(data, tmp_buf1, tmp_buf2);
                for filter in self.filters {
                    let (data, buf) = buffers.edit();
                    filter.encode(data, buf, self.dtype, buf_pool);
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
        compressor
            .compress_to_buffer(data, dst)
            .map_err(|e| error!(CodecError, "Failed to compress data with Zstd: {e}"))
    }

    pub(crate) fn encode_bound(&self, src_size: usize) -> usize {
        if !cfg!(miri) {
            zstd::zstd_safe::compress_bound(src_size)
        } else {
            src_size
        }
    }
}

pub(crate) const MAX_FILTERS: usize = 4;

/// The codec configuration stored alongside the array data and required to decode it.
///
/// Every field is fixed at write time and must match what the data was encoded with; none can be
/// chosen at read time. The writer builds it from its [`EncoderParams`], an archive reader from
/// the stored metadata, and [`Decoder`] uses it.
#[derive(Debug, Clone)]
pub(crate) struct DecoderCodecConfig {
    pub(crate) codec: Codec,
    pub(crate) filters: ArrayVec<Filter, MAX_FILTERS>,
    pub(crate) dtype: Dtype,
    pub(crate) level: i8,
}

pub(crate) struct Decoder<'a> {
    context: &'a Context,

    dtype: &'a Dtype,
    filters: &'a [Filter],
}
impl<'a> Decoder<'a> {
    #[inline]
    pub(crate) fn new(context: &'a Context, config: &'a DecoderCodecConfig) -> Self {
        Self {
            context,
            dtype: &config.dtype,
            filters: &config.filters,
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
        for filter in self.filters.iter().rev() {
            let (data, buf) = buffers.as_mut().unwrap().edit();
            filter.decode(data, buf, self.dtype, &self.context.buffer_pool);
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
    use crate::error::ErrorKind;

    #[test]
    fn level_out_of_i8_range_errors() {
        for level in [128, 1000, i32::MAX, -129, -1000, i32::MIN] {
            let err = EncoderParams::default().level(level).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidArgument);
            assert!(err.message().contains("compression level"), "{err}");
        }
    }

    #[test]
    fn level_in_i8_range_is_accepted() {
        for level in [i8::MIN, -5, 0, 3, 19, 22, i8::MAX] {
            let mut params = EncoderParams::default();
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
            let config = DecoderCodecConfig {
                codec: Codec::Zstd,
                filters: (0..nfilters).map(|_| Filter::ByteShuffle).collect(),
                dtype: Dtype::new_ref::<u8>().clone(),
                level: 3,
            };
            let mut dst = [0xEEu8; 64];
            let err = ctx.decoder(&config).decode(&src, &mut dst).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidArchive);
            assert!(dst[8..].iter().all(|&b| b == 0xEE));
        }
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
    #[cfg_attr(miri, ignore)] // zstd
    fn one_context_encodes_at_each_level_as_a_new_one() {
        use crate::dtype::Dtyped;

        let data = (0..4096u32)
            .flat_map(|i| (i * i % 251).to_le_bytes())
            .collect::<Vec<_>>();
        let dtype = u32::DTYPE;
        let encode = |context: &Context, level: i32, nfilters: usize| {
            let mut params = EncoderParams::default();
            params.level(level).unwrap();
            params
                .filters(&vec![Filter::ByteShuffle; nfilters])
                .unwrap();
            let encoder = context.encoder(&params, &dtype);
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
