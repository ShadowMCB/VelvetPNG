use crate::config::{OptimizeConfig, PixelLayout};
use crate::error::Error;
use crate::metadata::{
    DEFAULT_MAX_METADATA_BYTES, MAX_PNG_CHUNK_LEN, PNG_SIGNATURE, PreservedChunks, RawChunk,
    parse_and_validate_chunks_with_limit,
};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use png::{ColorType, Decoder, Limits, Transformations};
use std::borrow::Cow;
use std::io::{Cursor, Write};

/// Decoded 8-bit continuous PNG image paired with its validated ancillary chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub layout: PixelLayout,
    pub pixels: Vec<u8>,
    pub chunks: PreservedChunks,
}

fn color_type_to_layout(color_type: ColorType) -> Result<PixelLayout, Error> {
    match color_type {
        ColorType::Grayscale => Ok(PixelLayout::Gray8),
        ColorType::GrayscaleAlpha => Ok(PixelLayout::GrayAlpha8),
        ColorType::Rgb => Ok(PixelLayout::Rgb8),
        ColorType::Rgba => Ok(PixelLayout::Rgba8),
        ColorType::Indexed => Err(Error::InvalidPng(
            "indexed color was not expanded to RGB/RGBA".into(),
        )),
    }
}

/// Decodes a PNG byte slice with strict CRC verification, dimension limits,
/// bit-depth validation, metadata byte cap, and decoded byte limits.
pub fn decode_png(input: &[u8], config: &OptimizeConfig) -> Result<DecodedImage, Error> {
    config.validate()?;
    let chunks = parse_and_validate_chunks_with_limit(input, DEFAULT_MAX_METADATA_BYTES)?;

    // Inspect IHDR directly before handing the stream to the decoder so bombs
    // and unsupported bit depths are rejected before any large allocation.
    let ihdr = &input[16..29];
    let width = u32::from_be_bytes([ihdr[0], ihdr[1], ihdr[2], ihdr[3]]);
    let height = u32::from_be_bytes([ihdr[4], ihdr[5], ihdr[6], ihdr[7]]);
    let bit_depth = ihdr[8];
    let color_type_byte = ihdr[9];

    if width == 0 || height == 0 {
        return Err(Error::InvalidPng(format!(
            "invalid dimensions: {width}x{height}"
        )));
    }
    if width > config.max_dimensions.0 || height > config.max_dimensions.1 {
        return Err(Error::DimensionsExceeded {
            width,
            height,
            max_width: config.max_dimensions.0,
            max_height: config.max_dimensions.1,
        });
    }
    if bit_depth == 16 {
        return Err(Error::UnsupportedBitDepth(16));
    }
    if !matches!(bit_depth, 1 | 2 | 4 | 8) {
        return Err(Error::UnsupportedBitDepth(bit_depth));
    }

    // Pre-allocation check using the input color type's exact worst-case expanded
    // bytes per pixel (accounting for presence or absence of `tRNS`).
    let max_expanded_bpp: usize = match color_type_byte {
        0 => {
            if chunks.has_trns {
                2
            } else {
                1
            }
        }
        2 => {
            if chunks.has_trns {
                4
            } else {
                3
            }
        }
        3 => 4, // Indexed + optional tRNS -> Rgba8
        4 => 2, // GrayAlpha8
        6 => 4, // Rgba8
        other => {
            return Err(Error::InvalidPng(format!(
                "unsupported PNG color type: {other}"
            )));
        }
    };
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(Error::MemoryLimitExceeded {
            required: usize::MAX,
            limit: config.max_decoded_bytes,
        })?;
    let required_upper_bound =
        pixel_count
            .checked_mul(max_expanded_bpp)
            .ok_or(Error::MemoryLimitExceeded {
                required: usize::MAX,
                limit: config.max_decoded_bytes,
            })?;
    if required_upper_bound > config.max_decoded_bytes {
        return Err(Error::MemoryLimitExceeded {
            required: required_upper_bound,
            limit: config.max_decoded_bytes,
        });
    }

    let limits = Limits {
        bytes: config.max_decoded_bytes,
    };
    let mut decoder = Decoder::new_with_limits(Cursor::new(input), limits);
    decoder.set_transformations(Transformations::EXPAND);

    let mut reader = decoder
        .read_info()
        .map_err(|e| Error::InvalidPng(e.to_string()))?;

    let out_info = reader.info();
    let out_width = out_info.width;
    let out_height = out_info.height;
    let out_bit_depth = out_info.bit_depth as u8;
    if out_bit_depth != 8 {
        return Err(Error::UnsupportedBitDepth(out_bit_depth));
    }

    let buf_size = reader
        .output_buffer_size()
        .ok_or(Error::MemoryLimitExceeded {
            required: usize::MAX,
            limit: config.max_decoded_bytes,
        })?;
    if buf_size > config.max_decoded_bytes {
        return Err(Error::MemoryLimitExceeded {
            required: buf_size,
            limit: config.max_decoded_bytes,
        });
    }

    let mut pixels = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut pixels)
        .map_err(|e| Error::InvalidPng(e.to_string()))?;
    pixels.truncate(info.buffer_size());

    let layout = color_type_to_layout(info.color_type)?;

    Ok(DecodedImage {
        width: out_width,
        height: out_height,
        layout,
        pixels,
        chunks,
    })
}

/// Losslessly compacts a pixel buffer into the smallest equivalent 8-bit [`PixelLayout`],
/// borrowing the input buffer without cloning when no compaction occurs.
pub fn compact_layout_cow(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
) -> Result<(Cow<'_, [u8]>, PixelLayout), Error> {
    compact_layout_cow_opts(pixels, width, height, layout, true)
}

/// Same as [`compact_layout_cow`], optionally keeping RGB/RGBA layouts (never compacting
/// to grayscale) so explicit RGB ICC/cICP color-space profiles stay intact.
pub fn compact_layout_cow_opts(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    allow_grayscale: bool,
) -> Result<(Cow<'_, [u8]>, PixelLayout), Error> {
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| Error::InvalidPng("image dimensions overflow usize".into()))?;
    let expected = pixel_count
        .checked_mul(layout.channels())
        .ok_or_else(|| Error::InvalidPng("image dimensions overflow usize".into()))?;
    if pixels.len() != expected {
        return Err(Error::InvalidInputBuffer {
            expected,
            actual: pixels.len(),
        });
    }

    Ok(match layout {
        PixelLayout::Gray8 => (Cow::Borrowed(pixels), PixelLayout::Gray8),
        PixelLayout::GrayAlpha8 => {
            let all_opaque = pixels.chunks_exact(2).all(|p| p[1] == 255);
            if all_opaque {
                let out = pixels.chunks_exact(2).map(|p| p[0]).collect();
                (Cow::Owned(out), PixelLayout::Gray8)
            } else {
                (Cow::Borrowed(pixels), PixelLayout::GrayAlpha8)
            }
        }
        PixelLayout::Rgb8 => {
            if !allow_grayscale {
                return Ok((Cow::Borrowed(pixels), PixelLayout::Rgb8));
            }
            let all_gray = pixels
                .chunks_exact(3)
                .all(|p| p[0] == p[1] && p[1] == p[2]);
            if all_gray {
                let out = pixels.chunks_exact(3).map(|p| p[0]).collect();
                (Cow::Owned(out), PixelLayout::Gray8)
            } else {
                (Cow::Borrowed(pixels), PixelLayout::Rgb8)
            }
        }
        PixelLayout::Rgba8 => {
            let mut all_opaque = true;
            let mut all_gray = allow_grayscale;
            for p in pixels.chunks_exact(4) {
                if p[3] != 255 {
                    all_opaque = false;
                }
                if all_gray && (p[0] != p[1] || p[1] != p[2]) {
                    all_gray = false;
                }
                if !all_opaque && !all_gray {
                    break;
                }
            }
            match (all_gray, all_opaque) {
                (true, true) => {
                    let out = pixels.chunks_exact(4).map(|p| p[0]).collect();
                    (Cow::Owned(out), PixelLayout::Gray8)
                }
                (true, false) => {
                    let mut out = Vec::with_capacity(pixel_count * 2);
                    for p in pixels.chunks_exact(4) {
                        out.push(p[0]);
                        out.push(p[3]);
                    }
                    (Cow::Owned(out), PixelLayout::GrayAlpha8)
                }
                (false, true) => {
                    let mut out = Vec::with_capacity(pixel_count * 3);
                    for p in pixels.chunks_exact(4) {
                        out.push(p[0]);
                        out.push(p[1]);
                        out.push(p[2]);
                    }
                    (Cow::Owned(out), PixelLayout::Rgb8)
                }
                (false, false) => (Cow::Borrowed(pixels), PixelLayout::Rgba8),
            }
        }
    })
}

/// Losslessly compacts a pixel buffer into the smallest equivalent 8-bit [`PixelLayout`].
pub fn compact_layout(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
) -> (Vec<u8>, PixelLayout) {
    match compact_layout_cow(pixels, width, height, layout) {
        Ok((data, out_layout)) => (data.into_owned(), out_layout),
        Err(_) => (pixels.to_vec(), layout),
    }
}

/// Zeroes color/luminance values on pixels whose alpha channel is strictly `0`.
pub fn clear_hidden_alpha_pixels(pixels: &mut [u8], layout: PixelLayout) {
    debug_assert_eq!(pixels.len() % layout.channels(), 0);
    match layout {
        PixelLayout::Rgba8 => {
            for p in pixels.chunks_exact_mut(4) {
                if p[3] == 0 {
                    p[0] = 0;
                    p[1] = 0;
                    p[2] = 0;
                }
            }
        }
        PixelLayout::GrayAlpha8 => {
            for p in pixels.chunks_exact_mut(2) {
                if p[1] == 0 {
                    p[0] = 0;
                }
            }
        }
        PixelLayout::Gray8 | PixelLayout::Rgb8 => {}
    }
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) -> Result<(), Error> {
    let len = u32::try_from(data.len())
        .map_err(|_| Error::EncodeError(format!("chunk {chunk_type:?} exceeds u32 length")))?;
    if len > MAX_PNG_CHUNK_LEN {
        return Err(Error::EncodeError(format!(
            "chunk {chunk_type:?} exceeds RFC 2083 maximum length 2^31 - 1"
        )));
    }
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);

    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&chunk_type);
    hasher.update(data);
    out.extend_from_slice(&hasher.finalize().to_be_bytes());
    Ok(())
}

/// Compresses an already-filtered PNG scanline stream with zlib and writes a
/// complete PNG byte vector with valid CRCs and preserved chunk placement.
pub fn encode_png_from_filtered(
    width: u32,
    height: u32,
    layout: PixelLayout,
    filtered_stream: &[u8],
    before_idat: &[RawChunk],
    after_idat: &[RawChunk],
    compression_level: u8,
) -> Result<Vec<u8>, Error> {
    if width == 0 || height == 0 {
        return Err(Error::EncodeError("dimensions must be > 0".into()));
    }
    if !(1..=9).contains(&compression_level) {
        return Err(Error::InvalidConfig(format!(
            "compression_level must be in 1..=9, got {compression_level}"
        )));
    }
    let expected_row = (width as usize)
        .checked_mul(layout.channels())
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| Error::EncodeError("filtered scanline size overflow".into()))?;
    let expected_stream = expected_row
        .checked_mul(height as usize)
        .ok_or_else(|| Error::EncodeError("filtered stream size overflow".into()))?;
    if filtered_stream.len() != expected_stream {
        return Err(Error::InvalidInputBuffer {
            expected: expected_stream,
            actual: filtered_stream.len(),
        });
    }

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(u32::from(compression_level)));
    encoder
        .write_all(filtered_stream)
        .map_err(|e| Error::EncodeError(e.to_string()))?;
    let idat = encoder
        .finish()
        .map_err(|e| Error::EncodeError(e.to_string()))?;

    let meta_bytes: usize = before_idat
        .iter()
        .chain(after_idat.iter())
        .map(|c| c.data.len().saturating_add(12))
        .sum();
    let mut out = Vec::with_capacity(64usize.saturating_add(idat.len()).saturating_add(meta_bytes));
    out.extend_from_slice(&PNG_SIGNATURE);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = layout.png_color_type();
    ihdr[10] = 0; // compression method: deflate
    ihdr[11] = 0; // filter method: adaptive 0..4
    ihdr[12] = 0; // interlace: none
    write_chunk(&mut out, *b"IHDR", &ihdr)?;

    for chunk in before_idat {
        write_chunk(&mut out, chunk.chunk_type, &chunk.data)?;
    }

    write_chunk(&mut out, *b"IDAT", &idat)?;

    for chunk in after_idat {
        write_chunk(&mut out, chunk.chunk_type, &chunk.data)?;
    }

    write_chunk(&mut out, *b"IEND", &[])?;
    Ok(out)
}
