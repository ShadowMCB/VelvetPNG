#![forbid(unsafe_code)]
//! VelvetPNG: perceptual near-lossless truecolor PNG optimizer.

pub mod codec;
pub mod color;
pub mod config;
pub mod engine;
pub mod error;
pub mod filter;
pub mod mask;
pub mod metadata;
pub mod metrics;
pub mod report;

pub use config::{OptimizeConfig, PixelLayout, Preset};
pub use error::Error;
pub use report::OptimizationReport;

use std::borrow::Cow;
use std::time::Instant;

pub(crate) fn analyze_filtered_stream(filtered: &[u8], row_bytes: usize, height: usize) -> (usize, f64) {
    let total_payload = row_bytes * height;
    if total_payload == 0 {
        return (0, 100.0);
    }
    let mut seen = [false; 256];
    let mut zeros = 0usize;
    let stride = row_bytes + 1;
    for y in 0..height {
        let start = y * stride + 1;
        let row = &filtered[start..start + row_bytes];
        for &b in row {
            seen[b as usize] = true;
            if b == 0 {
                zeros += 1;
            }
        }
    }
    let unique = seen.iter().filter(|&&v| v).count();
    let zero_pct = (zeros as f64 * 100.0) / total_payload as f64;
    (unique, zero_pct)
}

/// Optimize an encoded PNG byte slice using the provided [`OptimizeConfig`].
pub fn optimize_png_bytes(
    input: &[u8],
    config: &OptimizeConfig,
) -> Result<(Vec<u8>, OptimizationReport), Error> {
    optimize_png_bytes_with_progress(input, config, |_, _| {})
}

/// Optimize an encoded PNG byte slice while reporting scanline progress `(done, total)`.
pub fn optimize_png_bytes_with_progress<F: FnMut(u32, u32)>(
    input: &[u8],
    config: &OptimizeConfig,
    progress: F,
) -> Result<(Vec<u8>, OptimizationReport), Error> {
    optimize_png_bytes_internal(input, config, true, progress)
}

/// Optimize an encoded PNG byte slice strictly single-threaded within this image
/// (ideal for outer batch parallelism over many files to avoid nested Rayon fan-out).
pub fn optimize_png_bytes_sequential(
    input: &[u8],
    config: &OptimizeConfig,
) -> Result<(Vec<u8>, OptimizationReport), Error> {
    optimize_png_bytes_internal(input, config, false, |_, _| {})
}

fn optimize_png_bytes_internal<F: FnMut(u32, u32)>(
    input: &[u8],
    config: &OptimizeConfig,
    allow_parallel: bool,
    mut progress: F,
) -> Result<(Vec<u8>, OptimizationReport), Error> {
    let started = Instant::now();
    let mut decoded = codec::decode_png(input, config)?;

    if config.clear_hidden_alpha {
        codec::clear_hidden_alpha_pixels(&mut decoded.pixels, decoded.layout);
    }

    // Preserve explicit RGB color-space/HDR profiles (`iCCP`/`cICP`/`mDCv`) by disabling ->Gray
    // compaction while still allowing lossless `Rgba8 -> Rgb8` compaction when all pixels are opaque.
    let allow_grayscale = decoded.layout.is_grayscale()
        || (!decoded.chunks.contains(b"iCCP")
            && !decoded.chunks.contains(b"cICP")
            && !decoded.chunks.contains(b"mDCv"));
    let (compact_cow, output_layout) = codec::compact_layout_cow_opts(
        &decoded.pixels,
        decoded.width,
        decoded.height,
        decoded.layout,
        allow_grayscale,
    )?;
    // If compaction allocated an owned buffer, release `decoded.pixels` immediately before
    // running the mask and optimizer passes.
    let owned_compact: Option<Vec<u8>> = match compact_cow {
        Cow::Owned(v) => {
            decoded.pixels = Vec::new();
            Some(v)
        }
        Cow::Borrowed(_) => None,
    };
    let compact_pixels: &[u8] = owned_compact.as_deref().unwrap_or(&decoded.pixels);
    let (before_idat, after_idat) = metadata::filter_chunks_for_output(
        &decoded.chunks,
        decoded.layout,
        output_layout,
        config.keep_metadata,
    );
    drop(decoded.chunks);

    let (filtered, filter_counts) = if config.quality == 0 {
        let res = filter::encode_lossless_filtered(
            compact_pixels,
            decoded.width,
            decoded.height,
            output_layout,
        );
        progress(decoded.height, decoded.height);
        res
    } else {
        let visual_mask = mask::compute_visual_mask_internal(
            compact_pixels,
            decoded.width,
            decoded.height,
            output_layout,
            allow_parallel,
        );
        engine::optimize_pixels_lossy_filtered_only(
            compact_pixels,
            decoded.width,
            decoded.height,
            output_layout,
            config.quality,
            &visual_mask,
            &mut progress,
        )
    };
    drop(owned_compact);
    drop(decoded.pixels);

    let row_bytes = decoded.width as usize * output_layout.channels();
    let (unique_filtered_symbols, zero_residual_pct) =
        analyze_filtered_stream(&filtered, row_bytes, decoded.height as usize);

    let encoded = codec::encode_png_from_filtered(
        decoded.width,
        decoded.height,
        output_layout,
        &filtered,
        &before_idat,
        &after_idat,
        config.compression_level,
    )?;

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let skipped_larger = config.skip_if_larger && encoded.len() >= input.len();
    let (output, output_bytes) = if skipped_larger {
        (input.to_vec(), input.len())
    } else {
        let len = encoded.len();
        (encoded, len)
    };

    let report = OptimizationReport {
        original_bytes: input.len(),
        output_bytes,
        skipped_larger,
        width: decoded.width,
        height: decoded.height,
        input_layout: decoded.layout,
        output_layout,
        filter_counts,
        unique_filtered_symbols,
        zero_residual_pct,
        elapsed_ms,
    };

    Ok((output, report))
}

/// Optimize a raw 8-bit pixel buffer and encode it as a PNG using the provided [`OptimizeConfig`].
pub fn optimize_raw_pixels(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    config: &OptimizeConfig,
) -> Result<(Vec<u8>, OptimizationReport), Error> {
    optimize_raw_pixels_with_progress(pixels, width, height, layout, config, |_, _| {})
}

/// Optimize a raw 8-bit pixel buffer while reporting scanline progress `(done, total)`.
pub fn optimize_raw_pixels_with_progress<F: FnMut(u32, u32)>(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    config: &OptimizeConfig,
    mut progress: F,
) -> Result<(Vec<u8>, OptimizationReport), Error> {
    let started = Instant::now();
    config.validate()?;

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

    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(layout.channels()))
        .ok_or(Error::MemoryLimitExceeded {
            required: usize::MAX,
            limit: config.max_decoded_bytes,
        })?;

    if pixels.len() != expected_len {
        return Err(Error::InvalidInputBuffer {
            expected: expected_len,
            actual: pixels.len(),
        });
    }
    if expected_len > config.max_decoded_bytes {
        return Err(Error::MemoryLimitExceeded {
            required: expected_len,
            limit: config.max_decoded_bytes,
        });
    }

    let mut working: Cow<'_, [u8]> = if config.clear_hidden_alpha && layout.has_alpha() {
        let mut owned = pixels.to_vec();
        codec::clear_hidden_alpha_pixels(&mut owned, layout);
        Cow::Owned(owned)
    } else {
        Cow::Borrowed(pixels)
    };

    let (compact_cow, output_layout) =
        codec::compact_layout_cow(&working, width, height, layout)?;
    let owned_compact: Option<Vec<u8>> = match compact_cow {
        Cow::Owned(v) => {
            working = Cow::Borrowed(&[]);
            Some(v)
        }
        Cow::Borrowed(_) => None,
    };
    let compact_pixels: &[u8] = owned_compact.as_deref().unwrap_or(&working);

    let (filtered, filter_counts) = if config.quality == 0 {
        let res = filter::encode_lossless_filtered(compact_pixels, width, height, output_layout);
        progress(height, height);
        res
    } else {
        let visual_mask = mask::compute_visual_mask_internal(
            compact_pixels,
            width,
            height,
            output_layout,
            true,
        );
        engine::optimize_pixels_lossy_filtered_only(
            compact_pixels,
            width,
            height,
            output_layout,
            config.quality,
            &visual_mask,
            &mut progress,
        )
    };
    drop(owned_compact);
    drop(working);

    let row_bytes = width as usize * output_layout.channels();
    let (unique_filtered_symbols, zero_residual_pct) =
        analyze_filtered_stream(&filtered, row_bytes, height as usize);

    let encoded = codec::encode_png_from_filtered(
        width,
        height,
        output_layout,
        &filtered,
        &[],
        &[],
        config.compression_level,
    )?;

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let output_bytes = encoded.len();

    let report = OptimizationReport {
        original_bytes: pixels.len(),
        output_bytes,
        skipped_larger: false,
        width,
        height,
        input_layout: layout,
        output_layout,
        filter_counts,
        unique_filtered_symbols,
        zero_residual_pct,
        elapsed_ms,
    };

    Ok((encoded, report))
}
