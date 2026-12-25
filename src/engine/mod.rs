//! Lossy near-lossless perceptual optimization engine (`VelvetAvg`).

pub mod velvet_avg;

use crate::config::PixelLayout;
use crate::mask::VisualMask;

/// Output of a lossy scanline optimization pass.
#[derive(Debug, Clone)]
pub struct EngineOutput {
    /// Reconstructed 8-bit pixel buffer (exact result of unfiltering `filtered`).
    pub reconstructed: Vec<u8>,
    /// PNG scanline-filtered byte stream (`height * (1 + width * channels)` bytes).
    pub filtered: Vec<u8>,
    /// Number of scanlines using each filter `[None, Sub, Up, Average, Paeth]`.
    pub filter_counts: [u32; 5],
    /// Percentage of filtered payload bytes equal to `0x00`.
    pub zero_residual_pct: f64,
}

/// Compute percentage of zero payload bytes in a filtered PNG scanline stream.
pub(crate) fn compute_zero_residual_pct(filtered: &[u8], row_bytes: usize, height: usize) -> f64 {
    crate::analyze_filtered_stream(filtered, row_bytes, height).1
}

/// Run the production optimization engine (`VelvetAvg`) on an 8-bit pixel buffer.
pub fn optimize_pixels_lossy(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    quality: u8,
    mask: &VisualMask,
    progress: &mut dyn FnMut(u32, u32),
) -> EngineOutput {
    velvet_avg::optimize(pixels, width, height, layout, quality, mask, progress)
}

/// Run `VelvetAvg` without retaining the full `reconstructed` image buffer in memory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_pixels_lossy_filtered_only(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    quality: u8,
    mask: &VisualMask,
    progress: &mut dyn FnMut(u32, u32),
) -> (Vec<u8>, [u32; 5]) {
    let out = velvet_avg::optimize_internal(
        pixels, width, height, layout, quality, mask, false, progress,
    );
    (out.filtered, out.filter_counts)
}
