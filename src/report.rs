use crate::config::PixelLayout;

/// Diagnostic report produced by an optimization pass.
///
/// Note: When [`OptimizationReport::skipped_larger`] is `true`, `output_bytes`
/// equals `original_bytes` (the original PNG bytes were returned unchanged),
/// while `output_layout`, `filter_counts`, `unique_filtered_symbols`, and
/// `zero_residual_pct` reflect the attempted optimization pass for diagnostics.
#[derive(Debug, Clone)]
pub struct OptimizationReport {
    /// Input size in bytes (PNG file size for PNG input, raw buffer size for raw pixel input).
    pub original_bytes: usize,
    /// Output PNG size in bytes.
    pub output_bytes: usize,
    /// True when `skip_if_larger` kept the original PNG bytes unchanged.
    pub skipped_larger: bool,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Input pixel layout prior to compaction.
    pub input_layout: PixelLayout,
    /// Output pixel layout of the attempted optimization pass after optional lossless compaction.
    pub output_layout: PixelLayout,
    /// Scanline counts for each PNG filter `[None, Sub, Up, Average, Paeth]` in the attempted pass.
    pub filter_counts: [u32; 5],
    /// Count of distinct byte values (`0..=255`) occurring in the attempted filtered payload.
    pub unique_filtered_symbols: usize,
    /// Percentage of attempted filtered payload bytes equal to `0x00`.
    pub zero_residual_pct: f64,
    /// Wall-clock optimization duration in milliseconds.
    pub elapsed_ms: f64,
}

impl OptimizationReport {
    /// Returns the percentage of bytes saved relative to `original_bytes`.
    ///
    /// Returns `0.0` when `original_bytes == 0`, and a negative value if
    /// `output_bytes > original_bytes`.
    pub fn savings_percent(&self) -> f64 {
        if self.original_bytes == 0 {
            return 0.0;
        }
        let saved = self.original_bytes as f64 - self.output_bytes as f64;
        (saved * 100.0) / self.original_bytes as f64
    }
}
