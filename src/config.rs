use crate::error::Error;

/// Optimization quality presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Preset {
    /// Bit-exact lossless optimization (quality 0).
    Lossless,
    /// Near-lossless archival quality (quality 25).
    Archival,
    /// Balanced perceptual quality and size (quality 50).
    Balanced,
    /// Smaller output with gentle softness (quality 80).
    Compact,
}

impl Preset {
    /// Returns the numeric quality parameter associated with this preset.
    pub fn quality(&self) -> u8 {
        match self {
            Preset::Lossless => 0,
            Preset::Archival => 25,
            Preset::Balanced => 50,
            Preset::Compact => 80,
        }
    }
}

/// Supported 8-bit continuous pixel layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelLayout {
    /// 8-bit grayscale (1 byte per pixel).
    Gray8,
    /// 8-bit grayscale with alpha (2 bytes per pixel).
    GrayAlpha8,
    /// 8-bit RGB truecolor (3 bytes per pixel).
    Rgb8,
    /// 8-bit RGBA truecolor with alpha (4 bytes per pixel).
    Rgba8,
}

impl PixelLayout {
    /// Number of channels (bytes per pixel at 8-bit depth).
    pub fn channels(&self) -> usize {
        match self {
            PixelLayout::Gray8 => 1,
            PixelLayout::GrayAlpha8 => 2,
            PixelLayout::Rgb8 => 3,
            PixelLayout::Rgba8 => 4,
        }
    }

    /// Whether this layout includes an alpha channel.
    pub fn has_alpha(&self) -> bool {
        matches!(self, PixelLayout::GrayAlpha8 | PixelLayout::Rgba8)
    }

    /// Whether this layout is grayscale.
    pub fn is_grayscale(&self) -> bool {
        matches!(self, PixelLayout::Gray8 | PixelLayout::GrayAlpha8)
    }

    /// Corresponding PNG color type byte (RFC 2083 / ISO 15948).
    pub fn png_color_type(&self) -> u8 {
        match self {
            PixelLayout::Gray8 => 0,
            PixelLayout::Rgb8 => 2,
            PixelLayout::GrayAlpha8 => 4,
            PixelLayout::Rgba8 => 6,
        }
    }
}

/// Configuration for PNG decoding, optimization, metadata handling, and encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptimizeConfig {
    /// Quality level in `0..=100` (`0` = lossless).
    pub quality: u8,
    /// Whether to preserve non-color ancillary metadata chunks.
    pub keep_metadata: bool,
    /// Zlib compression level in `1..=9`.
    pub compression_level: u8,
    /// Return the original PNG bytes unchanged if optimization does not shrink them
    /// (applies only to encoded PNG inputs; ignored for raw pixel buffers).
    pub skip_if_larger: bool,
    /// Clear RGB / grayscale values where alpha is strictly `0`.
    pub clear_hidden_alpha: bool,
    /// Maximum allowed image `(width, height)` before aborting decode.
    pub max_dimensions: (u32, u32),
    /// Maximum allowed decoded pixel buffer size in bytes.
    pub max_decoded_bytes: usize,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            quality: 50,
            keep_metadata: true,
            compression_level: 6,
            skip_if_larger: true,
            clear_hidden_alpha: true,
            max_dimensions: (16384, 16384),
            max_decoded_bytes: 256 * 1024 * 1024,
        }
    }
}

impl OptimizeConfig {
    /// Creates a configuration using defaults tuned to the given [`Preset`].
    ///
    /// Note: [`Preset::Lossless`] sets `clear_hidden_alpha = false` so even hidden RGB values
    /// under `alpha == 0` remain bit-exact.
    pub fn from_preset(preset: Preset) -> Self {
        Self {
            quality: preset.quality(),
            clear_hidden_alpha: preset != Preset::Lossless,
            ..Self::default()
        }
    }

    /// Creates a configuration with the specified quality level and default options.
    ///
    /// Note: `quality == 0` sets `clear_hidden_alpha = false` so even hidden RGB values
    /// under `alpha == 0` remain bit-exact, matching [`Self::from_preset`] (`Preset::Lossless`).
    pub fn with_quality(quality: u8) -> Self {
        Self {
            quality,
            clear_hidden_alpha: quality != 0,
            ..Self::default()
        }
    }

    /// Validates all configuration bounds.
    pub fn validate(&self) -> Result<(), Error> {
        if self.quality > 100 {
            return Err(Error::InvalidConfig(format!(
                "quality must be in 0..=100, got {}",
                self.quality
            )));
        }
        if !(1..=9).contains(&self.compression_level) {
            return Err(Error::InvalidConfig(format!(
                "compression_level must be in 1..=9, got {}",
                self.compression_level
            )));
        }
        if self.max_dimensions.0 == 0 || self.max_dimensions.1 == 0 {
            return Err(Error::InvalidConfig(
                "max_dimensions width and height must be > 0".to_string(),
            ));
        }
        if self.max_decoded_bytes == 0 {
            return Err(Error::InvalidConfig(
                "max_decoded_bytes must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}
