use thiserror::Error;

/// Structured error type for VelvetPNG operations.
#[derive(Debug, Error)]
pub enum Error {
    /// The input bytes are not a valid PNG stream.
    #[error("invalid PNG: {0}")]
    InvalidPng(String),

    /// A chunk failed CRC-32 validation.
    #[error("invalid CRC in chunk {chunk_type:?}: expected {expected:#010x}, got {actual:#010x}")]
    InvalidCrc {
        chunk_type: [u8; 4],
        expected: u32,
        actual: u32,
    },

    /// The PNG bit depth is not supported by this optimizer.
    #[error("unsupported bit depth: {0}")]
    UnsupportedBitDepth(u8),

    /// The image dimensions exceed configured safety limits.
    #[error("dimensions {width}x{height} exceed limit {max_width}x{max_height}")]
    DimensionsExceeded {
        width: u32,
        height: u32,
        max_width: u32,
        max_height: u32,
    },

    /// The decoded pixel buffer would exceed the configured byte limit.
    #[error("decoded size {required} bytes exceeds limit {limit} bytes")]
    MemoryLimitExceeded { required: usize, limit: usize },

    /// The provided raw pixel buffer length does not match dimensions and layout.
    #[error("invalid input buffer size: expected {expected} bytes, got {actual} bytes")]
    InvalidInputBuffer { expected: usize, actual: usize },

    /// The optimization configuration is invalid.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Encoding the output PNG failed.
    #[error("encode error: {0}")]
    EncodeError(String),

    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
