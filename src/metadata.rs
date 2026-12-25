use crate::config::PixelLayout;
use crate::error::Error;

/// PNG 8-byte file signature.
pub const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Maximum legal PNG chunk length per RFC 2083 (`2^31 - 1`).
pub const MAX_PNG_CHUNK_LEN: u32 = i32::MAX as u32;

/// Default cap on cumulative retained ancillary metadata (including per-chunk struct overhead): 32 MiB.
pub const DEFAULT_MAX_METADATA_BYTES: usize = 32 * 1024 * 1024;

/// Maximum number of retained ancillary chunks (guards against zero-length chunk floods).
pub const MAX_METADATA_CHUNKS: usize = 16_384;

/// Whether a preserved chunk appeared before or after the `IDAT` sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkPlacement {
    /// Placed between `IHDR` and the first `IDAT`.
    BeforeIdat,
    /// Placed between the last `IDAT` and `IEND`.
    AfterIdat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdatPhase {
    Before,
    In,
    After,
}

/// A raw PNG chunk retained for round-trip encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawChunk {
    /// 4-byte ASCII chunk type code.
    pub chunk_type: [u8; 4],
    /// Raw chunk payload bytes (excluding length, type, and CRC).
    pub data: Vec<u8>,
    /// Original or normalized placement relative to `IDAT`.
    pub placement: ChunkPlacement,
}

/// Collection of validated ancillary chunks extracted from a PNG stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PreservedChunks {
    /// Preserved chunks in original stream order.
    pub chunks: Vec<RawChunk>,
    /// Whether the input stream carried a `tRNS` transparency chunk.
    pub has_trns: bool,
}

impl PreservedChunks {
    /// Returns `true` if any preserved chunk matches `chunk_type`.
    pub fn contains(&self, chunk_type: &[u8; 4]) -> bool {
        self.chunks.iter().any(|c| &c.chunk_type == chunk_type)
    }
}

fn is_color_chunk(chunk_type: &[u8; 4]) -> bool {
    matches!(
        chunk_type,
        b"sRGB" | b"gAMA" | b"cHRM" | b"iCCP" | b"cICP" | b"mDCv" | b"cLLi"
    )
}

fn is_metadata_chunk(chunk_type: &[u8; 4]) -> bool {
    matches!(
        chunk_type,
        b"tEXt" | b"iTXt" | b"zTXt" | b"eXIf" | b"pHYs" | b"tIME"
    )
}

fn is_singleton_chunk(chunk_type: &[u8; 4]) -> bool {
    matches!(
        chunk_type,
        b"sRGB"
            | b"gAMA"
            | b"cHRM"
            | b"iCCP"
            | b"cICP"
            | b"mDCv"
            | b"cLLi"
            | b"pHYs"
            | b"oFFs"
            | b"eXIf"
            | b"tIME"
    )
}

fn must_precede_idat(chunk_type: &[u8; 4]) -> bool {
    is_color_chunk(chunk_type) || matches!(chunk_type, b"pHYs" | b"oFFs")
}

fn is_excluded_chunk(chunk_type: &[u8; 4]) -> bool {
    matches!(
        chunk_type,
        b"IHDR" | b"PLTE" | b"IDAT" | b"IEND" | b"tRNS" | b"bKGD" | b"hIST" | b"sBIT" | b"sPLT"
    )
}

fn is_safe_to_copy(chunk_type: &[u8; 4]) -> bool {
    // Per RFC 2083 §3.3, safe-to-copy applies strictly to ancillary chunks
    // (bit 5 of byte 0 == 1 AND bit 5 of byte 3 == 1).
    chunk_type.iter().all(|b| b.is_ascii_alphabetic())
        && (chunk_type[0] & 0x20) != 0
        && (chunk_type[3] & 0x20) != 0
}

fn should_preserve_on_parse(chunk_type: &[u8; 4]) -> bool {
    if is_excluded_chunk(chunk_type) {
        return false;
    }
    is_color_chunk(chunk_type) || is_metadata_chunk(chunk_type) || is_safe_to_copy(chunk_type)
}

/// Parses every chunk in a PNG byte stream using [`DEFAULT_MAX_METADATA_BYTES`].
pub fn parse_and_validate_chunks(input: &[u8]) -> Result<PreservedChunks, Error> {
    parse_and_validate_chunks_with_limit(input, DEFAULT_MAX_METADATA_BYTES)
}

/// Parses every chunk in a PNG byte stream, verifies its CRC-32, checks structural
/// completeness (`IHDR` first, contiguous `IDAT` present, empty `IEND` at EOF),
/// validates RFC 2083 chunk lengths (`<= 2^31 - 1`) and ASCII chunk types, and
/// bounds cumulative retained ancillary bytes to `max_metadata_bytes`.
pub fn parse_and_validate_chunks_with_limit(
    input: &[u8],
    max_metadata_bytes: usize,
) -> Result<PreservedChunks, Error> {
    if input.len() < PNG_SIGNATURE.len() || input[..8] != PNG_SIGNATURE {
        return Err(Error::InvalidPng("missing or invalid PNG signature".into()));
    }

    let mut offset: usize = PNG_SIGNATURE.len();
    let mut saw_ihdr = false;
    let mut idat_phase = IdatPhase::Before;
    let mut idat_bytes: usize = 0;
    let mut saw_iend = false;
    let mut has_trns = false;
    let mut retained_bytes: usize = 0;
    let mut seen_singletons: Vec<[u8; 4]> = Vec::new();
    let mut chunks = Vec::new();

    while offset < input.len() {
        let len_end = offset
            .checked_add(4)
            .ok_or_else(|| Error::InvalidPng("chunk offset overflow".into()))?;
        let type_end = len_end
            .checked_add(4)
            .ok_or_else(|| Error::InvalidPng("chunk type offset overflow".into()))?;
        if type_end > input.len() {
            return Err(Error::InvalidPng("truncated chunk header".into()));
        }

        let length_u32 = u32::from_be_bytes([
            input[offset],
            input[offset + 1],
            input[offset + 2],
            input[offset + 3],
        ]);
        if length_u32 > MAX_PNG_CHUNK_LEN {
            return Err(Error::InvalidPng(format!(
                "chunk length {length_u32} exceeds RFC 2083 maximum 2^31 - 1"
            )));
        }
        let length = length_u32 as usize;

        let chunk_type: [u8; 4] = [
            input[len_end],
            input[len_end + 1],
            input[len_end + 2],
            input[len_end + 3],
        ];
        if !chunk_type.iter().all(|b| b.is_ascii_alphabetic()) {
            return Err(Error::InvalidPng(format!(
                "invalid non-ASCII chunk type {chunk_type:?}"
            )));
        }

        let data_end = type_end
            .checked_add(length)
            .ok_or_else(|| Error::InvalidPng("chunk data length overflow".into()))?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| Error::InvalidPng("chunk CRC offset overflow".into()))?;
        if crc_end > input.len() {
            return Err(Error::InvalidPng(format!(
                "truncated chunk {chunk_type:?}"
            )));
        }

        let data = &input[type_end..data_end];
        let expected_crc = u32::from_be_bytes([
            input[data_end],
            input[data_end + 1],
            input[data_end + 2],
            input[data_end + 3],
        ]);

        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&chunk_type);
        hasher.update(data);
        let actual_crc = hasher.finalize();

        if actual_crc != expected_crc {
            return Err(Error::InvalidCrc {
                chunk_type,
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        if !saw_ihdr {
            if &chunk_type != b"IHDR" {
                return Err(Error::InvalidPng("first chunk must be IHDR".into()));
            }
            if data.len() != 13 {
                return Err(Error::InvalidPng(format!(
                    "IHDR must be 13 bytes, got {}",
                    data.len()
                )));
            }
            saw_ihdr = true;
        } else if &chunk_type == b"IHDR" {
            return Err(Error::InvalidPng("duplicate IHDR chunk".into()));
        }

        if &chunk_type == b"acTL" {
            return Err(Error::InvalidPng(
                "animated PNG (APNG) is not supported".into(),
            ));
        }

        if &chunk_type == b"IDAT" {
            match idat_phase {
                IdatPhase::Before | IdatPhase::In => {
                    idat_phase = IdatPhase::In;
                    idat_bytes = idat_bytes.saturating_add(data.len());
                }
                IdatPhase::After => {
                    return Err(Error::InvalidPng("non-contiguous IDAT chunks".into()));
                }
            }
        } else if &chunk_type == b"IEND" {
            if !data.is_empty() {
                return Err(Error::InvalidPng(format!(
                    "IEND chunk must be empty, got {} bytes",
                    data.len()
                )));
            }
            if crc_end != input.len() {
                return Err(Error::InvalidPng(format!(
                    "trailing {} bytes after IEND chunk",
                    input.len() - crc_end
                )));
            }
            saw_iend = true;
            break;
        } else {
            if idat_phase == IdatPhase::In {
                idat_phase = IdatPhase::After;
            }
            if &chunk_type == b"tRNS" {
                has_trns = true;
            }
            if should_preserve_on_parse(&chunk_type) {
                if is_singleton_chunk(&chunk_type) {
                    if seen_singletons.contains(&chunk_type) {
                        offset = crc_end;
                        continue;
                    }
                    seen_singletons.push(chunk_type);
                }
                if chunks.len() >= MAX_METADATA_CHUNKS {
                    return Err(Error::MemoryLimitExceeded {
                        required: chunks.len() + 1,
                        limit: MAX_METADATA_CHUNKS,
                    });
                }
                // Charge per-chunk struct and wire framing overhead so zero-length chunk floods
                // cannot bypass `max_metadata_bytes`.
                let chunk_charge = data
                    .len()
                    .saturating_add(std::mem::size_of::<RawChunk>())
                    .saturating_add(12);
                let next_retained =
                    retained_bytes
                        .checked_add(chunk_charge)
                        .ok_or(Error::MemoryLimitExceeded {
                            required: usize::MAX,
                            limit: max_metadata_bytes,
                        })?;
                if next_retained > max_metadata_bytes {
                    return Err(Error::MemoryLimitExceeded {
                        required: next_retained,
                        limit: max_metadata_bytes,
                    });
                }
                retained_bytes = next_retained;

                let placement = if idat_phase == IdatPhase::Before {
                    ChunkPlacement::BeforeIdat
                } else {
                    ChunkPlacement::AfterIdat
                };
                chunks.push(RawChunk {
                    chunk_type,
                    data: data.to_vec(),
                    placement,
                });
            }
        }

        offset = crc_end;
    }

    if !saw_ihdr {
        return Err(Error::InvalidPng("missing IHDR chunk".into()));
    }
    if idat_phase == IdatPhase::Before || idat_bytes == 0 {
        return Err(Error::InvalidPng("missing or empty IDAT stream".into()));
    }
    if !saw_iend {
        return Err(Error::InvalidPng("missing IEND chunk".into()));
    }

    Ok(PreservedChunks { chunks, has_trns })
}

/// Filters preserved chunks for writing an output PNG with the given layout.
///
/// Returns `(before_idat, after_idat)`.
/// - Compatible color chunks (`sRGB`, `gAMA`, `cHRM`, `iCCP`, `cICP`, `mDCv`, `cLLi`,
///   with `iCCP`/`cICP`/`mDCv` dropped only if compacting color input to grayscale) are
///   preserved and placed before `IDAT`.
/// - Duplicate singleton chunks (`sRGB`, `gAMA`, `cHRM`, `iCCP`, `cICP`, `mDCv`, `cLLi`,
///   `pHYs`, `oFFs`, `eXIf`, `tIME`) are deduplicated (first occurrence wins).
/// - When `keep_metadata` is `true`, metadata and safe-to-copy ancillary chunks are
///   retained in their original placement (with `pHYs`/`oFFs` forced before `IDAT`).
/// - When `keep_metadata` is `false`, only compatible color chunks are kept.
pub fn filter_chunks_for_output(
    preserved: &PreservedChunks,
    input_layout: PixelLayout,
    output_layout: PixelLayout,
    keep_metadata: bool,
) -> (Vec<RawChunk>, Vec<RawChunk>) {
    let mut before_idat = Vec::new();
    let mut after_idat = Vec::new();
    let mut seen_singletons: Vec<[u8; 4]> = Vec::new();
    let drop_rgb_profiles = !input_layout.is_grayscale() && output_layout.is_grayscale();
    // Per ISO 15948 §11.3.2.5, `sRGB` and `iCCP` are mutually exclusive; keep `iCCP`.
    let has_iccp = preserved.contains(b"iCCP") && !drop_rgb_profiles;

    for chunk in &preserved.chunks {
        let ct = &chunk.chunk_type;
        if is_excluded_chunk(ct) {
            continue;
        }

        if is_singleton_chunk(ct) {
            if seen_singletons.contains(ct) {
                continue;
            }
            seen_singletons.push(*ct);
        }

        if is_color_chunk(ct) {
            if (ct == b"iCCP" || ct == b"cICP" || ct == b"mDCv") && drop_rgb_profiles {
                continue;
            }
            if ct == b"sRGB" && has_iccp {
                continue;
            }
            before_idat.push(RawChunk {
                chunk_type: *ct,
                data: chunk.data.clone(),
                placement: ChunkPlacement::BeforeIdat,
            });
            continue;
        }

        if !keep_metadata {
            continue;
        }

        if is_metadata_chunk(ct) || is_safe_to_copy(ct) {
            let placement = if must_precede_idat(ct) {
                ChunkPlacement::BeforeIdat
            } else {
                chunk.placement
            };
            let out = RawChunk {
                chunk_type: *ct,
                data: chunk.data.clone(),
                placement,
            };
            match placement {
                ChunkPlacement::BeforeIdat => before_idat.push(out),
                ChunkPlacement::AfterIdat => after_idat.push(out),
            }
        }
    }

    (before_idat, after_idat)
}
