use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write;
use velvetpng::codec::{
    clear_hidden_alpha_pixels, compact_layout, decode_png, encode_png_from_filtered,
};
use velvetpng::config::{OptimizeConfig, PixelLayout, Preset};
use velvetpng::error::Error;
use velvetpng::metadata::{
    filter_chunks_for_output, parse_and_validate_chunks, ChunkPlacement,
};

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

fn make_chunk(chunk_type: [u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(&chunk_type);
    crc_input.extend_from_slice(data);
    let crc = crc32fast::hash(&crc_input);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

fn make_ihdr(width: u32, height: u32, bit_depth: u8, color_type: u8) -> Vec<u8> {
    let mut data = Vec::with_capacity(13);
    data.extend_from_slice(&width.to_be_bytes());
    data.extend_from_slice(&height.to_be_bytes());
    data.push(bit_depth);
    data.push(color_type);
    data.push(0); // compression
    data.push(0); // filter
    data.push(0); // interlace
    make_chunk(*b"IHDR", &data)
}

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data).unwrap();
    encoder.finish().unwrap()
}

fn make_simple_png(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    before_idat: &[([u8; 4], &[u8])],
    after_idat: &[([u8; 4], &[u8])],
    raw_filtered: &[u8],
) -> Vec<u8> {
    let mut png = Vec::new();
    png.extend_from_slice(&PNG_SIGNATURE);
    png.extend_from_slice(&make_ihdr(width, height, bit_depth, color_type));
    for (ct, data) in before_idat {
        png.extend_from_slice(&make_chunk(*ct, data));
    }
    let idat = zlib_compress(raw_filtered);
    png.extend_from_slice(&make_chunk(*b"IDAT", &idat));
    for (ct, data) in after_idat {
        png.extend_from_slice(&make_chunk(*ct, data));
    }
    png.extend_from_slice(&make_chunk(*b"IEND", &[]));
    png
}

fn filter_none(width: u32, height: u32, bpp: usize, pixels: &[u8]) -> Vec<u8> {
    let row_bytes = width as usize * bpp;
    let mut out = Vec::with_capacity(height as usize * (1 + row_bytes));
    for y in 0..height as usize {
        out.push(0);
        let start = y * row_bytes;
        out.extend_from_slice(&pixels[start..start + row_bytes]);
    }
    out
}

#[test]
fn config_and_layout_basics() {
    assert_eq!(Preset::Lossless.quality(), 0);
    assert_eq!(Preset::Archival.quality(), 25);
    assert_eq!(Preset::Balanced.quality(), 50);
    assert_eq!(Preset::Compact.quality(), 80);

    assert_eq!(PixelLayout::Gray8.channels(), 1);
    assert_eq!(PixelLayout::GrayAlpha8.channels(), 2);
    assert_eq!(PixelLayout::Rgb8.channels(), 3);
    assert_eq!(PixelLayout::Rgba8.channels(), 4);

    assert!(!PixelLayout::Gray8.has_alpha());
    assert!(PixelLayout::GrayAlpha8.has_alpha());
    assert!(!PixelLayout::Rgb8.has_alpha());
    assert!(PixelLayout::Rgba8.has_alpha());

    assert!(PixelLayout::Gray8.is_grayscale());
    assert!(PixelLayout::GrayAlpha8.is_grayscale());
    assert!(!PixelLayout::Rgb8.is_grayscale());
    assert!(!PixelLayout::Rgba8.is_grayscale());

    assert_eq!(PixelLayout::Gray8.png_color_type(), 0);
    assert_eq!(PixelLayout::GrayAlpha8.png_color_type(), 4);
    assert_eq!(PixelLayout::Rgb8.png_color_type(), 2);
    assert_eq!(PixelLayout::Rgba8.png_color_type(), 6);

    let cfg = OptimizeConfig::default();
    assert_eq!(cfg.quality, 50);
    assert!(cfg.keep_metadata);
    assert_eq!(cfg.compression_level, 6);
    assert!(cfg.skip_if_larger);
    assert!(cfg.clear_hidden_alpha);
    assert_eq!(cfg.max_dimensions, (16384, 16384));
    assert_eq!(cfg.max_decoded_bytes, 256 * 1024 * 1024);
    assert!(cfg.validate().is_ok());

    let mut bad_q = OptimizeConfig::with_quality(101);
    assert!(matches!(bad_q.validate(), Err(Error::InvalidConfig(_))));
    bad_q.quality = 50;
    bad_q.compression_level = 0;
    assert!(matches!(bad_q.validate(), Err(Error::InvalidConfig(_))));
    bad_q.compression_level = 10;
    assert!(matches!(bad_q.validate(), Err(Error::InvalidConfig(_))));
    bad_q.compression_level = 6;
    bad_q.max_dimensions = (0, 100);
    assert!(matches!(bad_q.validate(), Err(Error::InvalidConfig(_))));

    let preset_cfg = OptimizeConfig::from_preset(Preset::Archival);
    assert_eq!(preset_cfg.quality, 25);
    assert!(preset_cfg.validate().is_ok());
}

#[test]
fn rejects_dimension_bomb_before_allocating() {
    let mut png = Vec::new();
    png.extend_from_slice(&PNG_SIGNATURE);
    png.extend_from_slice(&make_ihdr(65535, 65535, 8, 6));
    png.extend_from_slice(&make_chunk(*b"IDAT", &zlib_compress(&[0])));
    png.extend_from_slice(&make_chunk(*b"IEND", &[]));

    let cfg = OptimizeConfig::default();
    let err = decode_png(&png, &cfg).unwrap_err();
    assert!(
        matches!(
            err,
            Error::DimensionsExceeded {
                width: 65535,
                height: 65535,
                ..
            }
        ),
        "expected DimensionsExceeded, got {err:?}"
    );
}

#[test]
fn rejects_zero_dimensions() {
    let mut png = Vec::new();
    png.extend_from_slice(&PNG_SIGNATURE);
    png.extend_from_slice(&make_ihdr(0, 10, 8, 2));
    png.extend_from_slice(&make_chunk(*b"IDAT", &zlib_compress(&[])));
    png.extend_from_slice(&make_chunk(*b"IEND", &[]));

    let err = decode_png(&png, &OptimizeConfig::default()).unwrap_err();
    assert!(matches!(err, Error::InvalidPng(_)));
}

#[test]
fn rejects_max_decoded_bytes_exceeded() {
    let pixels = vec![42u8; 10 * 10 * 4];
    let filtered = filter_none(10, 10, 4, &pixels);
    let png = make_simple_png(10, 10, 8, 6, &[], &[], &filtered);

    let cfg = OptimizeConfig {
        max_decoded_bytes: 100, // 10*10*4 = 400 > 100
        ..Default::default()
    };
    let err = decode_png(&png, &cfg).unwrap_err();
    assert!(
        matches!(err, Error::MemoryLimitExceeded { .. }),
        "expected MemoryLimitExceeded, got {err:?}"
    );
}

#[test]
fn rejects_corrupted_crc_critical_and_ancillary() {
    let pixels = vec![10u8, 20, 30, 40, 50, 60];
    let filtered = filter_none(2, 1, 3, &pixels);
    let mut png = make_simple_png(2, 1, 8, 2, &[(*b"tEXt", b"Comment\0Hello")], &[], &filtered);

    // Flip a bit in the tEXt chunk data
    let idx = png.windows(4).position(|w| w == b"tEXt").unwrap() + 4;
    png[idx] ^= 0x01;

    let err = parse_and_validate_chunks(&png).unwrap_err();
    assert!(
        matches!(err, Error::InvalidCrc { chunk_type, .. } if chunk_type == *b"tEXt"),
        "expected InvalidCrc for tEXt, got {err:?}"
    );

    // Flip a bit in IHDR
    let mut png2 = make_simple_png(2, 1, 8, 2, &[], &[], &filtered);
    png2[16] ^= 0x01;
    let err2 = decode_png(&png2, &OptimizeConfig::default()).unwrap_err();
    assert!(
        matches!(err2, Error::InvalidCrc { chunk_type, .. } if chunk_type == *b"IHDR"),
        "expected InvalidCrc for IHDR, got {err2:?}"
    );
}

#[test]
fn rejects_truncated_stream_and_bad_signature() {
    assert!(matches!(
        parse_and_validate_chunks(b"not a png"),
        Err(Error::InvalidPng(_))
    ));

    let pixels = vec![10u8, 20, 30];
    let filtered = filter_none(1, 1, 3, &pixels);
    let png = make_simple_png(1, 1, 8, 2, &[], &[], &filtered);
    let truncated = &png[..png.len() - 5];
    assert!(matches!(
        parse_and_validate_chunks(truncated),
        Err(Error::InvalidPng(_))
    ));
}

#[test]
fn rejects_16bit_png() {
    let raw = [0u8, 1, 0, 2, 0, 3, 0]; // filter byte + 1x1 16-bit RGB
    let png = make_simple_png(1, 1, 16, 2, &[], &[], &raw);
    let err = decode_png(&png, &OptimizeConfig::default()).unwrap_err();
    assert!(
        matches!(err, Error::UnsupportedBitDepth(16)),
        "expected UnsupportedBitDepth(16), got {err:?}"
    );
}

#[test]
fn lossless_layout_compaction_all_cases() {
    // RGBA with all A=255 -> RGB
    let rgba_opaque = vec![10, 20, 30, 255, 40, 50, 60, 255];
    let (out, layout) = compact_layout(&rgba_opaque, 2, 1, PixelLayout::Rgba8);
    assert_eq!(layout, PixelLayout::Rgb8);
    assert_eq!(out, vec![10, 20, 30, 40, 50, 60]);

    // RGB with R==G==B -> Gray8
    let rgb_gray = vec![10, 10, 10, 200, 200, 200];
    let (out, layout) = compact_layout(&rgb_gray, 2, 1, PixelLayout::Rgb8);
    assert_eq!(layout, PixelLayout::Gray8);
    assert_eq!(out, vec![10, 200]);

    // RGBA with R==G==B and varying A -> GrayAlpha8
    let rgba_gray_alpha = vec![10, 10, 10, 128, 200, 200, 200, 255];
    let (out, layout) = compact_layout(&rgba_gray_alpha, 2, 1, PixelLayout::Rgba8);
    assert_eq!(layout, PixelLayout::GrayAlpha8);
    assert_eq!(out, vec![10, 128, 200, 255]);

    // RGBA with R==G==B and all A=255 -> Gray8
    let rgba_gray_opaque = vec![77, 77, 77, 255, 88, 88, 88, 255];
    let (out, layout) = compact_layout(&rgba_gray_opaque, 2, 1, PixelLayout::Rgba8);
    assert_eq!(layout, PixelLayout::Gray8);
    assert_eq!(out, vec![77, 88]);

    // GrayAlpha with all A=255 -> Gray8
    let ga_opaque = vec![12, 255, 34, 255];
    let (out, layout) = compact_layout(&ga_opaque, 2, 1, PixelLayout::GrayAlpha8);
    assert_eq!(layout, PixelLayout::Gray8);
    assert_eq!(out, vec![12, 34]);

    // Color RGBA with varying alpha stays Rgba8
    let rgba_color = vec![10, 20, 30, 100, 40, 50, 60, 255];
    let (out, layout) = compact_layout(&rgba_color, 2, 1, PixelLayout::Rgba8);
    assert_eq!(layout, PixelLayout::Rgba8);
    assert_eq!(out, rgba_color);
}

#[test]
fn iccp_dropped_when_color_compacted_to_grayscale() {
    let pixels = vec![100u8, 100, 100, 150, 150, 150];
    let filtered = filter_none(2, 1, 3, &pixels);
    let png = make_simple_png(
        2,
        1,
        8,
        2,
        &[(*b"iCCP", b"sRGB\0\0x"), (*b"gAMA", &45455u32.to_be_bytes())],
        &[],
        &filtered,
    );

    let preserved = parse_and_validate_chunks(&png).unwrap();

    // Staying RGB keeps iCCP
    let (before_rgb, after_rgb) =
        filter_chunks_for_output(&preserved, PixelLayout::Rgb8, PixelLayout::Rgb8, false);
    assert!(before_rgb.iter().any(|c| c.chunk_type == *b"iCCP"));
    assert!(before_rgb.iter().any(|c| c.chunk_type == *b"gAMA"));
    assert!(after_rgb.is_empty());

    // Compacting RGB -> Gray8 drops iCCP, keeps gAMA
    let (before_gray, _) =
        filter_chunks_for_output(&preserved, PixelLayout::Rgb8, PixelLayout::Gray8, false);
    assert!(!before_gray.iter().any(|c| c.chunk_type == *b"iCCP"));
    assert!(before_gray.iter().any(|c| c.chunk_type == *b"gAMA"));

    // Compacting RGBA -> GrayAlpha8 also drops iCCP
    let (before_ga, _) =
        filter_chunks_for_output(&preserved, PixelLayout::Rgba8, PixelLayout::GrayAlpha8, false);
    assert!(!before_ga.iter().any(|c| c.chunk_type == *b"iCCP"));

    // Already grayscale input with grayscale iCCP keeps it
    let (before_keep_gray, _) =
        filter_chunks_for_output(&preserved, PixelLayout::Gray8, PixelLayout::Gray8, false);
    assert!(before_keep_gray.iter().any(|c| c.chunk_type == *b"iCCP"));
}

#[test]
fn metadata_roundtrip_and_stripping_preserve_placement() {
    let phys = [0u8, 0, 0x0b, 0x13, 0, 0, 0x0b, 0x13, 1];
    let cicp = [1u8, 13, 0, 1];
    let chrm = [0u8; 32];
    let time = [0x07u8, 0xea, 12, 24, 13, 0, 0];
    let pixels = vec![10u8, 20, 30];
    let filtered = filter_none(1, 1, 3, &pixels);

    let gama = 45455u32.to_be_bytes();
    let before_in: Vec<([u8; 4], &[u8])> = vec![
        (*b"sRGB", &[0]),
        (*b"gAMA", &gama),
        (*b"cHRM", &chrm),
        (*b"cICP", &cicp),
        (*b"tEXt", b"Author\0Velvet"),
        (*b"bKGD", &[0, 0, 0, 0, 0, 0]),
    ];
    let after_in: Vec<([u8; 4], &[u8])> = vec![
        (*b"pHYs", &phys), // mis-placed after IDAT; should be forced BeforeIdat
        (*b"iTXt", b"Description\0\0\0\0\0Test"),
        (*b"eXIf", b"Exif\0\0MM"),
        (*b"tIME", &time),
        (*b"tEst", b"safe-to-copy"),
        (*b"uNkN", b"unsafe-to-copy"),
    ];

    let png = make_simple_png(1, 1, 8, 2, &before_in, &after_in, &filtered);
    let preserved = parse_and_validate_chunks(&png).unwrap();

    // Never carry over bKGD or unsafe-to-copy unknown chunk
    assert!(!preserved.chunks.iter().any(|c| c.chunk_type == *b"bKGD"));
    assert!(!preserved.chunks.iter().any(|c| c.chunk_type == *b"uNkN"));

    // keep_metadata = true
    let (before_out, after_out) =
        filter_chunks_for_output(&preserved, PixelLayout::Rgb8, PixelLayout::Rgb8, true);
    let before_types: Vec<[u8; 4]> = before_out.iter().map(|c| c.chunk_type).collect();
    let after_types: Vec<[u8; 4]> = after_out.iter().map(|c| c.chunk_type).collect();

    assert!(before_types.contains(b"sRGB"));
    assert!(before_types.contains(b"gAMA"));
    assert!(before_types.contains(b"cHRM"));
    assert!(before_types.contains(b"cICP"));
    assert!(before_types.contains(b"pHYs"));
    assert!(before_types.contains(b"tEXt"));

    assert!(after_types.contains(b"iTXt"));
    assert!(after_types.contains(b"eXIf"));
    assert!(after_types.contains(b"tIME"));
    assert!(after_types.contains(b"tEst"));
    assert!(!after_types.contains(b"pHYs"));

    // keep_metadata = false keeps only color chunks
    let (before_strip, after_strip) =
        filter_chunks_for_output(&preserved, PixelLayout::Rgb8, PixelLayout::Rgb8, false);
    let strip_types: Vec<[u8; 4]> = before_strip.iter().map(|c| c.chunk_type).collect();
    assert!(strip_types.contains(b"sRGB"));
    assert!(strip_types.contains(b"gAMA"));
    assert!(strip_types.contains(b"cHRM"));
    assert!(strip_types.contains(b"cICP"));
    assert!(!strip_types.contains(b"pHYs"));
    assert!(!strip_types.contains(b"tEXt"));
    assert!(after_strip.is_empty());

    // Roundtrip encode + decode
    let encoded = encode_png_from_filtered(
        1,
        1,
        PixelLayout::Rgb8,
        &filtered,
        &before_out,
        &after_out,
        6,
    )
    .unwrap();
    let decoded = decode_png(&encoded, &OptimizeConfig::default()).unwrap();
    assert_eq!(decoded.width, 1);
    assert_eq!(decoded.height, 1);
    assert_eq!(decoded.layout, PixelLayout::Rgb8);
    assert_eq!(decoded.pixels, pixels);
    assert!(decoded
        .chunks
        .chunks
        .iter()
        .any(|c| c.chunk_type == *b"tEXt" && c.placement == ChunkPlacement::BeforeIdat));
    assert!(decoded
        .chunks
        .chunks
        .iter()
        .any(|c| c.chunk_type == *b"eXIf" && c.placement == ChunkPlacement::AfterIdat));
}

#[test]
fn mdcv_clli_preserved_and_mdcv_blocks_gray_compaction_and_singletons_dedup() {
    let mut base = Vec::from(PNG_SIGNATURE);
    let mut push = |tag: [u8; 4], data: &[u8]| {
        base.extend_from_slice(&(data.len() as u32).to_be_bytes());
        base.extend_from_slice(&tag);
        base.extend_from_slice(data);
        let mut h = crc32fast::Hasher::new();
        h.update(&tag);
        h.update(data);
        base.extend_from_slice(&h.finalize().to_be_bytes());
    };
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&2u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&2u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2; // Rgb8
    push(*b"IHDR", &ihdr);
    // Grayscale pixels that would normally compact to Gray8 unless mDCv blocks it.
    let pixels = vec![80u8, 80, 80, 90, 90, 90, 100, 100, 100, 110, 110, 110];
    let mut raw = Vec::new();
    for y in 0..2 {
        raw.push(0);
        raw.extend_from_slice(&pixels[y * 6..(y + 1) * 6]);
    }
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut enc, &raw).unwrap();
    let idat = enc.finish().unwrap();

    // Duplicate singletons: mDCv, cLLi, oFFs, tIME, pHYs.
    push(*b"mDCv", &[1u8; 24]);
    push(*b"mDCv", &[2u8; 24]);
    push(*b"cLLi", &[3u8; 4]);
    push(*b"cLLi", &[4u8; 4]);
    push(*b"oFFs", &[0u8; 9]);
    push(*b"oFFs", &[1u8; 9]);
    push(*b"pHYs", &[0, 0, 1, 0, 0, 0, 1, 0, 1]);
    push(*b"pHYs", &[0, 0, 2, 0, 0, 0, 2, 0, 1]);
    push(*b"IDAT", &idat);
    push(*b"tIME", &[0x07, 0xEA, 1, 1, 0, 0, 0]);
    push(*b"tIME", &[0x07, 0xEA, 1, 2, 0, 0, 0]);
    push(*b"IEND", &[]);

    let parsed = parse_and_validate_chunks(&base).unwrap();
    for tag in [b"mDCv", b"cLLi", b"oFFs", b"pHYs", b"tIME"] {
        assert_eq!(
            parsed.chunks.iter().filter(|c| &c.chunk_type == tag).count(),
            1,
            "singleton {} was not deduplicated",
            std::str::from_utf8(tag).unwrap()
        );
    }

    // With keep_metadata = false, mDCv and cLLi are still preserved as color chunks and
    // mDCv prevents RGB -> Gray8 compaction.
    let mut cfg = OptimizeConfig::from_preset(Preset::Lossless);
    cfg.keep_metadata = false;
    cfg.skip_if_larger = false;
    let (out, rep) = velvetpng::optimize_png_bytes(&base, &cfg).unwrap();
    assert_eq!(rep.output_layout, PixelLayout::Rgb8);
    let out_chunks = parse_and_validate_chunks(&out).unwrap();
    assert!(out_chunks.chunks.iter().any(|c| c.chunk_type == *b"mDCv" && c.placement == ChunkPlacement::BeforeIdat));
    assert!(out_chunks.chunks.iter().any(|c| c.chunk_type == *b"cLLi" && c.placement == ChunkPlacement::BeforeIdat));
}

#[test]
fn clear_hidden_alpha_only_zeroes_transparent_pixels() {
    let mut rgba = vec![
        10, 20, 30, 0, // transparent -> RGB cleared
        40, 50, 60, 1, // non-zero alpha -> untouched
        70, 80, 90, 255, // opaque -> untouched
    ];
    clear_hidden_alpha_pixels(&mut rgba, PixelLayout::Rgba8);
    assert_eq!(rgba, vec![0, 0, 0, 0, 40, 50, 60, 1, 70, 80, 90, 255]);

    let mut ga = vec![123, 0, 200, 1, 50, 255];
    clear_hidden_alpha_pixels(&mut ga, PixelLayout::GrayAlpha8);
    assert_eq!(ga, vec![0, 0, 200, 1, 50, 255]);
}

#[test]
fn palette_with_trns_expands_to_rgba8() {
    let mut png = Vec::new();
    png.extend_from_slice(&PNG_SIGNATURE);
    png.extend_from_slice(&make_ihdr(2, 1, 8, 3)); // indexed color
    png.extend_from_slice(&make_chunk(*b"PLTE", &[255, 0, 0, 0, 255, 0]));
    png.extend_from_slice(&make_chunk(*b"tRNS", &[0, 128]));
    let idat = zlib_compress(&[0, 0, 1]); // filter None, indices 0 and 1
    png.extend_from_slice(&make_chunk(*b"IDAT", &idat));
    png.extend_from_slice(&make_chunk(*b"IEND", &[]));

    let decoded = decode_png(&png, &OptimizeConfig::default()).unwrap();
    assert_eq!(decoded.layout, PixelLayout::Rgba8);
    assert_eq!(decoded.pixels, vec![255, 0, 0, 0, 0, 255, 0, 128]);
}

#[test]
fn rejects_rfc2083_invalid_chunk_len_non_ascii_iend_and_trailing_bytes() {
    use velvetpng::metadata::{parse_and_validate_chunks, parse_and_validate_chunks_with_limit, PNG_SIGNATURE};
    use velvetpng::error::Error;

    // 1. Chunk length > 2^31 - 1
    let mut bad_len = PNG_SIGNATURE.to_vec();
    bad_len.extend_from_slice(&0x8000_0000u32.to_be_bytes());
    bad_len.extend_from_slice(b"IHDR");
    assert!(matches!(parse_and_validate_chunks(&bad_len), Err(Error::InvalidPng(_))));

    // 2. Non-ASCII chunk type
    let mut bad_type = PNG_SIGNATURE.to_vec();
    bad_type.extend_from_slice(&0u32.to_be_bytes());
    bad_type.extend_from_slice(b"IH 0");
    bad_type.extend_from_slice(&0u32.to_be_bytes());
    assert!(matches!(parse_and_validate_chunks(&bad_type), Err(Error::InvalidPng(_))));

    // Helper to build a minimal valid 1x1 Gray8 PNG
    let valid_png = {
        let mut out = Vec::new();
        let mut enc = png::Encoder::new(&mut out, 1, 1);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(&[42]).unwrap();
        out
    };

    // 3. Trailing bytes after IEND
    let mut trailing = valid_png.clone();
    trailing.extend_from_slice(&[0xDE, 0xAD]);
    assert!(matches!(parse_and_validate_chunks(&trailing), Err(Error::InvalidPng(_))));

    // 4. Metadata-bomb cap enforced
    let mut with_big_text = valid_png[..valid_png.len() - 12].to_vec(); // strip IEND
    let payload = vec![b'A'; 4096];
    with_big_text.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    with_big_text.extend_from_slice(b"tEXt");
    with_big_text.extend_from_slice(&payload);
    let mut h = crc32fast::Hasher::new();
    h.update(b"tEXt");
    h.update(&payload);
    with_big_text.extend_from_slice(&h.finalize().to_be_bytes());
    with_big_text.extend_from_slice(&valid_png[valid_png.len() - 12..]);
    assert!(matches!(
        parse_and_validate_chunks_with_limit(&with_big_text, 1024),
        Err(Error::MemoryLimitExceeded { .. })
    ));
}

#[test]
fn cicp_dropped_when_color_compacted_to_grayscale() {
    use velvetpng::config::PixelLayout;
    use velvetpng::metadata::{ChunkPlacement, PreservedChunks, RawChunk, filter_chunks_for_output};

    let preserved = PreservedChunks {
        chunks: vec![
            RawChunk { chunk_type: *b"cICP", data: vec![1, 13, 0, 1], placement: ChunkPlacement::BeforeIdat },
            RawChunk { chunk_type: *b"sRGB", data: vec![0], placement: ChunkPlacement::BeforeIdat },
        ],
        has_trns: false,
    };
    let (before_gray, _) = filter_chunks_for_output(&preserved, PixelLayout::Rgb8, PixelLayout::Gray8, true);
    assert!(before_gray.iter().all(|c| &c.chunk_type != b"cICP"));
    assert!(before_gray.iter().any(|c| &c.chunk_type == b"sRGB"));

    let (before_rgb, _) = filter_chunks_for_output(&preserved, PixelLayout::Rgb8, PixelLayout::Rgb8, true);
    assert!(before_rgb.iter().any(|c| &c.chunk_type == b"cICP"));
}
