#[cfg(feature = "cli")]
use std::fs;
#[cfg(feature = "cli")]
use std::process::Command;

use velvetpng::codec::{decode_png, encode_png_from_filtered};
use velvetpng::config::{OptimizeConfig, PixelLayout, Preset};
use velvetpng::engine::velvet_avg;
use velvetpng::mask::compute_visual_mask;
use velvetpng::metadata::{ChunkPlacement, PNG_SIGNATURE, RawChunk, filter_chunks_for_output, parse_and_validate_chunks};
use velvetpng::metrics::compute_metrics;
use velvetpng::{Error, optimize_png_bytes};

fn build_png(width: u32, height: u32, color_type: u8, idat_chunks: &[&[u8]], extra_before: &[([u8; 4], &[u8])], extra_after: &[([u8; 4], &[u8])]) -> Vec<u8> {
    let mut out = Vec::from(PNG_SIGNATURE);
    let mut push = |tag: [u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&tag);
        out.extend_from_slice(data);
        let mut h = crc32fast::Hasher::new();
        h.update(&tag);
        h.update(data);
        out.extend_from_slice(&h.finalize().to_be_bytes());
    };
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = color_type;
    push(*b"IHDR", &ihdr);
    for (tag, data) in extra_before {
        push(*tag, data);
    }
    for idat in idat_chunks {
        push(*b"IDAT", idat);
    }
    for (tag, data) in extra_after {
        push(*tag, data);
    }
    push(*b"IEND", &[]);
    out
}

fn minimal_rgb_png(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        pixels.extend_from_slice(&rgb);
    }
    let (filt, _) = velvetpng::filter::encode_lossless_filtered(&pixels, w, h, PixelLayout::Rgb8);
    encode_png_from_filtered(w, h, PixelLayout::Rgb8, &filt, &[], &[], 6).unwrap()
}

#[test]
fn rejects_apng_and_empty_idat_and_unknown_critical_safe_chunk() {
    let base = minimal_rgb_png(2, 2, [10, 20, 30]);
    // Extract IDAT payload from valid PNG
    let mut pos = 8usize;
    let mut idat = Vec::new();
    while pos + 12 <= base.len() {
        let len = u32::from_be_bytes(base[pos..pos + 4].try_into().unwrap()) as usize;
        let tag = &base[pos + 4..pos + 8];
        if tag == b"IDAT" {
            idat.extend_from_slice(&base[pos + 8..pos + 8 + len]);
        }
        pos += 12 + len;
    }

    let apng = build_png(2, 2, 2, &[&idat], &[(*b"acTL", &[0, 0, 0, 2, 0, 0, 0, 0])], &[]);
    assert!(matches!(optimize_png_bytes(&apng, &OptimizeConfig::default()), Err(Error::InvalidPng(_))));

    let empty_idat = build_png(2, 2, 2, &[&[]], &[], &[]);
    assert!(matches!(parse_and_validate_chunks(&empty_idat), Err(Error::InvalidPng(_))));

    // Unknown CRITICAL chunk with lowercase 4th byte (`Foob`) must NOT be preserved as safe-to-copy.
    let with_crit = build_png(2, 2, 2, &[&idat], &[(*b"Foob", b"bad")], &[]);
    let chunks = parse_and_validate_chunks(&with_crit).unwrap();
    assert!(!chunks.contains(b"Foob"));
}

#[test]
fn preserves_rgb_iccp_on_gray_pixels_and_resolves_srgb_conflict_and_offs_placement() {
    let gray_rgb = minimal_rgb_png(4, 4, [120, 120, 120]);
    let mut pos = 8usize;
    let mut idat = Vec::new();
    while pos + 12 <= gray_rgb.len() {
        let len = u32::from_be_bytes(gray_rgb[pos..pos + 4].try_into().unwrap()) as usize;
        if &gray_rgb[pos + 4..pos + 8] == b"IDAT" {
            idat.extend_from_slice(&gray_rgb[pos + 8..pos + 8 + len]);
        }
        pos += 12 + len;
    }

    let fake_iccp = b"AdobeRGB\0\0\x78\x9c\x03\x00\x00\x00\x00\x01";
    let with_iccp_and_srgb = build_png(
        4,
        4,
        2,
        &[&idat],
        &[(*b"sRGB", &[0]), (*b"iCCP", fake_iccp)],
        &[(*b"oFFs", &[0, 0, 0, 1, 0, 0, 0, 2, 0])],
    );
    let mut cfg = OptimizeConfig::from_preset(Preset::Lossless);
    cfg.skip_if_larger = false;
    let (out, report) = optimize_png_bytes(&with_iccp_and_srgb, &cfg).unwrap();
    // Must stay Rgb8 instead of dropping iCCP via Gray8 compaction.
    assert_eq!(report.output_layout, PixelLayout::Rgb8);
    let out_chunks = parse_and_validate_chunks(&out).unwrap();
    assert!(out_chunks.contains(b"iCCP"));
    assert!(!out_chunks.contains(b"sRGB"));
    let offs = out_chunks.chunks.iter().find(|c| &c.chunk_type == b"oFFs").unwrap();
    assert_eq!(offs.placement, ChunkPlacement::BeforeIdat);

    // Direct filter_chunks_for_output test for duplicate singleton & oFFs ordering
    let preserved = velvetpng::metadata::PreservedChunks {
        chunks: vec![
            RawChunk { chunk_type: *b"oFFs", data: vec![0; 9], placement: ChunkPlacement::AfterIdat },
            RawChunk { chunk_type: *b"sRGB", data: vec![0], placement: ChunkPlacement::BeforeIdat },
            RawChunk { chunk_type: *b"iCCP", data: fake_iccp.to_vec(), placement: ChunkPlacement::BeforeIdat },
        ],
        has_trns: false,
    };
    let (before, after) = filter_chunks_for_output(&preserved, PixelLayout::Rgb8, PixelLayout::Rgb8, true);
    assert!(before.iter().any(|c| &c.chunk_type == b"oFFs"));
    assert!(before.iter().any(|c| &c.chunk_type == b"iCCP"));
    assert!(!before.iter().any(|c| &c.chunk_type == b"sRGB"));
    assert!(after.is_empty());
}

#[test]
fn metadata_cap_is_independent_of_max_decoded_bytes_and_no_trns_uses_exact_bpp() {
    let base = minimal_rgb_png(4, 4, [50, 100, 150]);
    let mut pos = 8usize;
    let mut idat = Vec::new();
    while pos + 12 <= base.len() {
        let len = u32::from_be_bytes(base[pos..pos + 4].try_into().unwrap()) as usize;
        if &base[pos + 4..pos + 8] == b"IDAT" {
            idat.extend_from_slice(&base[pos + 8..pos + 8 + len]);
        }
        pos += 12 + len;
    }
    let big_text = vec![b'a'; 2048];
    let with_meta = build_png(4, 4, 2, &[&idat], &[], &[(*b"tEXt", &big_text)]);

    // 4x4 Rgb8 without tRNS requires exact 48 bytes (4*4*3); old bpp=4 upper bound (64) would fail.
    let cfg = OptimizeConfig {
        max_decoded_bytes: 48,
        ..Default::default()
    };
    let decoded = decode_png(&with_meta, &cfg).unwrap();
    assert_eq!(decoded.layout, PixelLayout::Rgb8);
    assert_eq!(decoded.pixels.len(), 48);
}

#[test]
fn engine_quality_zero_is_lossless_and_quality_100_stays_bounded() {
    let mut pixels = Vec::with_capacity(32 * 32 * 3);
    for y in 0..32u32 {
        for x in 0..32u32 {
            pixels.push((x * 7 + y * 3) as u8);
            pixels.push((x * 5 + y * 9) as u8);
            pixels.push((x * 11 + y * 2) as u8);
        }
    }
    let mask = compute_visual_mask(&pixels, 32, 32, PixelLayout::Rgb8);

    let out_q0 = velvet_avg::optimize(&pixels, 32, 32, PixelLayout::Rgb8, 0, &mask, &mut |_, _| {});
    assert_eq!(out_q0.reconstructed, pixels);

    let out_q100 = velvet_avg::optimize(&pixels, 32, 32, PixelLayout::Rgb8, 100, &mask, &mut |_, _| {});
    let m = compute_metrics(&pixels, &out_q100.reconstructed, 32, 32, PixelLayout::Rgb8);
    assert!(m.max_abs_err <= 4, "velvet_avg q=100 exceeded max_abs_err=4: {}", m.max_abs_err);
}

#[test]
fn metrics_signed_bounds_and_ssim_edges_and_mask_edge_sizes() {
    let orig = vec![10u8; 11 * 11 * 3];
    let mut opt = vec![12u8; 11 * 11 * 3];
    let m = compute_metrics(&orig, &opt, 11, 11, PixelLayout::Rgb8);
    assert_eq!(m.min_signed_err, 2);
    assert_eq!(m.max_signed_err, 2);

    // Perturb ONLY the rightmost column (previously dropped by SSIM stride=4 on 11x11).
    opt = orig.clone();
    for y in 0..11 {
        let idx = (y * 11 + 10) * 3;
        opt[idx] = 200;
        opt[idx + 1] = 200;
        opt[idx + 2] = 200;
    }
    let m_edge = compute_metrics(&orig, &opt, 11, 11, PixelLayout::Rgb8);
    assert!(m_edge.ssim < 0.99, "SSIM ignored rightmost edge: {}", m_edge.ssim);

    assert!(compute_visual_mask(&[], 0, 0, PixelLayout::Gray8).tolerance_scale.is_empty());
    assert_eq!(compute_visual_mask(&[42], 1, 1, PixelLayout::Gray8).tolerance_scale.len(), 1);
    assert_eq!(compute_visual_mask(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 2, PixelLayout::GrayAlpha8).tolerance_scale.len(), 4);
}

#[cfg(all(unix, feature = "cli"))]
#[test]
fn cli_refuses_symlinks_and_preserves_target_in_batch() {
    struct TempGuard(std::path::PathBuf);
    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!(
        "velvetpng_symlink_test_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let _guard = TempGuard(dir.clone());
    let target = dir.join("target.png");
    let link = dir.join("link.png");
    fs::write(&target, minimal_rgb_png(8, 8, [100, 120, 140])).unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();

    // Symlink alone must be refused without touching target.
    let status = Command::new(env!("CARGO_BIN_EXE_velvetpng"))
        .args(["--force", "--preset", "balanced"])
        .arg(&link)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(1));
    assert!(fs::symlink_metadata(&link).unwrap().file_type().is_symlink());

    // Batch with both link and target must fail on link (exit 4 partial) while still processing target.
    let status_batch = Command::new(env!("CARGO_BIN_EXE_velvetpng"))
        .args(["--force", "--preset", "balanced"])
        .arg(&link)
        .arg(&target)
        .status()
        .unwrap();
    assert_eq!(status_batch.code(), Some(4));

    // Brand-new output file must NOT be locked down to 0o600.
    use std::os::unix::fs::PermissionsExt;
    let out_new = dir.join("new_out.png");
    let status_new = Command::new(env!("CARGO_BIN_EXE_velvetpng"))
        .args(["--force", "--preset", "lossless", "-o"])
        .arg(&out_new)
        .arg(&target)
        .status()
        .unwrap();
    assert_eq!(status_new.code(), Some(0));
    let mode = fs::metadata(&out_new).unwrap().permissions().mode() & 0o777;
    assert_ne!(mode, 0o600, "brand-new output file should respect umask, got {mode:#o}");

    // Symlink MUST be refused even with default `skip_if_larger = true` on non-shrinking input.
    let status_default = Command::new(env!("CARGO_BIN_EXE_velvetpng"))
        .args(["--preset", "lossless"])
        .arg(&link)
        .status()
        .unwrap();
    assert_eq!(status_default.code(), Some(1));
}

#[test]
fn empty_chunk_flood_and_duplicate_exif_and_lossless_hidden_alpha() {
    let base = minimal_rgb_png(2, 2, [10, 20, 30]);
    let mut pos = 8usize;
    let mut idat = Vec::new();
    while pos + 12 <= base.len() {
        let len = u32::from_be_bytes(base[pos..pos + 4].try_into().unwrap()) as usize;
        if &base[pos + 4..pos + 8] == b"IDAT" {
            idat.extend_from_slice(&base[pos + 8..pos + 8 + len]);
        }
        pos += 12 + len;
    }

    // Flood with 17,000 zero-length `tEXt` chunks -> must hit MAX_METADATA_CHUNKS cap.
    let flood: Vec<([u8; 4], &[u8])> = (0..17_000).map(|_| (*b"tEXt", &[][..])).collect();
    let flood_png = build_png(2, 2, 2, &[&idat], &[], &flood);
    assert!(matches!(
        parse_and_validate_chunks(&flood_png),
        Err(Error::MemoryLimitExceeded { .. })
    ));

    // Duplicate `eXIf` chunks must deduplicate to 1.
    let dup_exif = build_png(
        2,
        2,
        2,
        &[&idat],
        &[],
        &[(*b"eXIf", b"Exif\0\0a"), (*b"eXIf", b"Exif\0\0b")],
    );
    let parsed_exif = parse_and_validate_chunks(&dup_exif).unwrap();
    assert_eq!(
        parsed_exif.chunks.iter().filter(|c| &c.chunk_type == b"eXIf").count(),
        1
    );

    // `Preset::Lossless` and `with_quality(0)` must preserve hidden RGB values under `alpha == 0`.
    assert!(!OptimizeConfig::with_quality(0).clear_hidden_alpha);
    assert!(OptimizeConfig::with_quality(25).clear_hidden_alpha);
    let pixels = vec![200u8, 100, 50, 0, 10, 20, 30, 255];
    let (filt, _) = velvetpng::filter::encode_lossless_filtered(&pixels, 2, 1, PixelLayout::Rgba8);
    let png = encode_png_from_filtered(2, 1, PixelLayout::Rgba8, &filt, &[], &[], 6).unwrap();
    let mut cfg = OptimizeConfig::from_preset(Preset::Lossless);
    cfg.skip_if_larger = false;
    let (out, _) = optimize_png_bytes(&png, &cfg).unwrap();
    let decoded = decode_png(&out, &OptimizeConfig::default()).unwrap();
    assert_eq!(decoded.pixels, pixels);
}
