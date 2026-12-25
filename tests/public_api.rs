use std::io::Cursor;
use velvetpng::metadata::parse_and_validate_chunks;
use velvetpng::{
    Error, OptimizationReport, OptimizeConfig, PixelLayout, Preset, optimize_png_bytes,
    optimize_png_bytes_with_progress, optimize_raw_pixels, optimize_raw_pixels_with_progress,
};

fn encode_test_png(width: u32, height: u32, color_type: png::ColorType, pixels: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut buf, width, height);
        encoder.set_color(color_type);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("header");
        writer.write_image_data(pixels).expect("image data");
    }
    buf
}

fn encode_test_png_with_text(
    width: u32,
    height: u32,
    color_type: png::ColorType,
    pixels: &[u8],
    keyword: &str,
    text: &str,
) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut buf, width, height);
        encoder.set_color(color_type);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .add_text_chunk(keyword.to_string(), text.to_string())
            .expect("text chunk");
        let mut writer = encoder.write_header().expect("header");
        writer.write_image_data(pixels).expect("image data");
    }
    buf
}

fn decode_png_pixels(bytes: &[u8]) -> (u32, u32, png::ColorType, Vec<u8>) {
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let mut reader = decoder.read_info().expect("read_info");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("buf size")];
    let info = reader.next_frame(&mut buf).expect("next_frame");
    buf.truncate(info.buffer_size());
    (info.width, info.height, info.color_type, buf)
}

fn make_noisy_gradient_rgb(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 3) as usize);
    let mut state: u32 = 0x1234_5678;
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let n1 = ((state >> 24) as i32 % 5) - 2;
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let n2 = ((state >> 24) as i32 % 5) - 2;
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let n3 = ((state >> 24) as i32 % 5) - 2;

            let r = ((x * 255 / width.max(1)) as i32 + n1).clamp(0, 255) as u8;
            let g = ((y * 255 / height.max(1)) as i32 + n2).clamp(0, 255) as u8;
            let b = (((x + y) * 127 / (width + height).max(1)) as i32 + n3).clamp(0, 255) as u8;
            out.extend_from_slice(&[r, g, b]);
        }
    }
    out
}

#[test]
fn report_savings_percent_handles_edge_cases() {
    let make = |orig, out| OptimizationReport {
        original_bytes: orig,
        output_bytes: out,
        skipped_larger: false,
        width: 1,
        height: 1,
        input_layout: PixelLayout::Rgb8,
        output_layout: PixelLayout::Rgb8,
        filter_counts: [1, 0, 0, 0, 0],
        unique_filtered_symbols: 1,
        zero_residual_pct: 0.0,
        elapsed_ms: 0.0,
    };

    assert!((make(1000, 600).savings_percent() - 40.0).abs() < 1e-9);
    assert!((make(0, 0).savings_percent() - 0.0).abs() < 1e-9);
    assert!((make(100, 125).savings_percent() - (-25.0)).abs() < 1e-9);
}

#[test]
fn optimize_png_bytes_lossless_round_trips_and_reports() {
    let w = 32;
    let h = 24;
    let pixels = make_noisy_gradient_rgb(w, h);
    let input = encode_test_png(w, h, png::ColorType::Rgb, &pixels);

    let mut cfg = OptimizeConfig::from_preset(Preset::Lossless);
    cfg.skip_if_larger = false;

    let mut progress_calls = Vec::new();
    let (out, report) = optimize_png_bytes_with_progress(&input, &cfg, |done, total| {
        progress_calls.push((done, total));
    })
    .expect("lossless optimize should succeed");

    let (dw, dh, ct, decoded) = decode_png_pixels(&out);
    assert_eq!((dw, dh), (w, h));
    assert_eq!(ct, png::ColorType::Rgb);
    assert_eq!(decoded, pixels);

    assert_eq!(report.original_bytes, input.len());
    assert_eq!(report.output_bytes, out.len());
    assert!(!report.skipped_larger);
    assert_eq!((report.width, report.height), (w, h));
    assert_eq!(report.input_layout, PixelLayout::Rgb8);
    assert_eq!(report.output_layout, PixelLayout::Rgb8);
    assert_eq!(report.filter_counts.iter().sum::<u32>(), h);
    assert!((1..=256).contains(&report.unique_filtered_symbols));
    assert!((0.0..=100.0).contains(&report.zero_residual_pct));
    assert!(report.elapsed_ms >= 0.0);
    assert_eq!(progress_calls.last().copied(), Some((h, h)));
}

#[test]
fn optimize_png_bytes_lossy_reports_progress_and_shrinks() {
    let w = 64;
    let h = 64;
    let pixels = make_noisy_gradient_rgb(w, h);
    let input = encode_test_png(w, h, png::ColorType::Rgb, &pixels);

    let cfg = OptimizeConfig::from_preset(Preset::Balanced);
    let mut progress_calls = Vec::new();
    let (out, report) = optimize_png_bytes_with_progress(&input, &cfg, |done, total| {
        progress_calls.push((done, total));
    })
    .expect("lossy optimize should succeed");

    assert!(!progress_calls.is_empty());
    assert_eq!(progress_calls.last().copied(), Some((h, h)));
    for pair in progress_calls.windows(2) {
        assert!(pair[0].0 <= pair[1].0);
    }

    let (dw, dh, _, _) = decode_png_pixels(&out);
    assert_eq!((dw, dh), (w, h));
    assert_eq!(report.output_bytes, out.len());
    assert_eq!(report.original_bytes, input.len());
    assert_eq!(report.filter_counts.iter().sum::<u32>(), h);
    assert!(out.len() <= input.len());
}

#[test]
fn optimize_png_bytes_metadata_and_hidden_alpha_flags() {
    let w = 8;
    let h = 8;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            if x < 4 {
                rgba.extend_from_slice(&[120, 45, 200, 0]);
            } else {
                rgba.extend_from_slice(&[(x * 20) as u8, (y * 20) as u8, 80, 255]);
            }
        }
    }
    let input = encode_test_png_with_text(w, h, png::ColorType::Rgba, &rgba, "Comment", "velvet");

    // keep_metadata = true, clear_hidden_alpha = true
    let mut cfg_keep = OptimizeConfig::from_preset(Preset::Lossless);
    cfg_keep.skip_if_larger = false;
    cfg_keep.keep_metadata = true;
    cfg_keep.clear_hidden_alpha = true;
    let (out_keep, _) = optimize_png_bytes(&input, &cfg_keep).expect("keep");
    let chunks_keep = parse_and_validate_chunks(&out_keep).expect("chunks keep");
    assert!(chunks_keep.chunks.iter().any(|c| &c.chunk_type == b"tEXt"));
    let (_, _, _, dec_keep) = decode_png_pixels(&out_keep);
    assert_eq!(&dec_keep[0..4], &[0, 0, 0, 0]);

    // keep_metadata = false, clear_hidden_alpha = false
    let mut cfg_strip = OptimizeConfig::from_preset(Preset::Lossless);
    cfg_strip.skip_if_larger = false;
    cfg_strip.keep_metadata = false;
    cfg_strip.clear_hidden_alpha = false;
    let (out_strip, _) = optimize_png_bytes(&input, &cfg_strip).expect("strip");
    let chunks_strip = parse_and_validate_chunks(&out_strip).expect("chunks strip");
    assert!(!chunks_strip.chunks.iter().any(|c| &c.chunk_type == b"tEXt"));
    let (_, _, _, dec_strip) = decode_png_pixels(&out_strip);
    assert_eq!(&dec_strip[0..4], &[120, 45, 200, 0]);
}

#[test]
fn optimize_png_bytes_skip_if_larger_returns_original() {
    // A 1x1 PNG encoded with high compression is hard to shrink further when metadata is kept.
    let mut buf = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut buf, 1, 1);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::High);
        let mut writer = encoder.write_header().expect("header");
        writer.write_image_data(&[42]).expect("data");
    }

    let mut cfg = OptimizeConfig::from_preset(Preset::Lossless);
    cfg.compression_level = 1;
    cfg.skip_if_larger = true;
    let (out, report) = optimize_png_bytes(&buf, &cfg).expect("skip_if_larger");
    assert!(report.skipped_larger);
    assert_eq!(out, buf);
    assert_eq!(report.output_bytes, buf.len());
    assert_eq!(report.original_bytes, buf.len());
}

#[test]
fn optimize_raw_pixels_compacts_and_validates() {
    let w = 16;
    let h = 16;
    // All-opaque RGBA should compact to Rgb8.
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba.extend_from_slice(&[(x * 16) as u8, (y * 16) as u8, 90, 255]);
        }
    }

    let cfg = OptimizeConfig::from_preset(Preset::Lossless);
    let mut saw_progress = false;
    let (out, report) = optimize_raw_pixels_with_progress(
        &rgba,
        w,
        h,
        PixelLayout::Rgba8,
        &cfg,
        |done, total| {
            if done == total && total == h {
                saw_progress = true;
            }
        },
    )
    .expect("raw optimize should succeed");

    assert!(saw_progress);
    assert_eq!(report.original_bytes, rgba.len());
    assert_eq!(report.output_bytes, out.len());
    assert!(!report.skipped_larger);
    assert_eq!(report.input_layout, PixelLayout::Rgba8);
    assert_eq!(report.output_layout, PixelLayout::Rgb8);

    let (dw, dh, ct, _) = decode_png_pixels(&out);
    assert_eq!((dw, dh), (w, h));
    assert_eq!(ct, png::ColorType::Rgb);

    // Wrong buffer size -> InvalidInputBuffer
    let err = optimize_raw_pixels(&rgba[..10], w, h, PixelLayout::Rgba8, &cfg).unwrap_err();
    assert!(matches!(err, Error::InvalidInputBuffer { .. }));

    // Zero dimensions -> error
    assert!(optimize_raw_pixels(&[], 0, 1, PixelLayout::Gray8, &cfg).is_err());

    // Exceed max_dimensions -> DimensionsExceeded
    let mut small_dim_cfg = cfg.clone();
    small_dim_cfg.max_dimensions = (8, 8);
    let err =
        optimize_raw_pixels(&rgba, w, h, PixelLayout::Rgba8, &small_dim_cfg).unwrap_err();
    assert!(matches!(err, Error::DimensionsExceeded { .. }));

    // Exceed max_decoded_bytes -> MemoryLimitExceeded
    let mut small_mem_cfg = cfg.clone();
    small_mem_cfg.max_decoded_bytes = 32;
    let err =
        optimize_raw_pixels(&rgba, w, h, PixelLayout::Rgba8, &small_mem_cfg).unwrap_err();
    assert!(matches!(err, Error::MemoryLimitExceeded { .. }));

    // Invalid config -> InvalidConfig
    let mut bad_cfg = cfg;
    bad_cfg.quality = 101;
    let err = optimize_raw_pixels(&rgba, w, h, PixelLayout::Rgba8, &bad_cfg).unwrap_err();
    assert!(matches!(err, Error::InvalidConfig(_)));
}
