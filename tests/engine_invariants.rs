mod common;

use velvetpng::codec::{clear_hidden_alpha_pixels, encode_png_from_filtered};
use velvetpng::config::{OptimizeConfig, PixelLayout, Preset};
use velvetpng::engine::{optimize_pixels_lossy, velvet_avg};
use velvetpng::filter::{PngFilter, unfilter_row};
use velvetpng::mask::compute_visual_mask;
use velvetpng::metrics::compute_metrics;
use velvetpng::optimize_raw_pixels_with_progress;

fn unfilter_all(filtered: &[u8], width: u32, height: u32, layout: PixelLayout) -> Vec<u8> {
    let bpp = layout.channels();
    let row_bytes = width as usize * bpp;
    let mut prev = vec![0u8; row_bytes];
    let mut row_out = vec![0u8; row_bytes];
    let mut recon = Vec::with_capacity(row_bytes * height as usize);
    for y in 0..height as usize {
        let start = y * (row_bytes + 1);
        let f = PngFilter::from_u8(filtered[start]).expect("valid filter byte");
        unfilter_row(f, &filtered[start + 1..start + 1 + row_bytes], &prev, bpp, &mut row_out);
        recon.extend_from_slice(&row_out);
        prev.copy_from_slice(&row_out);
    }
    recon
}

#[test]
fn velvet_avg_preserves_alpha_zero_and_roundtrips_filtered_stream() {
    let img = common::alpha_cutout_feather(128, 128);
    let mask = compute_visual_mask(&img.pixels, img.width, img.height, PixelLayout::Rgba8);

    let mut last_done = 0u32;
    let out = optimize_pixels_lossy(
        &img.pixels,
        img.width,
        img.height,
        PixelLayout::Rgba8,
        Preset::Balanced.quality(),
        &mask,
        &mut |done, total| {
            assert!(done >= last_done && done <= total);
            last_done = done;
        },
    );
    assert_eq!(last_done, img.height);
    assert_eq!(out.filter_counts.iter().sum::<u32>(), img.height);

    let unfilt = unfilter_all(&out.filtered, img.width, img.height, PixelLayout::Rgba8);
    assert_eq!(unfilt, out.reconstructed);

    for (o, r) in img.pixels.chunks_exact(4).zip(out.reconstructed.chunks_exact(4)) {
        if o[3] == 0 {
            assert_eq!(r[3], 0, "alpha==0 corrupted");
        }
        if o[3] == 255 {
            assert_eq!(r[3], 255, "opaque alpha==255 corrupted");
        }
    }
}

#[test]
fn velvet_avg_pins_opaque_pixels_bordering_transparent_cutouts() {
    // Test both cleared hidden RGB and non-zero garbage hidden RGB beside opaque cutout pixels.
    for clear_hidden in [true, false] {
        let (w, h) = (16usize, 16usize);
        let mut pixels = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                if x < 6 || y < 5 {
                    pixels[i..i + 4].copy_from_slice(&[240, 13, 199, 0]);
                } else {
                    pixels[i..i + 4].copy_from_slice(&[197, 143, 89, 255]);
                }
            }
        }
        if clear_hidden {
            clear_hidden_alpha_pixels(&mut pixels, PixelLayout::Rgba8);
        }
        let mask = compute_visual_mask(&pixels, w as u32, h as u32, PixelLayout::Rgba8);
        let out = optimize_pixels_lossy(
            &pixels,
            w as u32,
            h as u32,
            PixelLayout::Rgba8,
            100,
            &mask,
            &mut |_, _| {},
        );
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let a = pixels[i + 3];
                let left_zero = x > 0 && pixels[i - 1] == 0;
                let up_zero = y > 0 && pixels[i - w * 4 + 3] == 0;
                if a > 0 && (left_zero || up_zero) {
                    assert_eq!(
                        &out.reconstructed[i..i + 3],
                        &pixels[i..i + 3],
                        "boundary RGB corrupted at ({x},{y}) clear_hidden={clear_hidden}"
                    );
                }
            }
        }
    }
}

#[test]
fn velvet_avg_handles_gray_alpha_multi_row_and_degenerate_dimensions() {
    // Explicit multi-row GrayAlpha8 test exercising Average filter on both channels.
    let (gw, gh) = (32u32, 16u32);
    let mut ga = Vec::with_capacity((gw * gh * 2) as usize);
    for y in 0..gh {
        for x in 0..gw {
            let l = ((x * 7 + y * 5) % 256) as u8;
            let a = if x < 8 {
                0
            } else if x < 16 {
                ((x - 8) * 32) as u8
            } else {
                255
            };
            ga.extend_from_slice(&[l, a]);
        }
    }
    let ga_mask = compute_visual_mask(&ga, gw, gh, PixelLayout::GrayAlpha8);
    let ga_out = optimize_pixels_lossy(&ga, gw, gh, PixelLayout::GrayAlpha8, 80, &ga_mask, &mut |_, _| {});
    assert_eq!(unfilter_all(&ga_out.filtered, gw, gh, PixelLayout::GrayAlpha8), ga_out.reconstructed);
    assert_eq!(ga_out.filter_counts[PngFilter::Average.as_usize()], gh - 1);

    for img in [
        common::edge_1x1(),
        common::edge_1x64(),
        common::edge_64x1(),
        common::edge_17x13(),
    ] {
        let layout = match img.color_type {
            png::ColorType::Grayscale => PixelLayout::Gray8,
            png::ColorType::GrayscaleAlpha => PixelLayout::GrayAlpha8,
            png::ColorType::Rgb => PixelLayout::Rgb8,
            png::ColorType::Rgba => PixelLayout::Rgba8,
            _ => unreachable!(),
        };
        let mask = compute_visual_mask(&img.pixels, img.width, img.height, layout);
        let out = optimize_pixels_lossy(
            &img.pixels,
            img.width,
            img.height,
            layout,
            Preset::Balanced.quality(),
            &mask,
            &mut |_, _| {},
        );
        let unfilt = unfilter_all(&out.filtered, img.width, img.height, layout);
        assert_eq!(unfilt, out.reconstructed, "failed {}", img.name);
        if img.width == 1 {
            assert_eq!(out.reconstructed, img.pixels, "width==1 must be lossless");
        }
    }

    // `edge_1x64` must not balloon under Average with virtual a=0.
    let e1 = common::edge_1x64();
    let e1_layout = match e1.color_type {
        png::ColorType::Grayscale => PixelLayout::Gray8,
        png::ColorType::GrayscaleAlpha => PixelLayout::GrayAlpha8,
        png::ColorType::Rgb => PixelLayout::Rgb8,
        png::ColorType::Rgba => PixelLayout::Rgba8,
        _ => unreachable!(),
    };
    let e1_mask = compute_visual_mask(&e1.pixels, e1.width, e1.height, e1_layout);
    let base = common::encode_reference_png(&e1.pixels, e1.width, e1.height, e1.color_type);
    let out1 = optimize_pixels_lossy(&e1.pixels, e1.width, e1.height, e1_layout, 80, &e1_mask, &mut |_, _| {});
    let enc1 = encode_png_from_filtered(e1.width, e1.height, e1_layout, &out1.filtered, &[], &[], 6).unwrap();
    assert!(enc1.len() <= base.len() + 8, "edge_1x64 bloated: {} vs {}", enc1.len(), base.len());
}

#[test]
fn velvet_avg_keep_recon_false_matches_true_and_quality_sweep_is_smooth() {
    let img = common::portrait_skin_grain(64, 64);
    let mask = compute_visual_mask(&img.pixels, img.width, img.height, PixelLayout::Rgb8);

    // Public raw-pixel path (keep_recon = false) must match full-recon velvet_avg + encode.
    for q in [0u8, 1, 25, 50, 64, 65, 80, 100] {
        let full = velvet_avg::optimize(&img.pixels, 64, 64, PixelLayout::Rgb8, q, &mask, &mut |_, _| {});
        let full_png = encode_png_from_filtered(64, 64, PixelLayout::Rgb8, &full.filtered, &[], &[], 6).unwrap();
        let cfg = OptimizeConfig::with_quality(q);
        let (slim_png, rep) = optimize_raw_pixels_with_progress(
            &img.pixels,
            64,
            64,
            PixelLayout::Rgb8,
            &cfg,
            |_, _| {},
        )
        .unwrap();
        assert_eq!(slim_png, full_png, "keep_recon=false PNG mismatch at q={q}");
        assert_eq!(rep.filter_counts, full.filter_counts);
    }

    // Continuous parameter interpolation across q=64 -> q=65: no abrupt parameter step.
    let p64 = velvet_avg::VelvetAvgParams::from_quality(64);
    let p65 = velvet_avg::VelvetAvgParams::from_quality(65);
    assert!((p65.q_smooth - p64.q_smooth).abs() < 0.01);
    assert!((p65.q_edge - p64.q_edge).abs() < 0.01);
    assert!((p65.dz_smooth - p64.dz_smooth).abs() < 0.05);
    let o64 = velvet_avg::optimize(&img.pixels, 64, 64, PixelLayout::Rgb8, 64, &mask, &mut |_, _| {});
    let o65 = velvet_avg::optimize(&img.pixels, 64, 64, PixelLayout::Rgb8, 65, &mask, &mut |_, _| {});
    let m64 = compute_metrics(&img.pixels, &o64.reconstructed, 64, 64, PixelLayout::Rgb8);
    let m65 = compute_metrics(&img.pixels, &o65.reconstructed, 64, 64, PixelLayout::Rgb8);
    assert!(
        (m64.psnr_db - m65.psnr_db).abs() < 0.35,
        "PSNR jumped across q=64->65: {:.2} vs {:.2}",
        m64.psnr_db,
        m65.psnr_db
    );
    assert!(m64.max_abs_err <= 3 && m65.max_abs_err <= 3);

    // Full monotonicity of dither_amp across 1..=100.
    let mut prev_d = 0.0f32;
    for q in 1..=100u8 {
        let p = velvet_avg::VelvetAvgParams::from_quality(q);
        assert!(p.dither_amp >= prev_d - f32::EPSILON, "non-monotonic dither_amp at q={q}");
        prev_d = p.dither_amp;
    }
}

#[test]
fn velvet_avg_meets_isotropic_quality_and_solid_color_invariants() {
    let solid = common::solid_color(64, 64);
    let solid_mask = compute_visual_mask(&solid.pixels, solid.width, solid.height, PixelLayout::Rgb8);
    for preset in [Preset::Archival, Preset::Balanced, Preset::Compact] {
        let out = optimize_pixels_lossy(
            &solid.pixels,
            solid.width,
            solid.height,
            PixelLayout::Rgb8,
            preset.quality(),
            &solid_mask,
            &mut |_, _| {},
        );
        assert_eq!(out.reconstructed, solid.pixels, "solid_color drifted on {preset:?}");
    }

    let img = common::portrait_skin_grain(256, 256);
    let mask = compute_visual_mask(&img.pixels, img.width, img.height, PixelLayout::Rgb8);
    for (preset, min_psnr, max_err) in [
        (Preset::Archival, 49.0, 2u8),
        (Preset::Balanced, 45.5, 2u8),
        (Preset::Compact, 44.0, 3u8),
    ] {
        let out = optimize_pixels_lossy(
            &img.pixels,
            img.width,
            img.height,
            PixelLayout::Rgb8,
            preset.quality(),
            &mask,
            &mut |_, _| {},
        );
        let m = compute_metrics(&img.pixels, &out.reconstructed, 256, 256, PixelLayout::Rgb8);
        assert!(m.max_abs_err <= max_err, "{preset:?} max_abs_err={}", m.max_abs_err);
        assert!(m.psnr_db >= min_psnr, "{preset:?} PSNR={:.2}", m.psnr_db);
        assert_eq!(out.filter_counts[PngFilter::Sub.as_usize()], 1);
        assert_eq!(out.filter_counts[PngFilter::Average.as_usize()], img.height - 1);
        assert_eq!(out.filter_counts[PngFilter::Paeth.as_usize()], 0);
    }
}
