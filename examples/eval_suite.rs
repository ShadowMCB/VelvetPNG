//! Full end-to-end evaluation suite for VelvetPNG across all 4 presets and all 10 corpus archetypes.
//!
//! Prints the complete metric table and emits 200% zoomed side-by-side crops and 16x amplified
//! difference maps for every lossy preset on the key portrait/microtexture/bokeh archetypes.

#[path = "../tests/common/mod.rs"]
mod common;

use std::path::Path;

use velvetpng::codec::{clear_hidden_alpha_pixels, decode_png};
use velvetpng::metrics::compute_metrics;
use velvetpng::{OptimizeConfig, PixelLayout, Preset, optimize_png_bytes};

fn layout_of(ct: png::ColorType) -> PixelLayout {
    match ct {
        png::ColorType::Grayscale => PixelLayout::Gray8,
        png::ColorType::GrayscaleAlpha => PixelLayout::GrayAlpha8,
        png::ColorType::Rgb => PixelLayout::Rgb8,
        png::ColorType::Rgba => PixelLayout::Rgba8,
        _ => unreachable!(),
    }
}

fn expand_to_layout(pixels: &[u8], from: PixelLayout, to: PixelLayout) -> Vec<u8> {
    if from == to {
        return pixels.to_vec();
    }
    match (from, to) {
        (PixelLayout::Gray8, PixelLayout::Rgb8) => {
            let mut out = Vec::with_capacity(pixels.len() * 3);
            for &g in pixels {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        (PixelLayout::Gray8, PixelLayout::Rgba8) => {
            let mut out = Vec::with_capacity(pixels.len() * 4);
            for &g in pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        (PixelLayout::GrayAlpha8, PixelLayout::Rgba8) => {
            let mut out = Vec::with_capacity(pixels.len() * 2);
            for p in pixels.chunks_exact(2) {
                out.extend_from_slice(&[p[0], p[0], p[0], p[1]]);
            }
            out
        }
        (PixelLayout::Rgb8, PixelLayout::Rgba8) => {
            let mut out = Vec::with_capacity((pixels.len() / 3) * 4);
            for p in pixels.chunks_exact(3) {
                out.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
            out
        }
        (PixelLayout::Gray8, PixelLayout::GrayAlpha8) => {
            let mut out = Vec::with_capacity(pixels.len() * 2);
            for &g in pixels {
                out.extend_from_slice(&[g, 255]);
            }
            out
        }
        _ => pixels.to_vec(),
    }
}

fn main() {
    let corpus = common::full_corpus();
    let presets = [
        ("Lossless", Preset::Lossless),
        ("Archival", Preset::Archival),
        ("Balanced", Preset::Balanced),
        ("Compact", Preset::Compact),
    ];
    let out_dir = Path::new("eval_artifacts/final_presets");

    println!(
        "{:<21} {:<8} {:>7} {:>7} {:>7} {:>7} {:>7} {:>6} {:>6} {:>4} {:>8} {:>7} {:>7} {:>7} {:>7} {:>6}",
        "Image",
        "Preset",
        "OrigB",
        "OutB",
        "Saved%",
        "Time_ms",
        "UniqC",
        "PSNR",
        "MSE",
        "MaxE",
        "Min/Max",
        "Bias",
        "MAE",
        "SSIM",
        "OkΔE_m",
        "Zero%"
    );
    println!("{}", "-".repeat(142));

    for img in &corpus {
        let orig_layout = layout_of(img.color_type);
        let base_png =
            common::encode_reference_png(&img.pixels, img.width, img.height, img.color_type);
        let mut ref_pixels = img.pixels.clone();
        clear_hidden_alpha_pixels(&mut ref_pixels, orig_layout);

        for (pname, preset) in presets {
            let mut cfg = OptimizeConfig::from_preset(preset);
            cfg.skip_if_larger = false;
            let (opt_png, report) = optimize_png_bytes(&base_png, &cfg).expect("optimize");
            let decoded = decode_png(&opt_png, &OptimizeConfig::default()).expect("decode");
            let opt_expanded = expand_to_layout(&decoded.pixels, decoded.layout, orig_layout);

            // Lossless preserves hidden RGB under alpha == 0 by default; compare against raw pixels.
            let cmp_ref = if preset == Preset::Lossless {
                &img.pixels
            } else {
                &ref_pixels
            };
            let m = compute_metrics(cmp_ref, &opt_expanded, img.width, img.height, orig_layout);
            let saved = (1.0 - (opt_png.len() as f64 / base_png.len() as f64)) * 100.0;
            let psnr_str = if m.psnr_db.is_infinite() {
                "inf".to_string()
            } else {
                format!("{:.2}", m.psnr_db)
            };
            let minmax = format!("{:+}/{:+}", m.min_signed_err, m.max_signed_err);

            println!(
                "{:<21} {:<8} {:>7} {:>7} {:>6.1}% {:>7.2} {:>7} {:>6} {:>6.2} {:>4} {:>8} {:>+7.3} {:>7.3} {:>7.4} {:>7.4} {:>5.1}%",
                img.name,
                pname,
                base_png.len(),
                opt_png.len(),
                saved,
                report.elapsed_ms,
                m.unique_colors_opt,
                psnr_str,
                m.mse,
                m.max_abs_err,
                minmax,
                m.mean_signed_bias,
                m.mae,
                m.ssim,
                m.mean_oklab_de,
                report.zero_residual_pct
            );

            // Emit 200% zoomed side-by-side crops + 16x diff maps for every lossy preset
            if orig_layout == PixelLayout::Rgb8
                && preset != Preset::Lossless
                && matches!(
                    img.name,
                    "portrait_skin_grain" | "hair_edges_bokeh" | "microtexture_pores"
                )
            {
                let stem = format!("{}_{}", img.name, pname.to_lowercase());
                common::write_visual_inspection_artifacts(
                    out_dir,
                    &stem,
                    &ref_pixels,
                    &opt_expanded,
                    img.width,
                    img.height,
                    96,
                    72,
                    96,
                    96,
                );
            }
        }
        println!();
    }
}
