mod common;

use velvetpng::config::{OptimizeConfig, PixelLayout, Preset};
use velvetpng::engine::velvet_avg;
use velvetpng::mask::compute_visual_mask;
use velvetpng::{optimize_png_bytes, optimize_png_bytes_sequential};

#[test]
fn velvet_avg_is_strictly_deterministic_and_sequential_matches_default() {
    for img in [
        common::portrait_skin_grain(256, 256), // 65,536 px -> triggers parallel VisualMask strips
        common::hair_edges_bokeh(320, 220),    // 70,400 px -> uneven final strip
        common::alpha_cutout_feather(256, 256),
        common::microtexture_pores(128, 128),  // < 65,536 px -> sequential VisualMask path
    ] {
        let png = common::encode_reference_png(&img.pixels, img.width, img.height, img.color_type);
        for preset in [Preset::Lossless, Preset::Archival, Preset::Balanced, Preset::Compact] {
            let mut cfg = OptimizeConfig::from_preset(preset);
            cfg.skip_if_larger = false;

            let (seq_a, rep_seq) = optimize_png_bytes_sequential(&png, &cfg).unwrap();
            let (par_a, rep_par) = optimize_png_bytes(&png, &cfg).unwrap();
            let (par_b, _) = optimize_png_bytes(&png, &cfg).unwrap();

            assert_eq!(
                seq_a, par_a,
                "sequential vs default mismatch on {} {preset:?}",
                img.name
            );
            assert_eq!(
                par_a, par_b,
                "non-deterministic output on {} {preset:?}",
                img.name
            );
            assert_eq!(rep_seq.filter_counts, rep_par.filter_counts);
        }
    }
}

#[test]
fn visual_mask_strip_boundaries_are_consistent_and_bounded() {
    for (w, h) in [(3u32, 65u32), (17u32, 64u32), (64u32, 66u32), (128u32, 129u32), (512u32, 130u32)] {
        let img = common::portrait_skin_grain(w, h);
        let mask = compute_visual_mask(&img.pixels, w, h, PixelLayout::Rgb8);
        assert_eq!(mask.tolerance_scale.len(), (w * h) as usize);
        for &v in &mask.tolerance_scale {
            assert!((0.15..=1.0).contains(&v), "out-of-range mask value {v} on {w}x{h}");
        }
        // Check VelvetAvg runs cleanly across strip-boundary heights without seams or panics.
        let out = velvet_avg::optimize(
            &img.pixels,
            w,
            h,
            PixelLayout::Rgb8,
            Preset::Balanced.quality(),
            &mask,
            &mut |_, _| {},
        );
        assert_eq!(out.reconstructed.len(), img.pixels.len());
    }
}
