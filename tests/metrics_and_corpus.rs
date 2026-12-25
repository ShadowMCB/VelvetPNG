mod common;

use velvetpng::color::{oklab_delta_e, srgb_to_oklab};
use velvetpng::config::PixelLayout;
use velvetpng::metrics::compute_metrics;

#[test]
fn oklab_invariants_for_black_white_and_gray() {
    let black = srgb_to_oklab(0, 0, 0);
    assert!(black[0].abs() < 1e-5);
    assert!(black[1].abs() < 1e-5);
    assert!(black[2].abs() < 1e-5);

    let white = srgb_to_oklab(255, 255, 255);
    assert!((white[0] - 1.0).abs() < 1e-3, "white L={}", white[0]);
    assert!(white[1].abs() < 1e-3, "white a={}", white[1]);
    assert!(white[2].abs() < 1e-3, "white b={}", white[2]);

    let gray = srgb_to_oklab(128, 128, 128);
    assert!(gray[0] > 0.5 && gray[0] < 0.7);
    assert!(gray[1].abs() < 1e-3);
    assert!(gray[2].abs() < 1e-3);

    assert_eq!(oklab_delta_e([120, 90, 80], [120, 90, 80]), 0.0);
    // Larger perceptual change produces larger delta E
    let d_small = oklab_delta_e([200, 150, 120], [202, 151, 121]);
    let d_chroma = oklab_delta_e([200, 150, 120], [200, 165, 105]);
    assert!(d_chroma > d_small * 2.0);
}

#[test]
fn metrics_identical_images_are_exact() {
    let img = common::portrait_skin_grain(64, 64);
    let m = compute_metrics(&img.pixels, &img.pixels, 64, 64, PixelLayout::Rgb8);
    assert!(m.psnr_db.is_infinite());
    assert_eq!(m.mse, 0.0);
    assert_eq!(m.mae, 0.0);
    assert_eq!(m.max_abs_err, 0);
    assert_eq!(m.min_signed_err, 0);
    assert_eq!(m.max_signed_err, 0);
    assert_eq!(m.mean_signed_bias, 0.0);
    assert!((m.ssim - 1.0).abs() < 1e-6);
    assert_eq!(m.mean_oklab_de, 0.0);
    assert_eq!(m.unique_colors_orig, m.unique_colors_opt);
    assert!(m.unique_colors_orig > 1000);
}

#[test]
fn metrics_known_perturbation_matches_exact_formulas() {
    let orig = vec![100u8; 32 * 32 * 3];
    let mut opt = orig.clone();
    // Alternate +2 and -2 -> MSE = 4.0, MAE = 2.0, mean_signed_bias = 0.0, PSNR = 10*log10(255^2 / 4)
    for (i, px) in opt.iter_mut().enumerate() {
        *px = if i % 2 == 0 { 102 } else { 98 };
    }
    let m = compute_metrics(&orig, &opt, 32, 32, PixelLayout::Rgb8);
    assert!((m.mse - 4.0).abs() < 1e-9);
    assert!((m.mae - 2.0).abs() < 1e-9);
    assert_eq!(m.max_abs_err, 2);
    assert_eq!(m.min_signed_err, -2);
    assert_eq!(m.max_signed_err, 2);
    assert!(m.mean_signed_bias.abs() < 1e-9);
    let expected_psnr = 10.0 * (255.0_f64 * 255.0 / 4.0).log10();
    assert!((m.psnr_db - expected_psnr).abs() < 1e-6);
}

#[test]
fn corpus_generators_are_deterministic_and_cover_edge_dimensions() {
    let a = common::portrait_skin_grain(64, 64);
    let b = common::portrait_skin_grain(64, 64);
    assert_eq!(a.pixels, b.pixels);

    let corpus = common::full_corpus();
    assert_eq!(corpus.len(), 10);
    for img in &corpus {
        let ch = match img.color_type {
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            _ => unreachable!(),
        };
        assert_eq!(img.pixels.len(), (img.width * img.height) as usize * ch);
    }
}
