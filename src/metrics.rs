//! Objective and perceptual image quality metrics (PSNR, MSE, MAE, bias, SSIM, Oklab ΔE).

use std::collections::HashSet;

use crate::color::{oklab_delta_e, rgb_to_luma};
use crate::config::PixelLayout;

/// Comprehensive error and perceptual quality metrics between two identically-sized buffers.
#[derive(Debug, Clone)]
pub struct QualityMetrics {
    pub psnr_db: f64,
    pub mse: f64,
    pub mae: f64,
    pub max_abs_err: u8,
    pub min_signed_err: i16,
    pub max_signed_err: i16,
    pub mean_signed_bias: f64,
    pub ssim: f64,
    pub mean_oklab_de: f64,
    pub p99_oklab_de: f64,
    pub unique_colors_orig: usize,
    pub unique_colors_opt: usize,
}

fn extract_luma(pixels: &[u8], layout: PixelLayout) -> Vec<f64> {
    match layout {
        PixelLayout::Gray8 => pixels.iter().map(|&v| v as f64).collect(),
        PixelLayout::GrayAlpha8 => pixels.chunks_exact(2).map(|p| p[0] as f64).collect(),
        PixelLayout::Rgb8 => pixels
            .chunks_exact(3)
            .map(|p| rgb_to_luma(p[0], p[1], p[2]) as f64)
            .collect(),
        PixelLayout::Rgba8 => pixels
            .chunks_exact(4)
            .map(|p| rgb_to_luma(p[0], p[1], p[2]) as f64)
            .collect(),
    }
}

fn compute_ssim_luma(y1: &[f64], y2: &[f64], width: u32, height: u32) -> f64 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return 1.0;
    }
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);

    let win = 8usize;
    if w < win || h < win {
        // Whole-image fallback for tiny dimensions
        let n = (w * h) as f64;
        let mu1 = y1.iter().sum::<f64>() / n;
        let mu2 = y2.iter().sum::<f64>() / n;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s12 = 0.0;
        for (&a, &b) in y1.iter().zip(y2.iter()) {
            let da = a - mu1;
            let db = b - mu2;
            s1 += da * da;
            s2 += db * db;
            s12 += da * db;
        }
        let denom = (n - 1.0).max(1.0);
        s1 /= denom;
        s2 /= denom;
        s12 /= denom;
        return ((2.0 * mu1 * mu2 + C1) * (2.0 * s12 + C2))
            / ((mu1 * mu1 + mu2 * mu2 + C1) * (s1 + s2 + C2));
    }

    let mut ssim_sum = 0.0;
    let mut windows = 0u64;
    let stride = 4usize;

    let mut y_positions: Vec<usize> = (0..=(h - win)).step_by(stride).collect();
    if y_positions.last().copied() != Some(h - win) {
        y_positions.push(h - win);
    }
    let mut x_positions: Vec<usize> = (0..=(w - win)).step_by(stride).collect();
    if x_positions.last().copied() != Some(w - win) {
        x_positions.push(w - win);
    }

    for &y in &y_positions {
        for &x in &x_positions {
            let mut sum1 = 0.0;
            let mut sum2 = 0.0;
            for dy in 0..win {
                let row = (y + dy) * w + x;
                for dx in 0..win {
                    sum1 += y1[row + dx];
                    sum2 += y2[row + dx];
                }
            }
            let n = (win * win) as f64;
            let mu1 = sum1 / n;
            let mu2 = sum2 / n;
            let mut var1 = 0.0;
            let mut var2 = 0.0;
            let mut cov = 0.0;
            for dy in 0..win {
                let row = (y + dy) * w + x;
                for dx in 0..win {
                    let d1 = y1[row + dx] - mu1;
                    let d2 = y2[row + dx] - mu2;
                    var1 += d1 * d1;
                    var2 += d2 * d2;
                    cov += d1 * d2;
                }
            }
            let denom = n - 1.0;
            var1 /= denom;
            var2 /= denom;
            cov /= denom;

            let val = ((2.0 * mu1 * mu2 + C1) * (2.0 * cov + C2))
                / ((mu1 * mu1 + mu2 * mu2 + C1) * (var1 + var2 + C2));
            ssim_sum += val;
            windows += 1;
        }
    }

    if windows == 0 {
        1.0
    } else {
        ssim_sum / windows as f64
    }
}

fn count_unique_colors(pixels: &[u8], layout: PixelLayout) -> usize {
    let mut set: HashSet<u32> = HashSet::new();
    match layout {
        PixelLayout::Gray8 => {
            for &v in pixels {
                set.insert(v as u32);
            }
        }
        PixelLayout::GrayAlpha8 => {
            for p in pixels.chunks_exact(2) {
                set.insert(((p[0] as u32) << 8) | p[1] as u32);
            }
        }
        PixelLayout::Rgb8 => {
            for p in pixels.chunks_exact(3) {
                set.insert(((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32);
            }
        }
        PixelLayout::Rgba8 => {
            for p in pixels.chunks_exact(4) {
                set.insert(u32::from_be_bytes([p[0], p[1], p[2], p[3]]));
            }
        }
    }
    set.len()
}

/// Compute comprehensive distortion and perceptual quality metrics.
///
/// Note: `psnr_db`, `mse`, `mae`, and signed error fields cover all channels (including alpha),
/// while `ssim`, `mean_oklab_de`, and `p99_oklab_de` evaluate color/luminance channels only.
pub fn compute_metrics(
    orig: &[u8],
    opt: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
) -> QualityMetrics {
    assert_eq!(orig.len(), opt.len(), "buffer lengths must match");
    let ch = layout.channels();
    let expected_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(ch))
        .expect("image dimensions overflow usize");
    assert_eq!(
        orig.len(),
        expected_len,
        "buffer size must match width * height * channels"
    );

    let mut sq_sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut signed_sum = 0i64;
    let mut max_abs = 0u8;
    let mut min_signed = if orig.is_empty() { 0i16 } else { i16::MAX };
    let mut max_signed = if orig.is_empty() { 0i16 } else { i16::MIN };

    for (&a, &b) in orig.iter().zip(opt.iter()) {
        let diff = b as i16 - a as i16;
        let ad = diff.unsigned_abs() as u8;
        if ad > max_abs {
            max_abs = ad;
        }
        if diff < min_signed {
            min_signed = diff;
        }
        if diff > max_signed {
            max_signed = diff;
        }
        signed_sum += diff as i64;
        abs_sum += ad as f64;
        sq_sum += (diff as f64) * (diff as f64);
    }

    let n = orig.len().max(1) as f64;
    let mse = sq_sum / n;
    let mae = abs_sum / n;
    let mean_signed_bias = signed_sum as f64 / n;
    let psnr_db = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    };

    let y1 = extract_luma(orig, layout);
    let y2 = extract_luma(opt, layout);
    let ssim = compute_ssim_luma(&y1, &y2, width, height);

    let pixel_count = (width as usize) * (height as usize);
    let mut des = Vec::with_capacity(pixel_count);
    let mut de_sum = 0.0f64;
    for i in 0..pixel_count {
        let (rgb1, rgb2) = match layout {
            PixelLayout::Gray8 => ([orig[i]; 3], [opt[i]; 3]),
            PixelLayout::GrayAlpha8 => ([orig[i * 2]; 3], [opt[i * 2]; 3]),
            PixelLayout::Rgb8 => (
                [orig[i * 3], orig[i * 3 + 1], orig[i * 3 + 2]],
                [opt[i * 3], opt[i * 3 + 1], opt[i * 3 + 2]],
            ),
            PixelLayout::Rgba8 => (
                [orig[i * 4], orig[i * 4 + 1], orig[i * 4 + 2]],
                [opt[i * 4], opt[i * 4 + 1], opt[i * 4 + 2]],
            ),
        };
        let de = oklab_delta_e(rgb1, rgb2);
        de_sum += de as f64;
        des.push(de);
    }
    des.sort_by(|a, b| a.total_cmp(b));
    let mean_oklab_de = if pixel_count == 0 {
        0.0
    } else {
        de_sum / pixel_count as f64
    };
    let p99_oklab_de = if des.is_empty() {
        0.0
    } else {
        let idx = ((des.len() - 1) * 99) / 100;
        des[idx] as f64
    };

    QualityMetrics {
        psnr_db,
        mse,
        mae,
        max_abs_err: max_abs,
        min_signed_err: min_signed,
        max_signed_err: max_signed,
        mean_signed_bias,
        ssim,
        mean_oklab_de,
        p99_oklab_de,
        unique_colors_orig: count_unique_colors(orig, layout),
        unique_colors_opt: count_unique_colors(opt, layout),
    }
}
