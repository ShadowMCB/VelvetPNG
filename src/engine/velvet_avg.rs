//! Isotropic Mask-Adaptive `Average`-DPCM (`VelvetAvg`).
//!
//! - Uses PNG `Average` (`(left + up) >> 1`) on every scanline `y >= 1` (`Sub` on row `0`,
//!   column `x == 0` pinned lossless so flat fills remain bit-exact). Equal `0.5` horizontal
//!   and `0.5` vertical error damping avoids directional column-locking streaks.
//! - Falls back directly to lossless adaptive filtering when `width == 1` (since every pixel
//!   has `x == 0`, `Average` with virtual `a = 0` would inflate residuals without changing pixels).
//! - Modulates quantization step `q` and deadzone `dz` continuously from [`VisualMask`], keeping
//!   edges, eyelashes, hair strands, pores, specular catchlights, and alpha boundaries crisp.
//! - Applies monotonic monochrome Interleaved Gradient Noise (IGN) threshold modulation in smooth
//!   regions to dissolve faint deadzone contour rings into fine neutral grain.
//! - Uses strictly symmetric zero-centered deadzone quantization (`|o - pred + noise| <= dz -> 0`)
//!   with no global bias offset, so `Sub` row `0` and all slopes stay symmetric.
//! - Pins `alpha == 0`, `alpha == 255`, RGB under `alpha == 0`, and opaque RGB pixels directly
//!   adjacent (`left` or `up`) to `alpha == 0` so transparent cutout borders never quantize
//!   against zeroed or hidden neighbor RGB values.

use crate::config::PixelLayout;
use crate::engine::{EngineOutput, compute_zero_residual_pct};
use crate::filter::PngFilter;
use crate::mask::VisualMask;

/// Continuous perceptual parameters mapped from `quality: 1..=100`.
#[derive(Debug, Clone, Copy)]
pub struct VelvetAvgParams {
    /// Quantization step in smooth areas (`mask == 1.0`).
    pub q_smooth: f32,
    /// Quantization step on sharp edges/microtextures (`mask == 0.15`).
    pub q_edge: f32,
    /// Zero-residual deadzone half-width in smooth areas (`mask == 1.0`).
    pub dz_smooth: f32,
    /// Zero-residual deadzone half-width on sharp edges/microtextures (`mask == 0.15`).
    pub dz_edge: f32,
    /// Monochrome IGN dither amplitude (in LSB) scaled by the smooth mask factor.
    pub dither_amp: f32,
}

#[derive(Clone, Copy)]
struct Knot {
    q: f32,
    q_smooth: f32,
    q_edge: f32,
    dz_smooth: f32,
    dz_edge: f32,
    dither_amp: f32,
}

const KNOTS: [Knot; 5] = [
    Knot {
        q: 1.0,
        q_smooth: 1.5,
        q_edge: 1.0,
        dz_smooth: 0.5,
        dz_edge: 0.0,
        dither_amp: 0.25,
    },
    // Archival (q = 25)
    Knot {
        q: 25.0,
        q_smooth: 3.0,
        q_edge: 1.0,
        dz_smooth: 1.5,
        dz_edge: 0.0,
        dither_amp: 0.50,
    },
    // Balanced (q = 50)
    Knot {
        q: 50.0,
        q_smooth: 4.0,
        q_edge: 2.0,
        dz_smooth: 2.5,
        dz_edge: 0.5,
        dither_amp: 0.65,
    },
    // Compact (q = 80)
    Knot {
        q: 80.0,
        q_smooth: 4.0,
        q_edge: 2.0,
        dz_smooth: 3.1,
        dz_edge: 1.0,
        dither_amp: 0.75,
    },
    // Maximum (q = 100)
    Knot {
        q: 100.0,
        q_smooth: 6.0,
        q_edge: 4.0,
        dz_smooth: 3.8,
        dz_edge: 2.0,
        dither_amp: 0.85,
    },
];

impl VelvetAvgParams {
    /// Piecewise-linearly interpolate continuous engine parameters from `quality` in `1..=100`.
    pub fn from_quality(quality: u8) -> Self {
        let q = quality.clamp(1, 100) as f32;
        let mut lo = KNOTS[0];
        let mut hi = KNOTS[KNOTS.len() - 1];
        for pair in KNOTS.windows(2) {
            if q <= pair[1].q {
                lo = pair[0];
                hi = pair[1];
                break;
            }
        }
        let t = if (hi.q - lo.q).abs() < f32::EPSILON {
            0.0
        } else {
            ((q - lo.q) / (hi.q - lo.q)).clamp(0.0, 1.0)
        };
        let lerp = |a: f32, b: f32| a + (b - a) * t;
        Self {
            q_smooth: lerp(lo.q_smooth, hi.q_smooth),
            q_edge: lerp(lo.q_edge, hi.q_edge),
            dz_smooth: lerp(lo.dz_smooth, hi.dz_smooth),
            dz_edge: lerp(lo.dz_edge, hi.dz_edge),
            dither_amp: lerp(lo.dither_amp, hi.dither_amp),
        }
    }
}

/// Deterministic monochrome Interleaved Gradient Noise centered in `[-0.5, 0.5]`.
#[inline]
fn interleaved_gradient_noise(x: usize, y: usize) -> f32 {
    let v = 52.982_918 * (0.067_110_56 * x as f32 + 0.005_837_15 * y as f32).fract();
    v.fract() - 0.5
}

/// Quantize a signed residual with a symmetric deadzone around `0`.
///
/// Values with `|x| <= dz` snap strictly to `0`. Larger values snap continuously to the
/// nearest non-zero multiple of `step.max(1.0)` (no discontinuous step-mode switch across
/// `quality = 1..=100`).
#[inline]
fn quantize_deadzone(x: f32, step: f32, dz: f32) -> i32 {
    let ax = x.abs();
    if ax <= dz {
        return 0;
    }
    let eff_step = step.max(1.0);
    let k = (ax / eff_step).round().max(1.0);
    let mag = (k * eff_step).round() as i32;
    if x < 0.0 { -mag } else { mag }
}

fn validate_inputs(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    mask: &VisualMask,
) {
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w.checked_mul(h).expect("image dimensions overflow usize");
    let expected_pixels = pixel_count
        .checked_mul(layout.channels())
        .expect("pixel buffer size overflow usize");
    assert_eq!(
        pixels.len(),
        expected_pixels,
        "pixel buffer length must match width * height * channels"
    );
    assert_eq!(
        (mask.width, mask.height),
        (width, height),
        "visual mask dimensions must match image dimensions"
    );
    assert_eq!(
        mask.tolerance_scale.len(),
        pixel_count,
        "visual mask length must match width * height"
    );
}

/// Optimize an 8-bit pixel buffer using isotropic mask-adaptive `Average`-DPCM.
///
/// When `quality == 0` or `width <= 1`, performs bit-exact lossless adaptive filtering.
pub fn optimize(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    quality: u8,
    mask: &VisualMask,
    progress: &mut dyn FnMut(u32, u32),
) -> EngineOutput {
    optimize_internal(pixels, width, height, layout, quality, mask, true, progress)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_internal(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    quality: u8,
    mask: &VisualMask,
    keep_recon: bool,
    progress: &mut dyn FnMut(u32, u32),
) -> EngineOutput {
    validate_inputs(pixels, width, height, layout, mask);
    let w = width as usize;
    let h = height as usize;
    let bpp = layout.channels();
    let row_bytes = w
        .checked_mul(bpp)
        .expect("row byte size overflow usize");

    // When `width <= 1`, every pixel has `x == 0` (pinned exact lossless), so delegate to
    // lossless adaptive filtering (`Up` on `y >= 1`) instead of `Average` with virtual `a = 0`.
    if quality == 0 || w <= 1 {
        let (filtered, filter_counts) =
            crate::filter::encode_lossless_filtered(pixels, width, height, layout);
        let zero_residual_pct = compute_zero_residual_pct(&filtered, row_bytes, h);
        progress(height, height);
        return EngineOutput {
            reconstructed: if keep_recon {
                pixels.to_vec()
            } else {
                Vec::new()
            },
            filtered,
            filter_counts,
            zero_residual_pct,
        };
    }

    let params = VelvetAvgParams::from_quality(quality);
    let has_alpha = layout.has_alpha();
    let alpha_ch = bpp - 1;

    let recon_len = h
        .checked_mul(row_bytes)
        .expect("reconstruction buffer size overflow usize");
    let mut recon = if keep_recon {
        vec![0u8; recon_len]
    } else {
        Vec::new()
    };
    let mut prev_row_buf = vec![0u8; row_bytes];
    let mut curr_row_buf = vec![0u8; row_bytes];
    let filtered_cap = row_bytes
        .checked_add(1)
        .and_then(|s| s.checked_mul(h))
        .expect("filtered stream size overflow usize");
    let mut filtered = Vec::with_capacity(filtered_cap);
    let mut filter_counts = [0u32; 5];

    for y in 0..h {
        let filter = if y == 0 {
            PngFilter::Sub
        } else {
            PngFilter::Average
        };
        filtered.push(filter as u8);
        filter_counts[filter.as_usize()] += 1;

        let orig_row = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let orig_prev = if y > 0 {
            Some(&pixels[(y - 1) * row_bytes..y * row_bytes])
        } else {
            None
        };
        let prev_row: &[u8] = if keep_recon && y > 0 {
            &recon[(y - 1) * row_bytes..y * row_bytes]
        } else {
            &prev_row_buf
        };

        for x in 0..w {
            let m = mask.at(x, y);
            let t = ((m - 0.15) / 0.85).clamp(0.0, 1.0);
            let ts = t * t * (3.0 - 2.0 * t);
            let q = params.q_edge + (params.q_smooth - params.q_edge) * ts;
            let dz = params.dz_edge + (params.dz_smooth - params.dz_edge) * ts;
            let noise = if params.dither_amp > 0.0 {
                interleaved_gradient_noise(x, y) * params.dither_amp * ts
            } else {
                0.0
            };
            let base = x * bpp;
            let transparent = has_alpha && orig_row[base + alpha_ch] == 0;
            let borders_transparent = has_alpha
                && !transparent
                && ((x > 0 && orig_row[base - bpp + alpha_ch] == 0)
                    || orig_prev.is_some_and(|op| op[base + alpha_ch] == 0));

            for ch in 0..bpp {
                let idx = base + ch;
                let o = orig_row[idx] as i32;
                let pred = if y == 0 {
                    if x > 0 {
                        curr_row_buf[idx - bpp] as i32
                    } else {
                        0
                    }
                } else {
                    let a = if x > 0 {
                        curr_row_buf[idx - bpp] as i32
                    } else {
                        0
                    };
                    let b = prev_row[idx] as i32;
                    (a + b) >> 1
                };

                let is_alpha = has_alpha && ch == alpha_ch;
                // Keep col 0 lossless (avoids propagating `a = 0` error across flat fills),
                // pin transparent pixels, and pin opaque RGB directly beside `alpha == 0`
                // so cutout edges never quantize against zeroed/hidden neighbor RGB.
                let r_raw = if x == 0 || transparent {
                    o - pred
                } else if is_alpha {
                    if o == 0 || o == 255 {
                        o - pred
                    } else {
                        let aq = q.min(2.0);
                        let adz = dz.min(0.5);
                        quantize_deadzone((o - pred) as f32 + noise * 0.5, aq, adz)
                    }
                } else if borders_transparent {
                    o - pred
                } else {
                    quantize_deadzone((o - pred) as f32 + noise, q, dz)
                };

                let rec = if is_alpha && o != 0 && o != 255 {
                    (pred + r_raw).clamp(1, 254) as u8
                } else {
                    (pred + r_raw).clamp(0, 255) as u8
                };
                curr_row_buf[idx] = rec;
                filtered.push(rec.wrapping_sub(pred as u8));
            }
        }

        if keep_recon {
            recon[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(&curr_row_buf);
        } else {
            std::mem::swap(&mut prev_row_buf, &mut curr_row_buf);
        }
        progress((y + 1) as u32, height);
    }

    let zero_residual_pct = compute_zero_residual_pct(&filtered, row_bytes, h);
    EngineOutput {
        reconstructed: recon,
        filtered,
        filter_counts,
        zero_residual_pct,
    }
}
