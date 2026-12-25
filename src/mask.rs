//! Spatial and microtexture visual masking field.
//!
//! Assigns each pixel a normalized tolerance scale in `[0.15, 1.0]`:
//! - Low values (~0.15–0.35) on sharp edges, fine hair strands, eyelashes, pores,
//!   specular catchlights, and crisp alpha cutout edges so fine structure stays crisp.
//! - High values (~0.80–1.0) on smooth bokeh and gentle tonal gradients where
//!   imperceptible residual shaping yields large DEFLATE gains.
//!
//! Computes Pass 1 (`detail`) in bounded horizontal strips (`STRIP_ROWS = 64`) with
//! reusable per-worker row scratch buffers, eliminating both full-image intermediate
//! `f32` feature planes and the full-image `detail` buffer while staying bit-identical.

use crate::color::rgb_to_luma;
use crate::config::PixelLayout;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Number of output rows dilated per strip (bounds temporary `detail` buffer to `(STRIP_ROWS + 2) * w * 4` bytes).
const STRIP_ROWS: usize = 64;

#[cfg(feature = "parallel")]
const MIN_PARALLEL_PIXELS: usize = 65_536;

/// Per-pixel visual masking tolerance scale in `[0.15, 1.0]`.
#[derive(Debug, Clone)]
pub struct VisualMask {
    pub width: u32,
    pub height: u32,
    pub tolerance_scale: Vec<f32>,
}

impl VisualMask {
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.tolerance_scale[y * self.width as usize + x]
    }
}

struct RowFeatures {
    l_top: Vec<f32>,
    l_mid: Vec<f32>,
    l_bot: Vec<f32>,
    rg_top: Vec<f32>,
    rg_mid: Vec<f32>,
    rg_bot: Vec<f32>,
    by_top: Vec<f32>,
    by_mid: Vec<f32>,
    by_bot: Vec<f32>,
    a_top: Vec<f32>,
    a_mid: Vec<f32>,
    a_bot: Vec<f32>,
}

impl RowFeatures {
    fn new(w: usize, layout: PixelLayout) -> Self {
        let cw = if layout.is_grayscale() { 0 } else { w };
        let aw = if layout.has_alpha() { w } else { 0 };
        Self {
            l_top: vec![0.0f32; w],
            l_mid: vec![0.0f32; w],
            l_bot: vec![0.0f32; w],
            rg_top: vec![0.0f32; cw],
            rg_mid: vec![0.0f32; cw],
            rg_bot: vec![0.0f32; cw],
            by_top: vec![0.0f32; cw],
            by_mid: vec![0.0f32; cw],
            by_bot: vec![0.0f32; cw],
            a_top: vec![0.0f32; aw],
            a_mid: vec![0.0f32; aw],
            a_bot: vec![0.0f32; aw],
        }
    }

    #[inline]
    fn rotate_up(&mut self) {
        std::mem::swap(&mut self.l_top, &mut self.l_mid);
        std::mem::swap(&mut self.l_mid, &mut self.l_bot);
        std::mem::swap(&mut self.rg_top, &mut self.rg_mid);
        std::mem::swap(&mut self.rg_mid, &mut self.rg_bot);
        std::mem::swap(&mut self.by_top, &mut self.by_mid);
        std::mem::swap(&mut self.by_mid, &mut self.by_bot);
        std::mem::swap(&mut self.a_top, &mut self.a_mid);
        std::mem::swap(&mut self.a_mid, &mut self.a_bot);
    }
}

struct RowScratch {
    features: RowFeatures,
    detail_strip: Vec<f32>,
}

impl RowScratch {
    fn new(w: usize, layout: PixelLayout, strip_rows: usize) -> Self {
        Self {
            features: RowFeatures::new(w, layout),
            // Stores `[y0 - 1 ..= y_end]` detail rows for 3x3 dilation over `y0..y_end`.
            detail_strip: vec![0.0f32; (strip_rows + 2) * w],
        }
    }
}

/// Compute the spatial/texture visual masking field from the input image.
///
/// # Panics
/// Panics if `width * height * layout.channels()` overflows `usize` or does not match `pixels.len()`.
pub fn compute_visual_mask(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
) -> VisualMask {
    compute_visual_mask_internal(pixels, width, height, layout, true)
}

/// Internal entry point allowing callers (such as batch workers) to disable Rayon fan-out.
pub(crate) fn compute_visual_mask_internal(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
    allow_parallel: bool,
) -> VisualMask {
    let w = width as usize;
    let h = height as usize;
    let n = w.checked_mul(h).expect("image dimensions overflow usize");
    let expected = n
        .checked_mul(layout.channels())
        .expect("pixel buffer size overflow usize");
    assert_eq!(
        pixels.len(),
        expected,
        "pixel buffer length must match width * height * channels"
    );

    if n == 0 {
        return VisualMask {
            width,
            height,
            tolerance_scale: Vec::new(),
        };
    }

    if w < 3 || h < 3 {
        return VisualMask {
            width,
            height,
            tolerance_scale: vec![0.75; n],
        };
    }

    let mut tolerance_scale = vec![1.0f32; n];
    let strip_elems = STRIP_ROWS * w;

    #[cfg(feature = "parallel")]
    if allow_parallel && n >= MIN_PARALLEL_PIXELS {
        tolerance_scale
            .par_chunks_mut(strip_elems)
            .enumerate()
            .for_each_init(
                || RowScratch::new(w, layout, STRIP_ROWS),
                |scratch, (strip_idx, out_strip)| {
                    let y_start = strip_idx * STRIP_ROWS;
                    let strip_h = out_strip.len() / w;
                    compute_strip(y_start, strip_h, w, h, pixels, layout, scratch, out_strip);
                },
            );
    } else {
        let mut scratch = RowScratch::new(w, layout, STRIP_ROWS);
        for (strip_idx, out_strip) in tolerance_scale.chunks_mut(strip_elems).enumerate() {
            let y_start = strip_idx * STRIP_ROWS;
            let strip_h = out_strip.len() / w;
            compute_strip(y_start, strip_h, w, h, pixels, layout, &mut scratch, out_strip);
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = allow_parallel;
        let mut scratch = RowScratch::new(w, layout, STRIP_ROWS);
        for (strip_idx, out_strip) in tolerance_scale.chunks_mut(strip_elems).enumerate() {
            let y_start = strip_idx * STRIP_ROWS;
            let strip_h = out_strip.len() / w;
            compute_strip(y_start, strip_h, w, h, pixels, layout, &mut scratch, out_strip);
        }
    }

    VisualMask {
        width,
        height,
        tolerance_scale,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_strip(
    y_start: usize,
    strip_h: usize,
    w: usize,
    h: usize,
    pixels: &[u8],
    layout: PixelLayout,
    scratch: &mut RowScratch,
    out_strip: &mut [f32],
) {
    let bpp = layout.channels();
    let row_bytes = w * bpp;
    let total_detail_rows = strip_h + 2;

    // Pass 1: compute detail for `[y_start - 1 ..= y_start + strip_h]` (clamped to `0..h`),
    // rolling the 3-row feature window so each source scanline is converted at most once.
    let f = &mut scratch.features;
    let mut prev_y: Option<usize> = None;
    for dy in 0..total_detail_rows {
        let y = (y_start + dy).saturating_sub(1).min(h - 1);
        let yp = (y + 1).min(h - 1);

        match prev_y {
            Some(py) if y == py => {
                // Clamped edge row repeated: `top`, `mid`, `bot` already hold the exact rows.
            }
            Some(py) if y == py + 1 => {
                f.rotate_up();
                let r_bot = &pixels[yp * row_bytes..(yp + 1) * row_bytes];
                fill_row_features(
                    r_bot,
                    w,
                    layout,
                    &mut f.l_bot,
                    &mut f.rg_bot,
                    &mut f.by_bot,
                    &mut f.a_bot,
                );
            }
            _ => {
                let ym = y.saturating_sub(1);
                let r_top = &pixels[ym * row_bytes..(ym + 1) * row_bytes];
                let r_mid = &pixels[y * row_bytes..(y + 1) * row_bytes];
                let r_bot = &pixels[yp * row_bytes..(yp + 1) * row_bytes];

                fill_row_features(
                    r_top,
                    w,
                    layout,
                    &mut f.l_top,
                    &mut f.rg_top,
                    &mut f.by_top,
                    &mut f.a_top,
                );
                fill_row_features(
                    r_mid,
                    w,
                    layout,
                    &mut f.l_mid,
                    &mut f.rg_mid,
                    &mut f.by_mid,
                    &mut f.a_mid,
                );
                fill_row_features(
                    r_bot,
                    w,
                    layout,
                    &mut f.l_bot,
                    &mut f.rg_bot,
                    &mut f.by_bot,
                    &mut f.a_bot,
                );
            }
        }
        prev_y = Some(y);

        let dst = &mut scratch.detail_strip[dy * w..(dy + 1) * w];
        compute_detail_from_features(w, layout, f, dst);
    }

    // Pass 2: 3x3 max dilation directly into `out_strip`.
    for row in 0..strip_h {
        let r_top = &scratch.detail_strip[row * w..(row + 1) * w];
        let r_mid = &scratch.detail_strip[(row + 1) * w..(row + 2) * w];
        let r_bot = &scratch.detail_strip[(row + 2) * w..(row + 3) * w];
        let out_row = &mut out_strip[row * w..(row + 1) * w];

        for (x, out) in out_row.iter_mut().enumerate() {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let center = r_mid[x];
            let local_max = center
                .max(r_top[xm])
                .max(r_top[x])
                .max(r_top[xp])
                .max(r_mid[xm])
                .max(r_mid[xp])
                .max(r_bot[xm])
                .max(r_bot[x])
                .max(r_bot[xp]);
            let effective = 0.65 * center + 0.35 * local_max;

            // Smooth S-curve mapping:
            // effective <= 5.0  -> 1.0 (smooth skin/bokeh)
            // effective ~= 24.0 -> ~0.58 (subtle microtexture)
            // effective >= 43.0 -> 0.15 (sharp edges, hair, eyelashes, catchlights, alpha cutouts)
            let t = ((effective - 5.0) / 38.0).clamp(0.0, 1.0);
            let smooth_t = t * t * (3.0 - 2.0 * t);
            *out = (1.0 - 0.85 * smooth_t).clamp(0.15, 1.0);
        }
    }
}

#[inline]
fn fill_row_features(
    row: &[u8],
    w: usize,
    layout: PixelLayout,
    luma: &mut [f32],
    c_rg: &mut [f32],
    c_by: &mut [f32],
    alpha: &mut [f32],
) {
    match layout {
        PixelLayout::Gray8 => {
            for x in 0..w {
                luma[x] = row[x] as f32;
            }
        }
        PixelLayout::GrayAlpha8 => {
            for x in 0..w {
                let idx = x * 2;
                let a = row[idx + 1];
                alpha[x] = a as f32;
                luma[x] = if a == 0 { 0.0 } else { row[idx] as f32 };
            }
        }
        PixelLayout::Rgb8 => {
            for x in 0..w {
                let idx = x * 3;
                let r = row[idx];
                let g = row[idx + 1];
                let b = row[idx + 2];
                luma[x] = rgb_to_luma(r, g, b);
                c_rg[x] = r as f32 - g as f32;
                c_by[x] = b as f32 - g as f32;
            }
        }
        PixelLayout::Rgba8 => {
            for x in 0..w {
                let idx = x * 4;
                let a = row[idx + 3];
                alpha[x] = a as f32;
                if a == 0 {
                    luma[x] = 0.0;
                    c_rg[x] = 0.0;
                    c_by[x] = 0.0;
                } else {
                    let r = row[idx];
                    let g = row[idx + 1];
                    let b = row[idx + 2];
                    luma[x] = rgb_to_luma(r, g, b);
                    c_rg[x] = r as f32 - g as f32;
                    c_by[x] = b as f32 - g as f32;
                }
            }
        }
    }
}

#[inline]
fn compute_detail_from_features(
    w: usize,
    layout: PixelLayout,
    s: &RowFeatures,
    out_row: &mut [f32],
) {
    let has_color = !layout.is_grayscale();
    let has_alpha = layout.has_alpha();

    for (x, out) in out_row.iter_mut().enumerate() {
        let xm = x.saturating_sub(1);
        let xp = (x + 1).min(w - 1);

        let tl = s.l_top[xm];
        let tc = s.l_top[x];
        let tr = s.l_top[xp];
        let ml = s.l_mid[xm];
        let mc = s.l_mid[x];
        let mr = s.l_mid[xp];
        let bl = s.l_bot[xm];
        let bc = s.l_bot[x];
        let br = s.l_bot[xp];

        let gx = (-tl + tr - 2.0 * ml + 2.0 * mr - bl + br) * 0.25;
        let gy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.25;
        let grad = (gx * gx + gy * gy).sqrt();

        // 4-neighbor discrete Laplacian (highlights fine pores, eyelashes, catchlights)
        let lap = (4.0 * mc - (tc + bc + ml + mr)).abs() * 0.5;

        // Chromatic edge energy (protects lips, iris rims, red/skin transitions)
        let chroma_grad = if has_color {
            let d_rg = (s.rg_mid[xp] - s.rg_mid[xm]).abs() + (s.rg_bot[x] - s.rg_top[x]).abs();
            let d_by = (s.by_mid[xp] - s.by_mid[xm]).abs() + (s.by_bot[x] - s.by_top[x]).abs();
            0.35 * (d_rg + d_by)
        } else {
            0.0
        };

        // Alpha edge energy (protects crisp and feathered alpha cutouts even on solid colors)
        let alpha_grad = if has_alpha {
            let da_x = (s.a_mid[xp] - s.a_mid[xm]).abs();
            let da_y = (s.a_bot[x] - s.a_top[x]).abs();
            0.5 * (da_x + da_y)
        } else {
            0.0
        };

        *out = grad.max(lap * 1.15).max(chroma_grad).max(alpha_grad);
    }
}
