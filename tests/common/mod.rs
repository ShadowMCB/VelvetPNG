//! Deterministic synthetic test corpus and visual inspection helpers for VelvetPNG.
#![allow(dead_code)]

use std::path::Path;

/// Simple deterministic xorshift64* PRNG for reproducible sensor grain and textures.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in [-1.0, 1.0].
    pub fn next_signed(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v * 2.0 - 1.0
    }

    /// Approximate zero-mean Gaussian via Irwin-Hall (sum of 4 uniforms), std ~ 1.0.
    pub fn next_gauss(&mut self) -> f64 {
        let s = self.next_signed() + self.next_signed() + self.next_signed() + self.next_signed();
        s * 0.866_025_4
    }
}

pub struct CorpusImage {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub color_type: png::ColorType,
    pub pixels: Vec<u8>,
}

fn clamp_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// 1. Warm portrait-like skin gradient with subtle lighting curvature, eye/catchlight region, and sensor grain.
pub fn portrait_skin_grain(width: u32, height: u32) -> CorpusImage {
    let mut rng = Rng::new(0x5EED_0001);
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    let wf = width as f64;
    let hf = height as f64;

    for y in 0..height {
        let ny = (y as f64) / hf;
        for x in 0..width {
            let nx = (x as f64) / wf;
            // Smooth 3D cheek/forehead shading dome
            let dx = (nx - 0.45) * 1.4;
            let dy = (ny - 0.42) * 1.3;
            let r2 = dx * dx + dy * dy;
            let shade = (-r2 * 1.35).exp();

            // Specular cheekbone highlight
            let sx = nx - 0.36;
            let sy = ny - 0.34;
            let spec = (-(sx * sx + sy * sy) * 32.0).exp() * 28.0;

            // Warm skin base (peachy midtone -> warm shadow)
            let mut r = 132.0 + 102.0 * shade + spec + 6.0 * (nx - 0.5);
            let mut g = 92.0 + 88.0 * shade + spec * 0.88 - 4.0 * (ny - 0.5);
            let mut b = 74.0 + 72.0 * shade + spec * 0.78;

            // Eye / sclera + iris + bright specular catchlight + eyelashes in upper-right quadrant
            let ex = (nx - 0.62) / 0.14;
            let ey = (ny - 0.44) / 0.065;
            let eye_dist = (ex * ex + ey * ey).sqrt();
            if eye_dist < 1.0 {
                let blend = ((1.0 - eye_dist) * 8.0).clamp(0.0, 1.0);
                // Sclera (soft warm off-white)
                let mut er = 236.0 - 18.0 * eye_dist;
                let mut eg = 232.0 - 20.0 * eye_dist;
                let mut eb = 228.0 - 16.0 * eye_dist;

                // Iris
                let ix = (nx - 0.62) / 0.055;
                let iy = (ny - 0.44) / 0.055;
                let ir = (ix * ix + iy * iy).sqrt();
                if ir < 1.0 {
                    let iblend = ((1.0 - ir) * 10.0).clamp(0.0, 1.0);
                    let angle = iy.atan2(ix);
                    let fiber = (angle * 24.0).sin() * 14.0;
                    let iris_r = 76.0 + fiber + 25.0 * (1.0 - ir);
                    let iris_g = 94.0 + fiber + 22.0 * (1.0 - ir);
                    let iris_b = 64.0 + fiber * 0.6 + 10.0 * (1.0 - ir);
                    er = er * (1.0 - iblend) + iris_r * iblend;
                    eg = eg * (1.0 - iblend) + iris_g * iblend;
                    eb = eb * (1.0 - iblend) + iris_b * iblend;

                    // Pupil
                    if ir < 0.42 {
                        let pblend = ((0.42 - ir) * 14.0).clamp(0.0, 1.0);
                        er *= 1.0 - pblend * 0.92;
                        eg *= 1.0 - pblend * 0.92;
                        eb *= 1.0 - pblend * 0.92;
                    }
                }

                // Crisp specular catchlight
                let cx = (nx - 0.605) / 0.012;
                let cy = (ny - 0.425) / 0.012;
                let cdist = cx * cx + cy * cy;
                if cdist < 1.0 {
                    let cb = (1.0 - cdist).powf(0.6);
                    er = er * (1.0 - cb) + 255.0 * cb;
                    eg = eg * (1.0 - cb) + 255.0 * cb;
                    eb = eb * (1.0 - cb) + 255.0 * cb;
                }

                r = r * (1.0 - blend) + er * blend;
                g = g * (1.0 - blend) + eg * blend;
                b = b * (1.0 - blend) + eb * blend;
            }

            // Subtle fine sensor grain (correlated luma + tiny chroma)
            let luma_noise = rng.next_gauss() * 1.8;
            let cr_noise = rng.next_gauss() * 0.5;
            let cb_noise = rng.next_gauss() * 0.5;

            pixels.push(clamp_u8(r + luma_noise + cr_noise));
            pixels.push(clamp_u8(g + luma_noise));
            pixels.push(clamp_u8(b + luma_noise + cb_noise));
        }
    }

    CorpusImage {
        name: "portrait_skin_grain",
        width,
        height,
        color_type: png::ColorType::Rgb,
        pixels,
    }
}

/// 2. High-contrast fine hair strands and eyelash arcs over smooth out-of-focus bokeh discs.
pub fn hair_edges_bokeh(width: u32, height: u32) -> CorpusImage {
    let mut rng = Rng::new(0x5EED_0002);
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    let wf = width as f64;
    let hf = height as f64;

    // Bokeh discs: (cx, cy, radius, r, g, b)
    let discs = [
        (0.22, 0.25, 0.16, 240.0, 200.0, 155.0),
        (0.75, 0.20, 0.20, 150.0, 195.0, 230.0),
        (0.55, 0.72, 0.24, 225.0, 180.0, 165.0),
        (0.18, 0.78, 0.14, 180.0, 215.0, 185.0),
        (0.84, 0.68, 0.15, 245.0, 220.0, 175.0),
    ];

    for y in 0..height {
        let ny = (y as f64) / hf;
        for x in 0..width {
            let nx = (x as f64) / wf;
            let mut r = 72.0 + 48.0 * (1.0 - ny) + 22.0 * nx;
            let mut g = 84.0 + 36.0 * (1.0 - ny) + 14.0 * (1.0 - nx);
            let mut b = 98.0 + 42.0 * ny;

            for &(cx, cy, rad, dr, dg, db) in &discs {
                let d = ((nx - cx).powi(2) + (ny - cy).powi(2)).sqrt();
                let w = ((rad - d) / (rad * 0.35)).clamp(0.0, 1.0);
                let w = w * w * (3.0 - 2.0 * w) * 0.45;
                r = r * (1.0 - w) + dr * w;
                g = g * (1.0 - w) + dg * w;
                b = b * (1.0 - w) + db * w;
            }

            // Fine dark hair strands (1px-2px antialiased curves)
            let mut strand_alpha = 0.0f64;
            for k in 0..14 {
                let kf = k as f64;
                let curve_x = 0.12 + 0.055 * kf + 0.08 * (ny * 3.8 + kf * 0.45).sin();
                let dist_px = ((nx - curve_x) * wf).abs();
                let thickness = 0.65 + (k % 3) as f64 * 0.35;
                if dist_px < thickness + 1.0 {
                    let a = (1.0 - (dist_px - thickness * 0.5).max(0.0) / 1.1).clamp(0.0, 1.0);
                    strand_alpha = strand_alpha.max(a);
                }
            }

            // Dark espresso hair with warm rim highlight
            let hair_r = 34.0 + 20.0 * (ny * 6.0).sin().max(0.0);
            let hair_g = 24.0 + 14.0 * (ny * 6.0).sin().max(0.0);
            let hair_b = 18.0 + 8.0 * (ny * 6.0).sin().max(0.0);

            r = r * (1.0 - strand_alpha) + hair_r * strand_alpha;
            g = g * (1.0 - strand_alpha) + hair_g * strand_alpha;
            b = b * (1.0 - strand_alpha) + hair_b * strand_alpha;

            let grain = rng.next_gauss() * 1.1;
            pixels.push(clamp_u8(r + grain));
            pixels.push(clamp_u8(g + grain));
            pixels.push(clamp_u8(b + grain));
        }
    }

    CorpusImage {
        name: "hair_edges_bokeh",
        width,
        height,
        color_type: png::ColorType::Rgb,
        pixels,
    }
}

/// 3. Fine microtexture (skin pores + directional micro-ridges + specular catchlights).
pub fn microtexture_pores(width: u32, height: u32) -> CorpusImage {
    let mut rng = Rng::new(0x5EED_0003);
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    let wf = width as f64;
    let hf = height as f64;

    for y in 0..height {
        let yf = y as f64;
        for x in 0..width {
            let xf = x as f64;
            let base_r = 198.0 + 24.0 * (xf / wf - 0.5) - 16.0 * (yf / hf - 0.5);
            let base_g = 152.0 + 20.0 * (xf / wf - 0.5) - 14.0 * (yf / hf - 0.5);
            let base_b = 128.0 + 16.0 * (xf / wf - 0.5) - 10.0 * (yf / hf - 0.5);

            // Multi-frequency pore grid + fine cross-hatch micro-texture
            let pore_a = (xf * 0.95).sin() * (yf * 0.95).sin();
            let pore_b = ((xf * 0.6 + yf * 0.4) * 1.7).cos() * ((xf * 0.4 - yf * 0.6) * 1.7).cos();
            let micro = -6.5 * pore_a.max(0.0).powi(3) + 4.5 * pore_b;

            // Tiny specular micro-catchlights on pore rims
            let rim = (pore_a < -0.78) as i32 as f64 * 12.0;
            let n = rng.next_gauss() * 1.4;

            pixels.push(clamp_u8(base_r + micro + rim + n));
            pixels.push(clamp_u8(base_g + micro * 0.9 + rim * 0.95 + n));
            pixels.push(clamp_u8(base_b + micro * 0.8 + rim * 0.9 + n));
        }
    }

    CorpusImage {
        name: "microtexture_pores",
        width,
        height,
        color_type: png::ColorType::Rgb,
        pixels,
    }
}

/// 4. Alpha cutout with smooth semi-transparent feathering and hidden RGB garbage under alpha == 0.
pub fn alpha_cutout_feather(width: u32, height: u32) -> CorpusImage {
    let mut rng = Rng::new(0x5EED_0004);
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    let wf = width as f64;
    let hf = height as f64;

    for y in 0..height {
        let ny = (y as f64) / hf;
        for x in 0..width {
            let nx = (x as f64) / wf;
            let dx = (nx - 0.5) / 0.36;
            let dy = (ny - 0.5) / 0.40;
            let dist = (dx * dx + dy * dy).sqrt();

            let alpha_f = if dist <= 0.82 {
                255.0
            } else if dist >= 1.0 {
                0.0
            } else {
                let t = (1.0 - dist) / 0.18;
                (t * t * (3.0 - 2.0 * t)) * 255.0
            };
            let a = clamp_u8(alpha_f);

            if a == 0 {
                // Hidden non-zero RGB noise under fully transparent pixels
                pixels.push((rng.next_u64() & 0xFF) as u8);
                pixels.push((rng.next_u64() & 0xFF) as u8);
                pixels.push((rng.next_u64() & 0xFF) as u8);
                pixels.push(0);
            } else {
                let n = rng.next_gauss() * 1.5;
                let r = 210.0 - 55.0 * dist + 18.0 * (nx - 0.5) + n;
                let g = 158.0 - 45.0 * dist - 10.0 * (ny - 0.5) + n;
                let b = 132.0 - 38.0 * dist + n;
                pixels.push(clamp_u8(r));
                pixels.push(clamp_u8(g));
                pixels.push(clamp_u8(b));
                pixels.push(a);
            }
        }
    }

    CorpusImage {
        name: "alpha_cutout_feather",
        width,
        height,
        color_type: png::ColorType::Rgba,
        pixels,
    }
}

/// 5. Smooth monochrome portrait gradient with subtle grain and fine high-contrast lines.
pub fn grayscale_portrait(width: u32, height: u32) -> CorpusImage {
    let mut rng = Rng::new(0x5EED_0005);
    let mut pixels = Vec::with_capacity((width * height) as usize);
    let wf = width as f64;
    let hf = height as f64;

    for y in 0..height {
        let ny = (y as f64) / hf;
        for x in 0..width {
            let nx = (x as f64) / wf;
            let dx = nx - 0.48;
            let dy = ny - 0.45;
            let dome = (-(dx * dx + dy * dy) * 3.5).exp();
            let mut v = 42.0 + 188.0 * dome + rng.next_gauss() * 1.8;
            // Fine highlight line
            if ((nx - 0.3 - ny * 0.25) * wf).abs() < 0.75 {
                v = 242.0;
            }
            pixels.push(clamp_u8(v));
        }
    }

    CorpusImage {
        name: "grayscale_portrait",
        width,
        height,
        color_type: png::ColorType::Grayscale,
        pixels,
    }
}

/// 6. Solid color patch.
pub fn solid_color(width: u32, height: u32) -> CorpusImage {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for _ in 0..(width * height) {
        pixels.extend_from_slice(&[242, 226, 210]);
    }
    CorpusImage {
        name: "solid_color",
        width,
        height,
        color_type: png::ColorType::Rgb,
        pixels,
    }
}

/// 7. Odd / degenerate dimensions.
pub fn edge_1x1() -> CorpusImage {
    CorpusImage {
        name: "edge_1x1",
        width: 1,
        height: 1,
        color_type: png::ColorType::Rgb,
        pixels: vec![192, 148, 120],
    }
}

pub fn edge_1x64() -> CorpusImage {
    let mut pixels = Vec::with_capacity(64 * 4);
    for y in 0..64u8 {
        let a = if y < 8 { 0 } else { y * 4 };
        pixels.extend_from_slice(&[180u8.saturating_add(y / 2), 130 + y, 110 + y / 2, a]);
    }
    CorpusImage {
        name: "edge_1x64",
        width: 1,
        height: 64,
        color_type: png::ColorType::Rgba,
        pixels,
    }
}

pub fn edge_64x1() -> CorpusImage {
    let mut pixels = Vec::with_capacity(64 * 2);
    for x in 0..64u8 {
        let a = if x % 9 == 0 { 0 } else { 200 };
        pixels.extend_from_slice(&[60 + x * 2, a]);
    }
    CorpusImage {
        name: "edge_64x1",
        width: 64,
        height: 1,
        color_type: png::ColorType::GrayscaleAlpha,
        pixels,
    }
}

pub fn edge_17x13() -> CorpusImage {
    let mut rng = Rng::new(0x5EED_0017);
    let mut pixels = Vec::with_capacity(17 * 13 * 3);
    for y in 0..13 {
        for x in 0..17 {
            let n = rng.next_gauss() * 2.0;
            pixels.push(clamp_u8(120.0 + x as f64 * 6.0 + n));
            pixels.push(clamp_u8(95.0 + y as f64 * 8.0 + n));
            pixels.push(clamp_u8(80.0 + (x + y) as f64 * 4.0 + n));
        }
    }
    CorpusImage {
        name: "edge_17x13",
        width: 17,
        height: 13,
        color_type: png::ColorType::Rgb,
        pixels,
    }
}

pub fn full_corpus() -> Vec<CorpusImage> {
    vec![
        portrait_skin_grain(256, 256),
        hair_edges_bokeh(256, 256),
        microtexture_pores(256, 256),
        alpha_cutout_feather(256, 256),
        grayscale_portrait(256, 256),
        solid_color(128, 128),
        edge_1x1(),
        edge_1x64(),
        edge_64x1(),
        edge_17x13(),
    ]
}

/// Encode raw pixels into a baseline PNG using the `png` crate with default settings.
pub fn encode_reference_png(
    pixels: &[u8],
    width: u32,
    height: u32,
    color_type: png::ColorType,
) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(color_type);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("valid PNG header");
        writer.write_image_data(pixels).expect("valid PNG data");
    }
    out
}

/// Write a 200% zoomed side-by-side crop (Original | Optimized) and a 16x amplified difference map
/// (neutral gray 128 = zero error) as PNG files for visual inspection.
#[allow(clippy::too_many_arguments)]
pub fn write_visual_inspection_artifacts(
    out_dir: &Path,
    stem: &str,
    orig_rgb: &[u8],
    opt_rgb: &[u8],
    width: u32,
    height: u32,
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
) {
    std::fs::create_dir_all(out_dir).expect("create visual artifact dir");
    let cw = crop_w.min(width.saturating_sub(crop_x));
    let ch = crop_h.min(height.saturating_sub(crop_y));
    let zoom = 2u32;
    let divider = 4u32;
    let out_w = cw * zoom * 2 + divider;
    let out_h = ch * zoom;
    let mut sbs = vec![0u8; (out_w * out_h * 3) as usize];

    for dy in 0..ch {
        for dx in 0..cw {
            let sx = crop_x + dx;
            let sy = crop_y + dy;
            let si = ((sy * width + sx) * 3) as usize;
            let o = &orig_rgb[si..si + 3];
            let p = &opt_rgb[si..si + 3];

            for zy in 0..zoom {
                for zx in 0..zoom {
                    let oy = dy * zoom + zy;
                    // Left: Original
                    let lx = dx * zoom + zx;
                    let li = ((oy * out_w + lx) * 3) as usize;
                    sbs[li..li + 3].copy_from_slice(o);

                    // Right: Optimized
                    let rx = cw * zoom + divider + dx * zoom + zx;
                    let ri = ((oy * out_w + rx) * 3) as usize;
                    sbs[ri..ri + 3].copy_from_slice(p);
                }
            }
        }
    }
    // Red-tinted divider bar
    for y in 0..out_h {
        for x in (cw * zoom)..(cw * zoom + divider) {
            let i = ((y * out_w + x) * 3) as usize;
            sbs[i] = 220;
            sbs[i + 1] = 40;
            sbs[i + 2] = 40;
        }
    }

    let sbs_png = encode_reference_png(&sbs, out_w, out_h, png::ColorType::Rgb);
    std::fs::write(out_dir.join(format!("{stem}_crop200.png")), sbs_png)
        .expect("write crop200 png");

    // 16x amplified difference map (neutral gray 128 = zero error)
    let mut diff = Vec::with_capacity((width * height * 3) as usize);
    for (o, p) in orig_rgb.iter().zip(opt_rgb.iter()) {
        let d = (*p as i32 - *o as i32) * 16 + 128;
        diff.push(d.clamp(0, 255) as u8);
    }
    let diff_png = encode_reference_png(&diff, width, height, png::ColorType::Rgb);
    std::fs::write(out_dir.join(format!("{stem}_diff16x.png")), diff_png)
        .expect("write diff16x png");
}
