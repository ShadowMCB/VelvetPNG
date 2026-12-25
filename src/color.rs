//! Perceptual color-space conversions (sRGB <-> Oklab, Rec. 709 luma).

use std::sync::LazyLock;

static SRGB_TO_LINEAR_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let x = i as f32 / 255.0;
        *slot = if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
});

/// Convert a single 8-bit sRGB channel value to linear light in `[0.0, 1.0]`.
#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    SRGB_TO_LINEAR_LUT[v as usize]
}

/// Convert 8-bit sRGB `(r, g, b)` to Oklab `[L, a, b]`.
///
/// Uses the standard Oklab D65 matrix formulation (Ottosson, 2020).
#[inline]
pub fn srgb_to_oklab(r: u8, g: u8, b: u8) -> [f32; 3] {
    let lr = srgb_u8_to_linear(r);
    let lg = srgb_u8_to_linear(g);
    let lb = srgb_u8_to_linear(b);

    let l = 0.412_221_46 * lr + 0.536_332_55 * lg + 0.051_445_995 * lb;
    let m = 0.211_903_5 * lr + 0.680_699_5 * lg + 0.107_396_96 * lb;
    let s = 0.088_302_46 * lr + 0.281_718_85 * lg + 0.629_978_7 * lb;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    let ok_l = 0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_;
    let ok_a = 1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_;
    let ok_b = 0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_;

    [ok_l, ok_a, ok_b]
}

/// Perceptual Euclidean distance ($\Delta E_{\text{OK}}$) in Oklab space.
#[inline]
pub fn oklab_delta_e(rgb1: [u8; 3], rgb2: [u8; 3]) -> f32 {
    if rgb1 == rgb2 {
        return 0.0;
    }
    let o1 = srgb_to_oklab(rgb1[0], rgb1[1], rgb1[2]);
    let o2 = srgb_to_oklab(rgb2[0], rgb2[1], rgb2[2]);
    let dl = o1[0] - o2[0];
    let da = o1[1] - o2[1];
    let db = o1[2] - o2[2];
    (dl * dl + da * da + db * db).sqrt()
}

/// Rec. 709 luma in `[0.0, 255.0]`.
#[inline]
pub fn rgb_to_luma(r: u8, g: u8, b: u8) -> f32 {
    0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32
}
