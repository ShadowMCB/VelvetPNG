//! PNG scanline filters (RFC 2083) and lossless adaptive per-row filter selection.

use crate::config::PixelLayout;

/// PNG scanline filter type (RFC 2083 §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PngFilter {
    None = 0,
    Sub = 1,
    Up = 2,
    Average = 3,
    Paeth = 4,
}

impl PngFilter {
    pub const ALL: [PngFilter; 5] = [
        PngFilter::None,
        PngFilter::Sub,
        PngFilter::Up,
        PngFilter::Average,
        PngFilter::Paeth,
    ];

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Sub),
            2 => Some(Self::Up),
            3 => Some(Self::Average),
            4 => Some(Self::Paeth),
            _ => None,
        }
    }

    #[inline]
    pub fn as_usize(self) -> usize {
        self as usize
    }
}

/// Exact RFC 2083 §6.6 Paeth predictor.
#[inline]
pub fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Compute predictor byte for a given filter and neighbor triplet `(a, b, c)`.
#[inline]
pub fn predict_byte(filter: PngFilter, a: u8, b: u8, c: u8) -> u8 {
    match filter {
        PngFilter::None => 0,
        PngFilter::Sub => a,
        PngFilter::Up => b,
        PngFilter::Average => ((a as u16 + b as u16) >> 1) as u8,
        PngFilter::Paeth => paeth_predictor(a, b, c),
    }
}

/// Apply a PNG scanline filter to `curr` given `prev` row and bytes-per-pixel `bpp`.
pub fn filter_row(filter: PngFilter, curr: &[u8], prev: &[u8], bpp: usize, out: &mut [u8]) {
    let len = curr.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(out.len(), len);
    let head = bpp.min(len);

    match filter {
        PngFilter::None => out.copy_from_slice(curr),
        PngFilter::Sub => {
            out[..head].copy_from_slice(&curr[..head]);
            for ((dst, &cur), &left) in out[head..]
                .iter_mut()
                .zip(&curr[head..])
                .zip(&curr[..len - head])
            {
                *dst = cur.wrapping_sub(left);
            }
        }
        PngFilter::Up => {
            for ((dst, &cur), &up) in out.iter_mut().zip(curr).zip(prev) {
                *dst = cur.wrapping_sub(up);
            }
        }
        PngFilter::Average => {
            for ((dst, &cur), &up) in out[..head].iter_mut().zip(&curr[..head]).zip(&prev[..head]) {
                *dst = cur.wrapping_sub(up >> 1);
            }
            for (((dst, &cur), &left), &up) in out[head..]
                .iter_mut()
                .zip(&curr[head..])
                .zip(&curr[..len - head])
                .zip(&prev[head..])
            {
                let pred = ((left as u16 + up as u16) >> 1) as u8;
                *dst = cur.wrapping_sub(pred);
            }
        }
        PngFilter::Paeth => {
            for ((dst, &cur), &up) in out[..head].iter_mut().zip(&curr[..head]).zip(&prev[..head]) {
                *dst = cur.wrapping_sub(paeth_predictor(0, up, 0));
            }
            for ((((dst, &cur), &left), &up), &up_left) in out[head..]
                .iter_mut()
                .zip(&curr[head..])
                .zip(&curr[..len - head])
                .zip(&prev[head..])
                .zip(&prev[..len - head])
            {
                *dst = cur.wrapping_sub(paeth_predictor(left, up, up_left));
            }
        }
    }
}

/// Reverse a PNG scanline filter from `filtered` given `prev` reconstructed row.
pub fn unfilter_row(filter: PngFilter, filtered: &[u8], prev: &[u8], bpp: usize, out: &mut [u8]) {
    let len = filtered.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(out.len(), len);
    let head = bpp.min(len);

    match filter {
        PngFilter::None => out.copy_from_slice(filtered),
        PngFilter::Sub => {
            out[..head].copy_from_slice(&filtered[..head]);
            for i in head..len {
                out[i] = filtered[i].wrapping_add(out[i - bpp]);
            }
        }
        PngFilter::Up => {
            for ((dst, &f), &up) in out.iter_mut().zip(filtered).zip(prev) {
                *dst = f.wrapping_add(up);
            }
        }
        PngFilter::Average => {
            for i in 0..head {
                out[i] = filtered[i].wrapping_add(prev[i] >> 1);
            }
            for i in head..len {
                let pred = ((out[i - bpp] as u16 + prev[i] as u16) >> 1) as u8;
                out[i] = filtered[i].wrapping_add(pred);
            }
        }
        PngFilter::Paeth => {
            for i in 0..head {
                out[i] = filtered[i].wrapping_add(paeth_predictor(0, prev[i], 0));
            }
            for i in head..len {
                let pred = paeth_predictor(out[i - bpp], prev[i], prev[i - bpp]);
                out[i] = filtered[i].wrapping_add(pred);
            }
        }
    }
}

/// Fast DEFLATE-oriented heuristic score for a filtered scanline (lower is better).
///
/// Combines minimum-sum-of-signed-residuals with an LZ77 zero-run bonus and
/// low-magnitude symbol concentration.
#[inline]
pub fn score_filtered_row(filtered: &[u8]) -> u64 {
    let mut score = 0u64;
    let mut prev_zero = false;
    for &b in filtered {
        let s = (b as i8).unsigned_abs() as u64;
        if s == 0 {
            if !prev_zero {
                score += 1;
            }
            prev_zero = true;
        } else {
            // Sublinear growth mirrors Huffman + extra-bit cost better than raw L1.
            score += 3 + s.min(32) + (s.saturating_sub(32) >> 1);
            prev_zero = false;
        }
    }
    score
}

/// Losslessly filter every scanline using adaptive per-row filter selection.
///
/// Returns `(filtered_stream, filter_counts)`.
pub fn encode_lossless_filtered(
    pixels: &[u8],
    width: u32,
    height: u32,
    layout: PixelLayout,
) -> (Vec<u8>, [u32; 5]) {
    let bpp = layout.channels();
    let row_bytes = (width as usize)
        .checked_mul(bpp)
        .expect("row byte size overflow usize");
    let h = height as usize;
    let expected = row_bytes
        .checked_mul(h)
        .expect("pixel buffer size overflow usize");
    assert_eq!(
        pixels.len(),
        expected,
        "pixel buffer length must match width * height * channels"
    );
    let filtered_cap = row_bytes
        .checked_add(1)
        .and_then(|s| s.checked_mul(h))
        .expect("filtered stream size overflow usize");
    let mut out = Vec::with_capacity(filtered_cap);
    let mut counts = [0u32; 5];

    let zero_row = vec![0u8; row_bytes];
    let mut cand = vec![0u8; row_bytes];
    let mut best_buf = vec![0u8; row_bytes];

    for y in 0..h {
        let curr = &pixels[y * row_bytes..(y + 1) * row_bytes];
        let prev = if y == 0 {
            &zero_row[..]
        } else {
            &pixels[(y - 1) * row_bytes..y * row_bytes]
        };

        let mut best_filter = PngFilter::None;
        let mut best_score = u64::MAX;

        let candidates: &[PngFilter] = if y == 0 {
            // On row 0 (prev = 0), Up == None and Paeth(a, 0, 0) == Sub.
            &[PngFilter::None, PngFilter::Sub, PngFilter::Average]
        } else {
            &PngFilter::ALL
        };
        for &f in candidates {
            filter_row(f, curr, prev, bpp, &mut cand);
            let sc = score_filtered_row(&cand);
            if sc < best_score {
                best_score = sc;
                best_filter = f;
                best_buf.copy_from_slice(&cand);
            }
        }

        out.push(best_filter as u8);
        out.extend_from_slice(&best_buf);
        counts[best_filter.as_usize()] += 1;
    }

    (out, counts)
}
