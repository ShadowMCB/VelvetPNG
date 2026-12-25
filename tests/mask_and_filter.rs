mod common;

use velvetpng::config::PixelLayout;
use velvetpng::filter::{
    PngFilter, encode_lossless_filtered, filter_row, paeth_predictor, unfilter_row,
};
use velvetpng::mask::compute_visual_mask;

#[test]
fn paeth_predictor_matches_rfc2083() {
    // Reference RFC 2083 cases
    assert_eq!(paeth_predictor(0, 0, 0), 0);
    assert_eq!(paeth_predictor(10, 20, 10), 20);
    assert_eq!(paeth_predictor(20, 10, 10), 20);
    assert_eq!(paeth_predictor(10, 10, 20), 10);
    assert_eq!(paeth_predictor(255, 255, 0), 255);
    assert_eq!(paeth_predictor(120, 130, 125), 125);
}

#[test]
fn all_five_filters_roundtrip_exactly_across_layouts_and_odd_sizes() {
    let cases = [
        (1u32, PixelLayout::Gray8),
        (1, PixelLayout::Rgba8),
        (17, PixelLayout::Rgb8),
        (64, PixelLayout::GrayAlpha8),
    ];

    for (width, layout) in cases {
        let bpp = layout.channels();
        let row_len = width as usize * bpp;
        let prev: Vec<u8> = (0..row_len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let curr: Vec<u8> = (0..row_len).map(|i| ((i * 73 + 191) & 0xFF) as u8).collect();

        for filter in PngFilter::ALL {
            let mut filtered = vec![0u8; row_len];
            let mut reconstructed = vec![0u8; row_len];
            filter_row(filter, &curr, &prev, bpp, &mut filtered);
            unfilter_row(filter, &filtered, &prev, bpp, &mut reconstructed);
            assert_eq!(reconstructed, curr, "failed for {filter:?} w={width} {layout:?}");
        }
    }
}

#[test]
fn lossless_filtered_stream_roundtrips_corpus() {
    for img in [
        common::portrait_skin_grain(64, 64),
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
        let (filtered, counts) = encode_lossless_filtered(&img.pixels, img.width, img.height, layout);
        assert_eq!(counts.iter().sum::<u32>(), img.height);
        let row_bytes = img.width as usize * layout.channels();
        assert_eq!(filtered.len(), img.height as usize * (row_bytes + 1));

        // Unfilter and verify bit-exactness
        let mut prev = vec![0u8; row_bytes];
        let mut recon = Vec::with_capacity(img.pixels.len());
        let mut row_out = vec![0u8; row_bytes];
        for y in 0..img.height as usize {
            let start = y * (row_bytes + 1);
            let f = PngFilter::from_u8(filtered[start]).expect("valid filter byte");
            let payload = &filtered[start + 1..start + 1 + row_bytes];
            unfilter_row(f, payload, &prev, layout.channels(), &mut row_out);
            recon.extend_from_slice(&row_out);
            prev.copy_from_slice(&row_out);
        }
        assert_eq!(recon, img.pixels, "mismatch on {}", img.name);
    }
}

#[test]
fn visual_mask_protects_sharp_edges_more_than_smooth_bokeh() {
    let img = common::hair_edges_bokeh(128, 128);
    let mask = compute_visual_mask(&img.pixels, 128, 128, PixelLayout::Rgb8);
    assert_eq!(mask.tolerance_scale.len(), 128 * 128);
    for &v in &mask.tolerance_scale {
        assert!((0.0..=1.0).contains(&v), "out-of-range mask value {v}");
    }

    // Compare mean tolerance on dark hair pixels vs bright smooth bokeh pixels
    let mut hair_sum = 0.0f64;
    let mut hair_cnt = 0usize;
    let mut bokeh_sum = 0.0f64;
    let mut bokeh_cnt = 0usize;

    for y in 4..124 {
        for x in 4..124 {
            let i = (y * 128 + x) as usize;
            let r = img.pixels[i * 3];
            let g = img.pixels[i * 3 + 1];
            let b = img.pixels[i * 3 + 2];
            let lum = (r as u32 + g as u32 + b as u32) / 3;
            if lum < 60 {
                hair_sum += mask.tolerance_scale[i] as f64;
                hair_cnt += 1;
            } else if lum > 150 {
                bokeh_sum += mask.tolerance_scale[i] as f64;
                bokeh_cnt += 1;
            }
        }
    }

    assert!(hair_cnt > 50 && bokeh_cnt > 500);
    let hair_mean = hair_sum / hair_cnt as f64;
    let bokeh_mean = bokeh_sum / bokeh_cnt as f64;
    assert!(
        hair_mean < bokeh_mean * 0.75,
        "expected lower tolerance on fine hair ({hair_mean:.3}) than smooth bokeh ({bokeh_mean:.3})"
    );
}
