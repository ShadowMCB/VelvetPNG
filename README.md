# VelvetPNG

Pure-Rust (`#![forbid(unsafe_code)]`) perceptual near-lossless truecolor PNG optimizer for photographs, smooth tonal gradients, and fine microtextures (skin transitions, specular catchlights, eyes, hair strands, eyelashes, pores, subtle grain, and bokeh).

Dual-licensed under `MIT OR Apache-2.0`.

## Overview & Design

`velvetpng` keeps outputs in continuous 8-bit truecolor (`Gray8`, `GrayAlpha8`, `Rgb8`, or `Rgba8`, automatically compacted whenever lossless) without palette quantization, preserving continuous tonal depth across hundreds of thousands of colors.

### Production Engine (`src/engine/velvet_avg.rs` — `VelvetAvg`)

- **Strictly 2D Isotropic Predictor**: Uses PNG `Average` (`(left + up) >> 1`) on every scanline `y >= 1` (`Sub` on row `0`, column `x == 0` pinned exact lossless so flat fills remain bit-exact). Equal `0.5` horizontal and `0.5` vertical error damping avoids directional column-locking streaks.
- **Degenerate Width Handling**: When `width <= 1`, every pixel has `x == 0`, so `VelvetAvg` delegates directly to lossless adaptive filtering (`Up` on `y >= 1`) instead of `Average` with virtual `a = 0`.
- **Alpha-Aware Perceptual Visual Mask (`src/mask.rs`)**: Computes Sobel gradient magnitude, 4-neighbor Laplacian detail energy, opponent chroma gradients, and alpha-boundary gradients with 3×3 max dilation in bounded horizontal strips (`STRIP_ROWS = 64`) with reusable per-worker row scratch buffers. Smoothly maps tolerance scale in `[0.15, 1.0]` via smoothstep to per-pixel quantization step `q(x, y)` and deadzone `dz(x, y)` so sharp edges, hair, eyelashes, pores, and catchlights stay tightly bounded while smooth bokeh and skin receive stronger compression.
- **Monochrome IGN Micro-Grain Dithering**: Applies deterministic monochrome Interleaved Gradient Noise threshold modulation (strictly monotonic `dither_amp` across `quality = 1..=100`, scaled by the smooth mask factor) to break up deadzone contour transitions in smooth regions into fine neutral grain.
- **Symmetric Zero-Centered Deadzone Quantization**: Quantizes residuals strictly symmetrically around `0` (`|o - pred + noise| <= dz -> 0`, larger values snapped continuously to `step.max(1.0)` with no global bias offset and no discontinuous step-mode switch across `quality = 1..=100`).
- **Alpha & Cutout-Boundary Protection**: Strictly pins `alpha == 0`, `alpha == 255`, RGB channels under `alpha == 0`, and non-transparent (`a > 0`) RGB pixels directly adjacent (`left` or `up`) to `alpha == 0` so transparent cutout borders never quantize against zeroed or hidden neighbor RGB values.
- **Compression**: Compacts color layouts losslessly when exact and encodes with `flate2` (`zlib-rs`).

## Presets

| Preset | Quality | Typical `MaxE` (at preset) | Intended Use |
| --- | :---: | :---: | --- |
| `lossless` | `0` | `0` (`PSNR = inf`) | Bit-exact layout compaction, metadata control, optimal adaptive filtering (preserves hidden RGB under `alpha == 0` unless explicitly cleared) |
| `archival` | `25` | `<= 2` (`PSNR ~50 dB` on portraits) | Near-transparent archival photography & portraits |
| `balanced` | `50` | `<= 2` (`PSNR ~46–48 dB` on portraits) | Everyday photos and renders balancing compression and isotropic smoothness |
| `compact` | `80` | `<= 3` (`PSNR ~44–47 dB` on portraits) | Higher compression with symmetric deadzone quantization and fine IGN grain |

*(Note: continuous `quality` values above each preset knot interpolate smoothly; `q = 100` allows `MaxE` up to `4`.)*

## Benchmark Results

Measured in `--release` via `cargo run --release --example eval_suite` (`skip_if_larger = false` in harness to expose raw engine behavior on tiny/degenerate inputs; `eval_suite` emits 200% zoomed crops and 16× amplified difference maps into `eval_artifacts/final_presets`):

| Image | Preset | Orig (B) | Out (B) | Saved % | Time (ms) | Uniq Colors | PSNR (dB) | MSE | MaxE | Min/Max | Bias | MAE | SSIM | Oklab ΔE | Zero % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `portrait_skin_grain` (256×256) | Lossless | 83,022 | 81,558 | 1.8% | 8.32 | 4,380 | inf | 0.00 | 0 | +0/+0 | +0.000 | 0.000 | 1.0000 | 0.0000 | 16.7% |
| `portrait_skin_grain` | Archival | 83,022 | 49,712 | 40.1% | 12.21 | 7,411 | 49.96 | 0.66 | 2 | -2/+2 | -0.003 | 0.656 | 0.9945 | 0.0025 | 45.8% |
| `portrait_skin_grain` | Balanced | 83,022 | 39,117 | 52.9% | 9.37 | 9,018 | 46.39 | 1.49 | 2 | -2/+2 | -0.052 | 0.995 | 0.9854 | 0.0037 | 69.6% |
| `portrait_skin_grain` | Compact | 83,022 | 32,384 | 61.0% | 8.27 | 8,584 | 44.70 | 2.20 | 3 | -3/+3 | -0.143 | 1.173 | 0.9749 | 0.0043 | 79.5% |
| `hair_edges_bokeh` (256×256) | Lossless | 85,628 | 85,550 | 0.1% | 9.04 | 24,326 | inf | 0.00 | 0 | +0/+0 | +0.000 | 0.000 | 1.0000 | 0.0000 | 19.3% |
| `hair_edges_bokeh` | Archival | 85,628 | 82,997 | 3.1% | 9.81 | 27,699 | 51.54 | 0.46 | 2 | -2/+2 | -0.003 | 0.455 | 0.9972 | 0.0019 | 45.2% |
| `hair_edges_bokeh` | Balanced | 85,628 | 62,564 | 26.9% | 7.67 | 26,529 | 47.70 | 1.10 | 2 | -2/+2 | -0.107 | 0.803 | 0.9933 | 0.0033 | 60.7% |
| `hair_edges_bokeh` | Compact | 85,628 | 57,222 | 33.2% | 6.76 | 24,753 | 46.52 | 1.45 | 3 | -3/+3 | -0.247 | 0.893 | 0.9915 | 0.0036 | 67.1% |
| `microtexture_pores` (256×256) | Lossless | 81,165 | 80,672 | 0.6% | 6.97 | 664 | inf | 0.00 | 0 | +0/+0 | +0.000 | 0.000 | 1.0000 | 0.0000 | 12.4% |
| `microtexture_pores` | Archival | 81,165 | 59,616 | 26.5% | 11.00 | 1,968 | 49.98 | 0.65 | 2 | -2/+2 | -0.000 | 0.650 | 0.9957 | 0.0025 | 34.3% |
| `microtexture_pores` | Balanced | 81,165 | 51,121 | 37.0% | 10.70 | 2,842 | 46.57 | 1.43 | 2 | -2/+2 | -0.030 | 0.971 | 0.9894 | 0.0036 | 51.4% |
| `microtexture_pores` | Compact | 81,165 | 48,606 | 40.1% | 9.97 | 2,856 | 45.01 | 2.05 | 3 | -3/+3 | -0.052 | 1.125 | 0.9826 | 0.0042 | 58.4% |
| `alpha_cutout_feather` (256×256) | Lossless | 176,342 | 175,529 | 0.5% | 9.23 | 46,060 | inf | 0.00 | 0 | +0/+0 | +0.000 | 0.000 | 1.0000 | 0.0000 | 28.1% |
| `alpha_cutout_feather` | Archival | 176,342 | 35,426 | 79.9% | 7.09 | 11,717 | 54.89 | 0.21 | 2 | -2/+2 | -0.000 | 0.211 | 0.9974 | 0.0010 | 78.1% |
| `alpha_cutout_feather` | Balanced | 176,342 | 27,316 | 84.5% | 6.44 | 12,251 | 51.64 | 0.45 | 2 | -2/+2 | -0.017 | 0.318 | 0.9938 | 0.0015 | 86.0% |
| `alpha_cutout_feather` | Compact | 176,342 | 22,994 | 87.0% | 5.86 | 11,682 | 50.24 | 0.62 | 3 | -3/+3 | -0.068 | 0.362 | 0.9906 | 0.0017 | 89.6% |
| `grayscale_portrait` (256×256) | Lossless | 33,183 | 33,059 | 0.4% | 2.08 | 170 | inf | 0.00 | 0 | +0/+0 | +0.000 | 0.000 | 1.0000 | 0.0000 | 16.8% |
| `grayscale_portrait` | Archival | 33,183 | 20,034 | 39.6% | 5.41 | 173 | 49.97 | 0.66 | 2 | -2/+2 | +0.000 | 0.655 | 0.9917 | 0.0022 | 46.0% |
| `grayscale_portrait` | Balanced | 33,183 | 15,556 | 53.1% | 4.58 | 175 | 46.41 | 1.49 | 2 | -2/+2 | -0.035 | 0.991 | 0.9813 | 0.0033 | 69.3% |
| `grayscale_portrait` | Compact | 33,183 | 13,356 | 59.8% | 3.81 | 175 | 44.71 | 2.20 | 3 | -3/+3 | -0.107 | 1.168 | 0.9731 | 0.0038 | 78.2% |
| `solid_color` (128×128) | All 4 | 364 | 331–338 | 7.1–9.1% | 0.37–0.77 | 1 | inf | 0.00 | 0 | +0/+0 | +0.000 | 0.000 | 1.0000 | 0.0000 | 99.2–100.0% |
| `edge_1x1` | All 4 | 69 | 69 | 0.0% | 0.01 | 1 | inf | 0.00 | 0 | +0/+0 | +0.000 | 0.000 | 1.0000 | 0.0000 | 0.0% |
| `edge_1x64` | All 4 | 93 | 93 / 88 | 0.0% / 5.4% | 0.02 | 64 / 57 | inf | 0.00 | 0 | +0/+0 | +0.000 | 0.000 | 1.0000 | 0.0000 | 28.1–34.4% |
| `edge_64x1` | Lossless–Cmp | 77 | 77–110 | 0.0% to -42.9% | 0.01–0.02 | 64–29 | inf–48.71 | 0.00–0.88 | 0–2 | -2/+1 | -0.438 to +0.055 | 0.000–0.438 | 1.0000–0.9998 | 0.0000–0.0030 | 39.1–61.7% |
| `edge_17x13` | Arch / Bal / Cmp | 418 | 322 / 296 / 296 | 23.0 / 29.2 / 29.2% | 0.04–0.05 | 221–218 | 50.33 / 46.94 / 45.87 | 0.60–1.68 | 2 / 2 / 3 | -3/+3 | -0.145 to +0.042 | 0.600–0.977 | 0.9993–0.9973 | 0.0023–0.0034 | 15.2–31.5% |

Notes on table metrics:
- On `alpha_cutout_feather`, `compute_metrics` averages across all 4 channels including pinned `alpha == 0` / `255`, inflating PSNR/MSE/MAE relative to visible RGB error alone.
- Under lossy presets, unique color count increases compared to the original (e.g., `portrait_skin_grain`: `4,380 -> 9,018`, `microtexture_pores`: `664 -> 2,856`) because monochrome IGN dithering and independent per-channel rounding populate nearby truecolor shades.
- `solid_color` is bit-exact across all presets; the `7`-byte difference (`331 B` vs `338 B`) comes from fixed `Sub` + `Average` filter-byte selection vs adaptive lossless filter selection.
- On tiny 1-row inputs such as `edge_64x1`, the default `skip_if_larger = true` returns the original 77-byte PNG unchanged.

## CLI Usage

```bash
# Optimize in place (balanced preset, skips write if output is not smaller)
velvetpng photo.png

# Archival portrait optimization to a specific output file with diagnostics
velvetpng portrait.png -o portrait_opt.png --preset archival --verbose

# Stream PNG from stdin to stdout
velvetpng - --preset balanced < input.png > output.png

# Parallel batch optimization, stripping non-color metadata
velvetpng *.png --preset balanced --strip --jobs 4
```

### Exit Codes

- `0`: All inputs succeeded.
- `1`: Single input failed, all batch inputs failed, or thread-pool initialization failed.
- `2`: Invalid CLI arguments or conflicting flags (e.g., `--preset` + `--quality`, `--skip-if-larger` + `--force`, `--jobs 0`, or `-` in batch mode).
- `4`: Partial batch failure (some inputs succeeded, some failed).

## Library Usage & Cargo Features

`velvetpng` provides three feature configurations:

- **Minimal single-threaded library** (`default-features = false`): zero `rayon` and zero `clap` dependencies.
- **Multi-threaded library without CLI** (`default-features = false, features = ["parallel"]`): enables parallel `VisualMask` strip computation via `rayon` for images with `>= 65,536` pixels.
- **Default (`cli`)**: enables `clap` + `parallel` for the CLI binary, parallel `VisualMask`, and parallel batch file processing.

```toml
[dependencies]
# Single-threaded library (minimal dependencies):
velvetpng = { version = "0.1", default-features = false }

# Or with parallel VisualMask (no CLI dependencies):
# velvetpng = { version = "0.1", default-features = false, features = ["parallel"] }
```

Example for embedding inside a desktop image viewer with live progress updates:

```rust
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use velvetpng::{
    OptimizationReport, OptimizeConfig, PixelLayout, Preset, Error,
    optimize_png_bytes_with_progress, optimize_raw_pixels_with_progress,
};

/// Re-optimize an already-encoded PNG buffer (preserves ICC/sRGB/EXIF/tEXt metadata).
pub fn export_optimized_png_from_bytes(
    source_png: &[u8],
    preset: Preset,
    progress_rows: Arc<AtomicU32>,
) -> Result<(Vec<u8>, OptimizationReport), Error> {
    let mut cfg = OptimizeConfig::from_preset(preset);
    cfg.keep_metadata = true;
    cfg.skip_if_larger = true;
    cfg.clear_hidden_alpha = true;

    optimize_png_bytes_with_progress(source_png, &cfg, |done_rows, _total_rows| {
        progress_rows.store(done_rows, Ordering::Relaxed);
    })
}

/// Encode an in-memory RGBA8 canvas directly to an optimized truecolor PNG.
pub fn export_canvas_rgba8(
    rgba_pixels: &[u8],
    width: u32,
    height: u32,
    quality: u8,
) -> Result<(Vec<u8>, OptimizationReport), Error> {
    let cfg = OptimizeConfig::with_quality(quality);
    optimize_raw_pixels_with_progress(
        rgba_pixels,
        width,
        height,
        PixelLayout::Rgba8,
        &cfg,
        |_done, _total| {},
    )
}
```

## Security, Metadata & Known Limitations

- **Safety & hardening**: `#![forbid(unsafe_code)]` at both crate roots; strict PNG chunk CRC-32 validation, RFC 2083 31-bit chunk-length bounds (`2^31 - 1`), ancillary + safe-to-copy bit enforcement (RFC 2083 §3.3), contiguous non-empty `IDAT` stream, empty `IEND` + no trailing bytes, APNG (`acTL`) rejection, bounded CLI input reads (`512 MiB`), symlink refusal on atomic writes, independent cumulative retained ancillary metadata cap (`32 MiB`, `DEFAULT_MAX_METADATA_BYTES`) plus `MAX_METADATA_CHUNKS = 16,384` and per-chunk header/struct overhead accounting against zero-length chunk floods, and configurable decode limits (default `16384×16384` max dimensions and `256 MiB` max decoded pixel buffer) against PNG decompression bombs.
- **Alpha & color management**: `alpha == 0` and `alpha == 255` stay strictly pinned; `Preset::Lossless`, `OptimizeConfig::with_quality(0)`, and CLI `--quality 0` preserve hidden RGB channels under `alpha == 0` by default (lossy presets clear them unless `--keep-hidden-alpha` is set); compatible color chunks (`sRGB`, `gAMA`, `cHRM`, `iCCP`, `cICP`, `mDCv`, `cLLi`) are preserved (`iCCP` takes precedence when both `sRGB` and `iCCP` appear), and RGB→Grayscale compaction is skipped when `iCCP`, `cICP`, or `mDCv` is present so custom tone-response or mastering-display curves are never silently dropped. Safe-to-copy ancillary and standard metadata (`tEXt`, `iTXt`, `zTXt`, `eXIf`, `pHYs`, `oFFs`, `tIME`) preserve PNG spec `BeforeIdat` / `AfterIdat` placement when `keep_metadata = true` (with `eXIf`, `mDCv`, `cLLi`, `oFFs`, and standard singletons deduplicated).
- **Known limitations**:
  - PNG `Average` integer truncation `(a + b) >> 1` produces a mild negative bias on photographic inputs at wider deadzones (e.g., `-0.05` to `-0.25` LSB on `eval_suite` `Compact`), and monotonic synthetic ramps exhibit deadzone lag whose sign opposes the ramp slope.
  - Because `R`, `G`, and `B` are quantized independently, synthetic gradients with opposite slopes across channels can develop small directional chroma offsets.
  - Hard-threshold deadzone quantization with non-zero minimum step `k >= 1` creates a jump from `0` to `±step` at `|x| = dz`, increasing spatial residual lag at `Compact`–`q100`.
  - 16-bit PNGs are explicitly rejected (`Error::UnsupportedBitDepth(16)`).
  - `VelvetAvg` is a single-pass sequential 2D DPCM loop (holding only one rolling previous row when `keep_recon = false`). Under `parallel`, single-image workloads parallelize `VisualMask` strip computation (`>= 65,536` pixels), while `optimize_png_bytes_sequential` and batch CLI workers run strictly single-threaded within each image (no nested Rayon fan-out).

## License

Dual-licensed under either:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
