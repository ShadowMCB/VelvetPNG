#![forbid(unsafe_code)]

use clap::{ArgAction, Parser, ValueEnum};
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use velvetpng::{
    OptimizationReport, OptimizeConfig, Preset, metadata::PNG_SIGNATURE, optimize_png_bytes,
    optimize_png_bytes_sequential,
};

/// Upper bound on encoded PNG input bytes read from stdin or disk before decode validation.
const MAX_INPUT_BYTES: u64 = 512 * 1024 * 1024;

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPreset {
    Lossless,
    Archival,
    Balanced,
    Compact,
}

impl From<CliPreset> for Preset {
    fn from(value: CliPreset) -> Self {
        match value {
            CliPreset::Lossless => Preset::Lossless,
            CliPreset::Archival => Preset::Archival,
            CliPreset::Balanced => Preset::Balanced,
            CliPreset::Compact => Preset::Compact,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "velvetpng",
    version,
    about = "Perceptual near-lossless truecolor PNG optimizer"
)]
struct Cli {
    /// Input PNG file(s). Use '-' to read from stdin and write to stdout.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// Output path (valid only with a single input). Use '-' to write to stdout.
    #[arg(short, long, value_name = "PATH")]
    output: Option<PathBuf>,

    /// Quality preset (conflicts with --quality).
    #[arg(long, value_enum, conflicts_with = "quality")]
    preset: Option<CliPreset>,

    /// Explicit quality level in 0..=100 (0 = lossless).
    #[arg(short, long, value_name = "0..=100")]
    quality: Option<u8>,

    /// Zlib compression level in 1..=9.
    #[arg(short, long, default_value_t = 6, value_name = "1..=9")]
    level: u8,

    /// Strip non-color ancillary metadata chunks.
    #[arg(long)]
    strip: bool,

    /// Preserve RGB/grayscale values under fully transparent pixels (alpha == 0).
    #[arg(long)]
    keep_hidden_alpha: bool,

    /// Keep the original PNG unchanged when optimization does not shrink it (default; conflicts with --force).
    #[arg(long, action = ArgAction::SetTrue, conflicts_with = "force")]
    skip_if_larger: bool,

    /// Force writing output even when it is larger than or equal to the input.
    #[arg(long)]
    force: bool,

    /// Print per-file diagnostics to stderr.
    #[arg(short, long)]
    verbose: bool,

    /// Number of worker threads (parallelizes VisualMask strips on single images >= 65,536 px and files in batch mode; must be >= 1).
    #[arg(short, long, value_name = "N")]
    jobs: Option<usize>,
}

fn build_config(cli: &Cli) -> Result<OptimizeConfig, String> {
    if let Some(q) = cli.quality
        && q > 100
    {
        return Err(format!("invalid --quality value {q}: must be in 0..=100"));
    }
    if !(1..=9).contains(&cli.level) {
        return Err(format!(
            "invalid --level value {}: must be in 1..=9",
            cli.level
        ));
    }
    if cli.jobs == Some(0) {
        return Err("--jobs must be >= 1".to_string());
    }

    let mut cfg = if let Some(q) = cli.quality {
        OptimizeConfig::with_quality(q)
    } else {
        let preset: Preset = cli.preset.unwrap_or(CliPreset::Balanced).into();
        OptimizeConfig::from_preset(preset)
    };
    cfg.compression_level = cli.level;
    cfg.keep_metadata = !cli.strip;
    // Keep lossless mode strictly bit-exact (including hidden RGB under alpha == 0).
    cfg.clear_hidden_alpha = if cli.keep_hidden_alpha {
        false
    } else {
        cfg.quality != 0
    };
    cfg.skip_if_larger = cli.skip_if_larger || !cli.force;
    Ok(cfg)
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    #[cfg(unix)]
    if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b))
        && ma.dev() == mb.dev()
        && ma.ino() == mb.ino()
    {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn deduplicate_inputs(inputs: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(inputs.len());
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();
    #[cfg(unix)]
    let mut seen_inodes: HashSet<(u64, u64)> = HashSet::new();

    for path in inputs {
        // Use `symlink_metadata` so symlinks are never collapsed onto their targets (which would
        // silently drop the real target while failing on the refused symlink).
        #[cfg(unix)]
        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                if seen_paths.insert(path.clone()) {
                    out.push(path.clone());
                }
                continue;
            }
            if !seen_inodes.insert((meta.dev(), meta.ino())) {
                continue;
            }
            if let Ok(canon) = fs::canonicalize(path) {
                seen_paths.insert(canon);
            }
            out.push(path.clone());
            continue;
        }

        let key = fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        if seen_paths.insert(key) {
            out.push(path.clone());
        }
    }
    out
}

fn read_bounded_bytes<R: Read>(mut reader: R, label: &str) -> Result<Vec<u8>, String> {
    let mut sig = [0u8; 8];
    let mut got = 0usize;
    while got < sig.len() {
        let n = reader
            .read(&mut sig[got..])
            .map_err(|e| format!("failed to read {label}: {e}"))?;
        if n == 0 {
            return Err(format!(
                "failed to optimize {label}: missing or invalid PNG signature"
            ));
        }
        got += n;
    }
    if sig != PNG_SIGNATURE {
        return Err(format!(
            "failed to optimize {label}: missing or invalid PNG signature"
        ));
    }

    let remaining_cap = MAX_INPUT_BYTES - sig.len() as u64;
    let mut buf = Vec::with_capacity(sig.len());
    buf.extend_from_slice(&sig);
    reader
        .take(remaining_cap.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {label}: {e}"))?;
    if buf.len() as u64 > MAX_INPUT_BYTES {
        return Err(format!(
            "failed to read {label}: input exceeds maximum allowed size ({MAX_INPUT_BYTES} bytes)"
        ));
    }
    Ok(buf)
}

fn read_input_bounded(input_path: &Path) -> Result<Vec<u8>, String> {
    if input_path.as_os_str() == "-" {
        return read_bounded_bytes(io::stdin().lock(), "<stdin>");
    }
    let file = fs::File::open(input_path)
        .map_err(|e| format!("failed to read {}: {e}", input_path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to stat {}: {e}", input_path.display()))?;
    if meta.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "failed to read {}: file size ({} bytes) exceeds maximum allowed ({MAX_INPUT_BYTES} bytes)",
            input_path.display(),
            meta.len()
        ));
    }
    read_bounded_bytes(file, &input_path.display().to_string())
}

fn write_file_atomic(dest: &Path, bytes: &[u8]) -> io::Result<()> {
    // Refuse to follow existing symlinks to avoid overwriting arbitrary target files.
    let existing_perms = match fs::symlink_metadata(dest) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("refusing to overwrite symlink '{}'", dest.display()),
            ));
        }
        Ok(meta) if meta.is_file() => Some(meta.permissions()),
        _ => None,
    };

    let parent = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let pid = std::process::id();

    let (tmp_path, mut tmp_file) = loop {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        // Short constant name prevents ENAMETOOLONG on filenames near NAME_MAX (255 bytes).
        let candidate = parent.join(format!(".velvetpng.{pid}.{seq}.tmp"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if let Some(ref perms) = existing_perms {
            // Apply target permissions at creation time to avoid a world-readable window.
            opts.mode(perms.mode() & 0o777);
        } else {
            // New files respect process umask (standard 0o666 creation mode).
            opts.mode(0o666);
        }
        match opts.open(&candidate) {
            Ok(file) => break (candidate, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };

    let write_res = (|| -> io::Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.flush()?;
        if let Some(perms) = existing_perms {
            #[cfg(unix)]
            {
                let masked = fs::Permissions::from_mode(perms.mode() & 0o777);
                tmp_file.set_permissions(masked)?;
            }
            #[cfg(not(unix))]
            {
                tmp_file.set_permissions(perms)?;
            }
        }
        tmp_file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(tmp_file);

    if let Err(err) = fs::rename(&tmp_path, dest) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn print_report(label: &str, report: &OptimizationReport) {
    if report.skipped_larger {
        eprintln!(
            "{label}: {} -> {} bytes (+0.0%) [{}x{} {:?}, {:.1} ms] (kept original)",
            report.original_bytes,
            report.output_bytes,
            report.width,
            report.height,
            report.input_layout,
            report.elapsed_ms,
        );
    } else {
        eprintln!(
            "{label}: {} -> {} bytes ({:+.1}%) [{}x{} {:?}->{:?}, zeros={:.1}%, syms={}, {:.1} ms]",
            report.original_bytes,
            report.output_bytes,
            report.savings_percent(),
            report.width,
            report.height,
            report.input_layout,
            report.output_layout,
            report.zero_residual_pct,
            report.unique_filtered_symbols,
            report.elapsed_ms,
        );
    }
}

fn process_single(
    input_path: &Path,
    output_path: Option<&Path>,
    config: &OptimizeConfig,
    verbose: bool,
    single_threaded: bool,
) -> Result<(), String> {
    let is_stdin = input_path.as_os_str() == "-";
    let write_to_stdout = match output_path {
        Some(p) => p.as_os_str() == "-",
        None => is_stdin,
    };

    // Refuse symlink destinations up front — before reading/optimizing and regardless of
    // whether `skip_if_larger` would later short-circuit writing.
    if !write_to_stdout {
        let dest = output_path.unwrap_or(input_path);
        if let Ok(meta) = fs::symlink_metadata(dest)
            && meta.file_type().is_symlink()
        {
            return Err(format!("refusing to overwrite symlink '{}'", dest.display()));
        }
    }

    let input_bytes = read_input_bounded(input_path)?;

    let (output_bytes, report) = if single_threaded {
        optimize_png_bytes_sequential(&input_bytes, config)
    } else {
        optimize_png_bytes(&input_bytes, config)
    }
    .map_err(|e| format!("failed to optimize {}: {e}", input_path.display()))?;

    if write_to_stdout {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(&output_bytes)
            .map_err(|e| format!("failed to write stdout: {e}"))?;
        stdout
            .flush()
            .map_err(|e| format!("failed to flush stdout: {e}"))?;
    } else {
        let dest = output_path.unwrap_or(input_path);
        let same_file = !is_stdin && paths_refer_to_same_file(dest, input_path);
        if !report.skipped_larger || !same_file {
            write_file_atomic(dest, &output_bytes)
                .map_err(|e| format!("failed to write {}: {e}", dest.display()))?;
        }
    }

    if verbose {
        let label = if is_stdin {
            "<stdin>".to_string()
        } else {
            input_path.display().to_string()
        };
        print_report(&label, &report);
    }

    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    if cli.output.is_some() && cli.inputs.len() > 1 {
        eprintln!("error: --output can only be used with a single input file");
        return ExitCode::from(2);
    }

    if cli.inputs.len() > 1 && cli.inputs.iter().any(|p| p.as_os_str() == "-") {
        eprintln!("error: stdin ('-') cannot be combined with multiple input files");
        return ExitCode::from(2);
    }

    let config = match build_config(&cli) {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    if cli.inputs.len() == 1 {
        let run_one = || {
            let force_seq = cli.jobs == Some(1);
            process_single(
                &cli.inputs[0],
                cli.output.as_deref(),
                &config,
                cli.verbose,
                force_seq,
            )
        };
        let res = if let Some(jobs) = cli.jobs {
            match rayon::ThreadPoolBuilder::new().num_threads(jobs).build() {
                Ok(pool) => pool.install(run_one),
                Err(err) => {
                    eprintln!("error: failed to configure thread pool: {err}");
                    return ExitCode::from(1);
                }
            }
        } else {
            run_one()
        };
        return match res {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::from(1)
            }
        };
    }

    let unique_inputs = deduplicate_inputs(&cli.inputs);
    let run_batch = || -> (usize, usize) {
        let active_threads = rayon::current_num_threads();
        // Avoid nested intra-row Rayon fan-out when outer file parallelism already fills workers.
        let single_threaded_per_file = unique_inputs.len() >= active_threads;
        let results: Vec<Result<(), String>> = unique_inputs
            .par_iter()
            .map(|path| process_single(path, None, &config, cli.verbose, single_threaded_per_file))
            .collect();
        let mut succeeded = 0usize;
        let mut failed = 0usize;
        for res in results {
            match res {
                Ok(()) => succeeded += 1,
                Err(err) => {
                    eprintln!("error: {err}");
                    failed += 1;
                }
            }
        }
        (succeeded, failed)
    };

    let (succeeded, failed) = if let Some(jobs) = cli.jobs {
        match rayon::ThreadPoolBuilder::new().num_threads(jobs).build() {
            Ok(pool) => pool.install(run_batch),
            Err(err) => {
                eprintln!("error: failed to configure thread pool: {err}");
                return ExitCode::from(1);
            }
        }
    } else {
        run_batch()
    };

    match (succeeded, failed) {
        (_, 0) => ExitCode::SUCCESS,
        (0, _) => ExitCode::from(1),
        (_, _) => ExitCode::from(4),
    }
}
