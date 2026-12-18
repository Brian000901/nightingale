use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, Read},
    path::{Component, Path, PathBuf},
    process::Stdio,
};

use flate2::read::GzDecoder;
use tar::Archive as TarArchive;
use zip::ZipArchive;

use crate::vendor::silent_command;

use super::manifest::ArchiveFormat;

/// Validates an archive entry path against zip-slip / tar path traversal:
/// rejects absolute paths, root/drive prefixes, `..` components, NUL bytes,
/// and returns the safe final file name.
pub(crate) fn validate_archive_entry_path(raw_path: &Path) -> Result<String, String> {
    let raw_str = raw_path.to_string_lossy();
    if raw_str.contains('\0') {
        return Err("Archive entry contains NUL byte".to_string());
    }
    if raw_path.is_absolute() {
        return Err(format!(
            "Archive entry uses absolute path (path traversal rejected): {raw_str}"
        ));
    }

    let mut file_name: Option<String> = None;
    for component in raw_path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::ParentDir => {
                return Err(format!(
                    "Archive entry attempts path traversal (rejected): {raw_str}"
                ));
            }
            Component::CurDir => {}
            Component::Normal(part) => {
                file_name = Some(part.to_string_lossy().into_owned());
            }
        }
    }

    file_name.ok_or_else(|| format!("Archive entry has no file name: {raw_str}"))
}

/// Safely extracts ONLY the requested `expected_binaries` from `archive_path`
/// into `dest_dir` (flattened to `dest_dir/<binary_name>`), enforcing
/// zip-slip / path-traversal / symlink protection.
pub(crate) fn extract_expected_binaries(
    archive_path: &Path,
    format: ArchiveFormat,
    expected_binaries: &[&str],
    dest_dir: &Path,
) -> Result<Vec<PathBuf>, String> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed creating staging extract directory: {e}"))?;

    match format {
        ArchiveFormat::RawBinary => {
            let target_name = expected_binaries
                .first()
                .ok_or_else(|| "Manifest missing target binary name".to_string())?;
            let dest = dest_dir.join(target_name);
            fs::copy(archive_path, &dest)
                .map_err(|e| format!("Failed staging binary {target_name}: {e}"))?;
            mark_executable(&dest)?;
            Ok(vec![dest])
        }
        ArchiveFormat::Zip => extract_from_zip(archive_path, expected_binaries, dest_dir),
        ArchiveFormat::TarGz => extract_from_tar_gz(archive_path, expected_binaries, dest_dir),
        ArchiveFormat::TarXz => extract_from_tar_xz(archive_path, expected_binaries, dest_dir),
    }
}

fn extract_from_zip(
    archive_path: &Path,
    expected_binaries: &[&str],
    dest_dir: &Path,
) -> Result<Vec<PathBuf>, String> {
    let file = File::open(archive_path)
        .map_err(|e| format!("Failed opening zip archive {}: {e}", archive_path.display()))?;
    let mut zip = ZipArchive::new(file).map_err(|e| format!("Invalid zip archive: {e}"))?;

    let wanted: HashSet<&str> = expected_binaries.iter().copied().collect();
    let mut extracted = Vec::new();
    let mut found_names = HashSet::new();

    for i in 0..zip.len() {
        let mut entry = zip
            .by_index(i)
            .map_err(|e| format!("Failed reading zip entry #{i}: {e}"))?;

        if entry.is_dir() {
            continue;
        }

        // Validate EVERY entry path so malicious archives fail fast even on non-target entries.
        let entry_path = entry
            .enclosed_name()
            .ok_or_else(|| format!("Zip entry attempts path traversal: {}", entry.name()))?;
        let base_name = validate_archive_entry_path(&entry_path)?;

        if entry.is_symlink() {
            if wanted.contains(base_name.as_str()) {
                return Err(format!(
                    "Archive entry for {base_name} is a symlink (rejected)"
                ));
            }
            continue;
        }

        if wanted.contains(base_name.as_str()) && !found_names.contains(&base_name) {
            let dest = dest_dir.join(&base_name);
            let mut out = File::create(&dest)
                .map_err(|e| format!("Failed creating extracted file {base_name}: {e}"))?;
            io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Failed extracting {base_name} from zip: {e}"))?;
            out.sync_all()
                .map_err(|e| format!("Failed syncing extracted file {base_name}: {e}"))?;
            mark_executable(&dest)?;
            found_names.insert(base_name);
            extracted.push(dest);
        }
    }

    verify_all_expected_found(expected_binaries, &found_names)?;
    Ok(extracted)
}

fn extract_from_tar_reader<R: Read>(
    reader: R,
    expected_binaries: &[&str],
    dest_dir: &Path,
) -> Result<Vec<PathBuf>, String> {
    let mut archive = TarArchive::new(reader);
    let wanted: HashSet<&str> = expected_binaries.iter().copied().collect();
    let mut extracted = Vec::new();
    let mut found_names = HashSet::new();

    let entries = archive
        .entries()
        .map_err(|e| format!("Failed reading tar stream: {e}"))?;

    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| format!("Failed reading tar entry: {e}"))?;
        let entry_type = entry.header().entry_type();
        let entry_path = entry
            .path()
            .map_err(|e| format!("Invalid tar entry path: {e}"))?
            .into_owned();

        if entry_type.is_dir() {
            continue;
        }

        // Reject path traversal on every entry.
        let base_name = validate_archive_entry_path(&entry_path)?;

        if entry_type.is_symlink() || entry_type.is_hard_link() {
            if wanted.contains(base_name.as_str()) {
                return Err(format!(
                    "Tar archive entry for {base_name} is a link (rejected)"
                ));
            }
            continue;
        }

        if !entry_type.is_file() {
            continue;
        }

        if wanted.contains(base_name.as_str()) && !found_names.contains(&base_name) {
            let dest = dest_dir.join(&base_name);
            let mut out = File::create(&dest)
                .map_err(|e| format!("Failed creating extracted file {base_name}: {e}"))?;
            io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Failed extracting {base_name} from tar: {e}"))?;
            out.sync_all()
                .map_err(|e| format!("Failed syncing extracted file {base_name}: {e}"))?;
            mark_executable(&dest)?;
            found_names.insert(base_name);
            extracted.push(dest);
        }
    }

    verify_all_expected_found(expected_binaries, &found_names)?;
    Ok(extracted)
}

fn extract_from_tar_gz(
    archive_path: &Path,
    expected_binaries: &[&str],
    dest_dir: &Path,
) -> Result<Vec<PathBuf>, String> {
    let file = File::open(archive_path)
        .map_err(|e| format!("Failed opening tar.gz {}: {e}", archive_path.display()))?;
    let gz = GzDecoder::new(file);
    extract_from_tar_reader(gz, expected_binaries, dest_dir)
}

fn extract_from_tar_xz(
    archive_path: &Path,
    expected_binaries: &[&str],
    dest_dir: &Path,
) -> Result<Vec<PathBuf>, String> {
    // Stream-decompress xz via system `xz -dc` into Rust's `tar::Archive` so
    // the OS `tar` binary never touches the filesystem directly and every entry
    // is validated by `validate_archive_entry_path`.
    let mut child = silent_command("xz")
        .arg("-dc")
        .arg("--")
        .arg(archive_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed launching xz decompressor: {e}"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Failed capturing xz stdout".to_string())?;

    let extract_res = extract_from_tar_reader(stdout, expected_binaries, dest_dir);
    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting on xz decompressor: {e}"))?;

    extract_res?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("xz decompression failed: {}", stderr.trim()));
    }
    Ok(expected_binaries
        .iter()
        .map(|name| dest_dir.join(name))
        .collect())
}

fn verify_all_expected_found(
    expected_binaries: &[&str],
    found_names: &HashSet<String>,
) -> Result<(), String> {
    for expected in expected_binaries {
        if !found_names.contains(*expected) {
            return Err(format!(
                "Expected binary '{expected}' was not found in downloaded archive"
            ));
        }
    }
    Ok(())
}

pub(crate) fn mark_executable(_path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(_path, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("Failed setting executable permissions: {e}"))?;
    }
    Ok(())
}
