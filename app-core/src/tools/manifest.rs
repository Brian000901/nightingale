use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Managed external tools used across Nightingale (online import, JS runtime,
/// audio/video transcoding, analyzer, and image sanitization).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    YtDlp,
    Ffmpeg,
    Ffprobe,
    Deno,
}

impl ToolKind {
    pub const ALL: [Self; 4] = [Self::YtDlp, Self::Ffmpeg, Self::Ffprobe, Self::Deno];

    pub const fn id(self) -> &'static str {
        match self {
            Self::YtDlp => "yt_dlp",
            Self::Ffmpeg => "ffmpeg",
            Self::Ffprobe => "ffprobe",
            Self::Deno => "deno",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::YtDlp => "yt-dlp",
            Self::Ffmpeg => "FFmpeg",
            Self::Ffprobe => "FFprobe",
            Self::Deno => "Deno",
        }
    }

    /// Logical storage package directory under `<app-data>/tools/<pkg>/<version>/`.
    /// On Windows and Linux, `ffmpeg` and `ffprobe` are shipped in the same
    /// static archive, so they share the `ffmpeg` package directory. On macOS,
    /// `evermeet.cx` publishes `ffmpeg` and `ffprobe` as separate archives.
    pub fn storage_package_for(self, os: &str) -> &'static str {
        match (self, os) {
            (Self::YtDlp, _) => "yt-dlp",
            (Self::Ffmpeg, _) => "ffmpeg",
            (Self::Ffprobe, "macos") => "ffprobe",
            (Self::Ffprobe, _) => "ffmpeg",
            (Self::Deno, _) => "deno",
        }
    }

    pub fn binary_name_for(self, os: &str) -> &'static str {
        match (self, os) {
            (Self::YtDlp, "windows") => "yt-dlp.exe",
            (Self::YtDlp, _) => "yt-dlp",
            (Self::Ffmpeg, "windows") => "ffmpeg.exe",
            (Self::Ffmpeg, _) => "ffmpeg",
            (Self::Ffprobe, "windows") => "ffprobe.exe",
            (Self::Ffprobe, _) => "ffprobe",
            (Self::Deno, "windows") => "deno.exe",
            (Self::Deno, _) => "deno",
        }
    }

    pub const fn version_arg(self) -> &'static str {
        match self {
            Self::YtDlp | Self::Deno => "--version",
            Self::Ffmpeg | Self::Ffprobe => "-version",
        }
    }

    pub const fn env_var_name(self) -> &'static str {
        match self {
            Self::YtDlp => "NIGHTINGALE_YT_DLP_PATH",
            Self::Ffmpeg => "NIGHTINGALE_FFMPEG_PATH",
            Self::Ffprobe => "NIGHTINGALE_FFPROBE_PATH",
            Self::Deno => "NIGHTINGALE_DENO_PATH",
        }
    }

    /// Explains what still works when this tool is unavailable.
    pub const fn offline_fallback_note(self) -> &'static str {
        match self {
            Self::YtDlp => {
                "Local library browsing, playback, and already-imported songs still work without yt-dlp."
            }
            Self::Ffmpeg => {
                "Local library browsing and already-analyzed MP3 playback still work without FFmpeg; online merging, transcoding, key/tempo shifting, and analysis require FFmpeg."
            }
            Self::Ffprobe => {
                "Local library browsing and playback still work without FFprobe; media stream inspection requires FFprobe."
            }
            Self::Deno => {
                "Local library playback and Bilibili imports still work without Deno; YouTube imports may miss formats or fail JS challenges."
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchiveFormat {
    RawBinary,
    Zip,
    TarXz,
    TarGz,
}

/// Pinned download specification for a single tool on a single OS/arch target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolAssetSpec {
    pub tool: ToolKind,
    pub package_name: &'static str,
    pub version: String,
    pub url: String,
    /// Lowercase 64-char hex SHA-256 checksum verified from official release
    /// metadata. `None` means upstream did not publish a SHA-256 digest in
    /// release metadata; the installer refuses to execute any unverified binary.
    pub sha256: Option<String>,
    pub archive_format: ArchiveFormat,
    /// Filenames to extract from the archive (or rename the raw binary to).
    pub extract_binaries: Vec<&'static str>,
    pub source_name: &'static str,
    pub release_page: &'static str,
}

// ─── Pinned Release Versions & Verified SHA-256 Checksums ───────────────────
//
// Updating a pinned version or adding a newly verified checksum is a single
// constant edit below.

pub const PINNED_YT_DLP_VERSION: &str = "2026.12.12";
pub const PINNED_DENO_VERSION: &str = "v2.9.9";
pub const PINNED_FFMPEG_WIN_LINUX_VERSION: &str = "autobuild-2026-12-17-19-04";
const PINNED_FFMPEG_WIN_LINUX_TAG_PREFIX: &str = "ffmpeg-N-130113-g19ca7cf527";
pub const PINNED_FFMPEG_MACOS_VERSION: &str = "9.1";

// evermeet.cx publishes PGP `.sig` signatures (`0x1A660874`) rather than SHA-256
// checksums in its release JSON metadata. Do NOT invent checksums: leave as
// `None` until verified against the PGP signature, then replace with
// `Some("<64-hex-sha256>")` (one-line update).
const MACOS_EVERMEET_FFMPEG_SHA256: Option<&str> = None;
const MACOS_EVERMEET_FFPROBE_SHA256: Option<&str> = None;

/// Returns the pinned manifest entry for `(tool, os, arch)` if the platform is
/// supported.
pub fn pinned_asset_for(tool: ToolKind, os: &str, arch: &str) -> Option<ToolAssetSpec> {
    match tool {
        ToolKind::YtDlp => pinned_yt_dlp(os, arch),
        ToolKind::Deno => pinned_deno(os, arch),
        ToolKind::Ffmpeg => pinned_ffmpeg(os, arch),
        ToolKind::Ffprobe => pinned_ffprobe(os, arch),
    }
}

pub fn pinned_asset_for_current_platform(tool: ToolKind) -> Option<ToolAssetSpec> {
    pinned_asset_for(tool, std::env::consts::OS, std::env::consts::ARCH)
}

fn pinned_yt_dlp(os: &str, arch: &str) -> Option<ToolAssetSpec> {
    let (asset_name, sha256) = match (os, arch) {
        ("windows", "x86_64") => (
            "yt-dlp.exe",
            "4ecf269cf8d492df9a1e5c8b52658a2b531bb18cb7739045229707fa3d8c76b6",
        ),
        ("windows", "aarch64") => (
            "yt-dlp_arm64.exe",
            "3d672ebda85418e572033f6239c9f93f1c93b0db4f85460a84e62333e3e2a229",
        ),
        ("linux", "x86_64") => (
            "yt-dlp_linux",
            "57fb976d662123be366065e364f0f4a8924007c2988c7b1ca3b309201333cc7a",
        ),
        ("linux", "aarch64") => (
            "yt-dlp_linux_aarch64",
            "13bfe554bc33a4c476a57f95484ddc3003a67d57381002ce2193005b84cbb81a",
        ),
        // yt-dlp_macos is a universal2 binary covering both x86_64 and aarch64.
        ("macos", "x86_64" | "aarch64") => (
            "yt-dlp_macos",
            "1f5896e8d8f6a29c97ce1b9831923284cbe852d086a52b9d7286065e5bbed619",
        ),
        _ => return None,
    };

    Some(ToolAssetSpec {
        tool: ToolKind::YtDlp,
        package_name: ToolKind::YtDlp.storage_package_for(os),
        version: PINNED_YT_DLP_VERSION.to_string(),
        url: format!(
            "https://github.com/yt-dlp/yt-dlp/releases/download/{PINNED_YT_DLP_VERSION}/{asset_name}"
        ),
        sha256: Some(sha256.to_string()),
        archive_format: ArchiveFormat::RawBinary,
        extract_binaries: vec![ToolKind::YtDlp.binary_name_for(os)],
        source_name: "yt-dlp/yt-dlp (GitHub Releases)",
        release_page: "https://github.com/yt-dlp/yt-dlp/releases",
    })
}

fn pinned_deno(os: &str, arch: &str) -> Option<ToolAssetSpec> {
    let (asset_name, sha256) = match (os, arch) {
        ("windows", "x86_64") => (
            "deno-x86_64-pc-windows-msvc.zip",
            "efdeb5d780faba02b4af2dddaaae6b360c188f97f0e43774df56e0240b7aeade",
        ),
        ("windows", "aarch64") => (
            "deno-aarch64-pc-windows-msvc.zip",
            "ff26a561821d20dde72a982a69d5db2dfc70cec75abdfdf620666f4f076d9d41",
        ),
        ("linux", "x86_64") => (
            "deno-x86_64-unknown-linux-gnu.zip",
            "96d071a7efe3104f3aab665ea4cfd7be8268a9b0e1ecdb4648b0108da91dd909",
        ),
        ("linux", "aarch64") => (
            "deno-aarch64-unknown-linux-gnu.zip",
            "038787cef2029b4c8260abfea17bbfd7b7af2d62e023d4d629d0006848c36df1",
        ),
        ("macos", "x86_64") => (
            "deno-x86_64-apple-darwin.zip",
            "a9b39ef1fb1839eb3a5c37573f3967ce43be4ea0cc0592cacec7a924b2f9e6cb",
        ),
        ("macos", "aarch64") => (
            "deno-aarch64-apple-darwin.zip",
            "09a92f9c78ae8f6215631156dd5585f038aa81f9e20d185d6f8a7dcfe925e17f",
        ),
        _ => return None,
    };

    Some(ToolAssetSpec {
        tool: ToolKind::Deno,
        package_name: ToolKind::Deno.storage_package_for(os),
        version: PINNED_DENO_VERSION.to_string(),
        url: format!(
            "https://github.com/denoland/deno/releases/download/{PINNED_DENO_VERSION}/{asset_name}"
        ),
        sha256: Some(sha256.to_string()),
        archive_format: ArchiveFormat::Zip,
        extract_binaries: vec![ToolKind::Deno.binary_name_for(os)],
        source_name: "denoland/deno (GitHub Releases)",
        release_page: "https://github.com/denoland/deno/releases",
    })
}

fn pinned_ffmpeg(os: &str, arch: &str) -> Option<ToolAssetSpec> {
    match (os, arch) {
        ("windows", "x86_64") => Some(ToolAssetSpec {
            tool: ToolKind::Ffmpeg,
            package_name: ToolKind::Ffmpeg.storage_package_for(os),
            version: PINNED_FFMPEG_WIN_LINUX_VERSION.to_string(),
            url: format!(
                "https://github.com/yt-dlp/FFmpeg-Builds/releases/download/{PINNED_FFMPEG_WIN_LINUX_VERSION}/{PINNED_FFMPEG_WIN_LINUX_TAG_PREFIX}-win64-gpl.zip"
            ),
            sha256: Some(
                "f87064c6b571a9950dd8bd15495d69e200b69337c84de8b103fd7341d344afbe".to_string(),
            ),
            archive_format: ArchiveFormat::Zip,
            extract_binaries: vec!["ffmpeg.exe", "ffprobe.exe"],
            source_name: "yt-dlp/FFmpeg-Builds (GitHub Releases, GPL static w/ librubberband)",
            release_page: "https://github.com/yt-dlp/FFmpeg-Builds/releases",
        }),
        ("windows", "aarch64") => Some(ToolAssetSpec {
            tool: ToolKind::Ffmpeg,
            package_name: ToolKind::Ffmpeg.storage_package_for(os),
            version: PINNED_FFMPEG_WIN_LINUX_VERSION.to_string(),
            url: format!(
                "https://github.com/yt-dlp/FFmpeg-Builds/releases/download/{PINNED_FFMPEG_WIN_LINUX_VERSION}/{PINNED_FFMPEG_WIN_LINUX_TAG_PREFIX}-winarm64-gpl.zip"
            ),
            sha256: Some(
                "0e3f05f1596ddc9ae90b89b0b6658f6e57b7684f5749434db521d9a4c8408e77".to_string(),
            ),
            archive_format: ArchiveFormat::Zip,
            extract_binaries: vec!["ffmpeg.exe", "ffprobe.exe"],
            source_name: "yt-dlp/FFmpeg-Builds (GitHub Releases, GPL static w/ librubberband)",
            release_page: "https://github.com/yt-dlp/FFmpeg-Builds/releases",
        }),
        ("linux", "x86_64") => Some(ToolAssetSpec {
            tool: ToolKind::Ffmpeg,
            package_name: ToolKind::Ffmpeg.storage_package_for(os),
            version: PINNED_FFMPEG_WIN_LINUX_VERSION.to_string(),
            url: format!(
                "https://github.com/yt-dlp/FFmpeg-Builds/releases/download/{PINNED_FFMPEG_WIN_LINUX_VERSION}/{PINNED_FFMPEG_WIN_LINUX_TAG_PREFIX}-linux64-gpl.tar.xz"
            ),
            sha256: Some(
                "6b87c43365648aa323e6a502624c5ed3327e8b46dddf294c18f8bb0fa23c1ff4".to_string(),
            ),
            archive_format: ArchiveFormat::TarXz,
            extract_binaries: vec!["ffmpeg", "ffprobe"],
            source_name: "yt-dlp/FFmpeg-Builds (GitHub Releases, GPL static w/ librubberband)",
            release_page: "https://github.com/yt-dlp/FFmpeg-Builds/releases",
        }),
        ("linux", "aarch64") => Some(ToolAssetSpec {
            tool: ToolKind::Ffmpeg,
            package_name: ToolKind::Ffmpeg.storage_package_for(os),
            version: PINNED_FFMPEG_WIN_LINUX_VERSION.to_string(),
            url: format!(
                "https://github.com/yt-dlp/FFmpeg-Builds/releases/download/{PINNED_FFMPEG_WIN_LINUX_VERSION}/{PINNED_FFMPEG_WIN_LINUX_TAG_PREFIX}-linuxarm64-gpl.tar.xz"
            ),
            sha256: Some(
                "f125763e44641dc7d4b05a71c9eb2224237a300ae8a3441acd0a4ab676bf422c".to_string(),
            ),
            archive_format: ArchiveFormat::TarXz,
            extract_binaries: vec!["ffmpeg", "ffprobe"],
            source_name: "yt-dlp/FFmpeg-Builds (GitHub Releases, GPL static w/ librubberband)",
            release_page: "https://github.com/yt-dlp/FFmpeg-Builds/releases",
        }),
        ("macos", "x86_64" | "aarch64") => Some(ToolAssetSpec {
            tool: ToolKind::Ffmpeg,
            package_name: ToolKind::Ffmpeg.storage_package_for(os),
            version: PINNED_FFMPEG_MACOS_VERSION.to_string(),
            url: format!("https://evermeet.cx/ffmpeg/ffmpeg-{PINNED_FFMPEG_MACOS_VERSION}.zip"),
            sha256: MACOS_EVERMEET_FFMPEG_SHA256.map(str::to_string),
            archive_format: ArchiveFormat::Zip,
            extract_binaries: vec!["ffmpeg"],
            source_name: "evermeet.cx (macOS static FFmpeg release)",
            release_page: "https://evermeet.cx/ffmpeg/",
        }),
        _ => None,
    }
}

fn pinned_ffprobe(os: &str, arch: &str) -> Option<ToolAssetSpec> {
    if os == "macos" && matches!(arch, "x86_64" | "aarch64") {
        return Some(ToolAssetSpec {
            tool: ToolKind::Ffprobe,
            package_name: ToolKind::Ffprobe.storage_package_for(os),
            version: PINNED_FFMPEG_MACOS_VERSION.to_string(),
            url: format!("https://evermeet.cx/ffmpeg/ffprobe-{PINNED_FFMPEG_MACOS_VERSION}.zip"),
            sha256: MACOS_EVERMEET_FFPROBE_SHA256.map(str::to_string),
            archive_format: ArchiveFormat::Zip,
            extract_binaries: vec!["ffprobe"],
            source_name: "evermeet.cx (macOS static FFprobe release)",
            release_page: "https://evermeet.cx/ffmpeg/",
        });
    }
    // On Windows and Linux, ffprobe is bundled inside the same yt-dlp/FFmpeg-Builds archive.
    pinned_ffmpeg(os, arch)
}

/// Validates that a download URL uses HTTPS (or loopback HTTP in tests only).
pub fn validate_download_url(url_str: &str, allow_loopback_http: bool) -> Result<(), String> {
    let parsed = url::Url::parse(url_str).map_err(|e| format!("Invalid download URL: {e}"))?;
    match parsed.scheme() {
        "https" => Ok(()),
        "http" if allow_loopback_http => {
            let is_loopback = matches!(
                parsed.host_str(),
                Some("127.0.0.1" | "localhost" | "::1" | "[::1]")
            );
            if is_loopback {
                Ok(())
            } else {
                Err("Only HTTPS download URLs are permitted".to_string())
            }
        }
        other => Err(format!(
            "Insecure download scheme '{other}' rejected; HTTPS is required"
        )),
    }
}

/// Validates a 64-character lowercase hexadecimal SHA-256 string.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parses a GitHub Releases API JSON response into a verified `ToolAssetSpec`
/// for `(tool, os, arch)` if the release includes an official `sha256:` asset
/// digest.
pub fn parse_github_release_asset(
    tool: ToolKind,
    os: &str,
    arch: &str,
    release_json: &serde_json::Value,
) -> Option<ToolAssetSpec> {
    let tag = release_json.get("tag_name")?.as_str()?.trim();
    if tag.is_empty() || tag == "latest" {
        return None;
    }
    let assets = release_json.get("assets")?.as_array()?;

    type AssetRule = (
        Box<dyn Fn(&str) -> bool>,
        ArchiveFormat,
        Vec<&'static str>,
        &'static str,
        &'static str,
    );
    let (matcher, archive_format, extract_binaries, source_name, release_page): AssetRule =
        match (tool, os, arch) {
            (ToolKind::YtDlp, "windows", "x86_64") => (
                Box::new(|n| n == "yt-dlp.exe"),
                ArchiveFormat::RawBinary,
                vec!["yt-dlp.exe"],
                "yt-dlp/yt-dlp (GitHub Releases)",
                "https://github.com/yt-dlp/yt-dlp/releases",
            ),
            (ToolKind::YtDlp, "windows", "aarch64") => (
                Box::new(|n| n == "yt-dlp_arm64.exe"),
                ArchiveFormat::RawBinary,
                vec!["yt-dlp.exe"],
                "yt-dlp/yt-dlp (GitHub Releases)",
                "https://github.com/yt-dlp/yt-dlp/releases",
            ),
            (ToolKind::YtDlp, "linux", "x86_64") => (
                Box::new(|n| n == "yt-dlp_linux"),
                ArchiveFormat::RawBinary,
                vec!["yt-dlp"],
                "yt-dlp/yt-dlp (GitHub Releases)",
                "https://github.com/yt-dlp/yt-dlp/releases",
            ),
            (ToolKind::YtDlp, "linux", "aarch64") => (
                Box::new(|n| n == "yt-dlp_linux_aarch64"),
                ArchiveFormat::RawBinary,
                vec!["yt-dlp"],
                "yt-dlp/yt-dlp (GitHub Releases)",
                "https://github.com/yt-dlp/yt-dlp/releases",
            ),
            (ToolKind::YtDlp, "macos", "x86_64" | "aarch64") => (
                Box::new(|n| n == "yt-dlp_macos"),
                ArchiveFormat::RawBinary,
                vec!["yt-dlp"],
                "yt-dlp/yt-dlp (GitHub Releases)",
                "https://github.com/yt-dlp/yt-dlp/releases",
            ),
            (ToolKind::Deno, "windows", "x86_64") => (
                Box::new(|n| n == "deno-x86_64-pc-windows-msvc.zip"),
                ArchiveFormat::Zip,
                vec!["deno.exe"],
                "denoland/deno (GitHub Releases)",
                "https://github.com/denoland/deno/releases",
            ),
            (ToolKind::Deno, "windows", "aarch64") => (
                Box::new(|n| n == "deno-aarch64-pc-windows-msvc.zip"),
                ArchiveFormat::Zip,
                vec!["deno.exe"],
                "denoland/deno (GitHub Releases)",
                "https://github.com/denoland/deno/releases",
            ),
            (ToolKind::Deno, "linux", "x86_64") => (
                Box::new(|n| n == "deno-x86_64-unknown-linux-gnu.zip"),
                ArchiveFormat::Zip,
                vec!["deno"],
                "denoland/deno (GitHub Releases)",
                "https://github.com/denoland/deno/releases",
            ),
            (ToolKind::Deno, "linux", "aarch64") => (
                Box::new(|n| n == "deno-aarch64-unknown-linux-gnu.zip"),
                ArchiveFormat::Zip,
                vec!["deno"],
                "denoland/deno (GitHub Releases)",
                "https://github.com/denoland/deno/releases",
            ),
            (ToolKind::Deno, "macos", "x86_64") => (
                Box::new(|n| n == "deno-x86_64-apple-darwin.zip"),
                ArchiveFormat::Zip,
                vec!["deno"],
                "denoland/deno (GitHub Releases)",
                "https://github.com/denoland/deno/releases",
            ),
            (ToolKind::Deno, "macos", "aarch64") => (
                Box::new(|n| n == "deno-aarch64-apple-darwin.zip"),
                ArchiveFormat::Zip,
                vec!["deno"],
                "denoland/deno (GitHub Releases)",
                "https://github.com/denoland/deno/releases",
            ),
            (ToolKind::Ffmpeg | ToolKind::Ffprobe, "windows", "x86_64") => (
                Box::new(|n| n.ends_with("-win64-gpl.zip") && !n.contains("-shared")),
                ArchiveFormat::Zip,
                vec!["ffmpeg.exe", "ffprobe.exe"],
                "yt-dlp/FFmpeg-Builds (GitHub Releases, GPL static w/ librubberband)",
                "https://github.com/yt-dlp/FFmpeg-Builds/releases",
            ),
            (ToolKind::Ffmpeg | ToolKind::Ffprobe, "windows", "aarch64") => (
                Box::new(|n| n.ends_with("-winarm64-gpl.zip") && !n.contains("-shared")),
                ArchiveFormat::Zip,
                vec!["ffmpeg.exe", "ffprobe.exe"],
                "yt-dlp/FFmpeg-Builds (GitHub Releases, GPL static w/ librubberband)",
                "https://github.com/yt-dlp/FFmpeg-Builds/releases",
            ),
            (ToolKind::Ffmpeg | ToolKind::Ffprobe, "linux", "x86_64") => (
                Box::new(|n| n.ends_with("-linux64-gpl.tar.xz") && !n.contains("-shared")),
                ArchiveFormat::TarXz,
                vec!["ffmpeg", "ffprobe"],
                "yt-dlp/FFmpeg-Builds (GitHub Releases, GPL static w/ librubberband)",
                "https://github.com/yt-dlp/FFmpeg-Builds/releases",
            ),
            (ToolKind::Ffmpeg | ToolKind::Ffprobe, "linux", "aarch64") => (
                Box::new(|n| n.ends_with("-linuxarm64-gpl.tar.xz") && !n.contains("-shared")),
                ArchiveFormat::TarXz,
                vec!["ffmpeg", "ffprobe"],
                "yt-dlp/FFmpeg-Builds (GitHub Releases, GPL static w/ librubberband)",
                "https://github.com/yt-dlp/FFmpeg-Builds/releases",
            ),
            _ => return None,
        };

    let matched = assets.iter().find(|asset| {
        asset
            .get("name")
            .and_then(|v| v.as_str())
            .is_some_and(&matcher)
    })?;

    let download_url = matched.get("browser_download_url")?.as_str()?.to_string();
    let digest_raw = matched.get("digest")?.as_str()?;
    let sha256 = digest_raw.strip_prefix("sha256:")?.to_ascii_lowercase();
    if !is_valid_sha256_hex(&sha256) {
        return None;
    }

    Some(ToolAssetSpec {
        tool,
        package_name: tool.storage_package_for(os),
        version: tag.to_string(),
        url: download_url,
        sha256: Some(sha256),
        archive_format,
        extract_binaries,
        source_name,
        release_page,
    })
}
