use app_core::online_auth::{PlatformAuthRecord, MAX_COOKIE_FILE_BYTES};
use app_core::OnlineVideoPlatform;
use axum::extract::{multipart::Field, Multipart};
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Json;

const MAX_TEXT_FIELD_BYTES: usize = 128;

pub(crate) struct CookieUploadError(StatusCode, String);

impl CookieUploadError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, message.into())
    }

    fn internal(message: impl Into<String>) -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, message.into())
    }
}

impl IntoResponse for CookieUploadError {
    fn into_response(self) -> Response {
        (self.0, self.1).into_response()
    }
}

fn require_allowed_origin(headers: &HeaderMap) -> Result<(), CookieUploadError> {
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| CookieUploadError::bad_request("upload requires a same-origin request"))?;
    let host = headers
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| CookieUploadError::bad_request("upload request is missing Host"))?;
    let uri = origin.parse::<Uri>()
        .map_err(|_| CookieUploadError::bad_request("Invalid Origin"))?;
    if uri.authority().map(|authority| authority.as_str()) != Some(host) {
        return Err(CookieUploadError::bad_request("Cross-origin cookie upload refused"));
    }
    let loopback = matches!(uri.host(), Some("localhost" | "127.0.0.1" | "[::1]" | "::1"));
    if uri.scheme_str() != Some("https") && !(uri.scheme_str() == Some("http") && loopback) {
        return Err(CookieUploadError::bad_request(
            "Account credentials require HTTPS or localhost",
        ));
    }
    Ok(())
}

async fn read_small_text(mut field: Field<'_>) -> Result<String, CookieUploadError> {
    let mut bytes = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|error| CookieUploadError::bad_request(format!("invalid form field: {error}")))?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_TEXT_FIELD_BYTES {
            return Err(CookieUploadError::bad_request("form field is too long"));
        }
        bytes.extend_from_slice(&chunk);
    }
    String::from_utf8(bytes).map_err(|_| CookieUploadError::bad_request("form field must be UTF-8"))
}

fn parse_platform(raw: &str) -> Result<OnlineVideoPlatform, CookieUploadError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "youtube" => Ok(OnlineVideoPlatform::YouTube),
        "bilibili" => Ok(OnlineVideoPlatform::Bilibili),
        _ => Err(CookieUploadError::bad_request(
            "platform must be 'youtube' or 'bilibili'",
        )),
    }
}

pub(crate) async fn handle_cookie_upload(
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<Json<PlatformAuthRecord>, CookieUploadError> {
    require_allowed_origin(&headers)?;

    let mut platform: Option<OnlineVideoPlatform> = None;
    let mut file_bytes: Option<Vec<u8>> = None;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|error| CookieUploadError::bad_request(format!("invalid upload: {error}")))?
    {
        match field.name() {
            Some("platform") => {
                let raw = read_small_text(field).await?;
                platform = Some(parse_platform(&raw)?);
            }
            Some("file") => {
                if file_bytes.is_some() {
                    return Err(CookieUploadError::bad_request(
                        "upload must contain one cookies file",
                    ));
                }
                let mut buf = Vec::new();
                while let Some(chunk) = field.chunk().await.map_err(|error| {
                    CookieUploadError::bad_request(format!("invalid upload data: {error}"))
                })? {
                    if buf.len().saturating_add(chunk.len()) > MAX_COOKIE_FILE_BYTES {
                        return Err(CookieUploadError::bad_request(
                            "cookies file exceeds maximum allowed size (2 MiB)",
                        ));
                    }
                    buf.extend_from_slice(&chunk);
                }
                file_bytes = Some(buf);
            }
            _ => {}
        }
    }

    let platform = platform.ok_or_else(|| {
        CookieUploadError::bad_request("platform field ('youtube' or 'bilibili') is required")
    })?;
    let bytes =
        file_bytes.ok_or_else(|| CookieUploadError::bad_request("cookies file is required"))?;
    let content = String::from_utf8(bytes)
        .map_err(|_| CookieUploadError::bad_request("cookies file must be valid UTF-8 text"))?;

    let record = tokio::task::spawn_blocking(move || {
        app_core::online_auth::import_cookies_text(platform, &content)
    })
    .await
    .map_err(|error| CookieUploadError::internal(format!("cookie import task failed: {error}")))?
    .map_err(|error| CookieUploadError::bad_request(format!("[{}] {error}", error.code())))?;

    Ok(Json(record))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cookies_require_secure_same_origin() {
        for (origin, host, allowed) in [
            ("https://example.test", "example.test", true),
            ("http://localhost:8080", "localhost:8080", true),
            ("http://192.168.1.2:8080", "192.168.1.2:8080", false),
            ("https://other.test", "example.test", false),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(header::ORIGIN, origin.parse().unwrap());
            headers.insert(header::HOST, host.parse().unwrap());
            assert_eq!(require_allowed_origin(&headers).is_ok(), allowed);
        }
    }
}
