use std::{collections::HashMap, io::Write, sync::Mutex, time::{Duration, Instant}};

use axum::{
    extract::{Request, State},
    http::{header, HeaderMap, HeaderValue, Method, StatusCode},
    middleware::Next,
    response::{IntoResponse, Redirect, Response},
    Json,
};
use serde::Deserialize;
use serde_json::json;

use crate::state::AppState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoomRole { Operator, Guest }

#[derive(Clone)]
pub(crate) struct Principal {
    pub(crate) role: RoomRole,
    pub(crate) owner_id: String,
    token: String,
    expires: Instant,
}

const USER_COOKIE: &str = "nightingale_user_v2";
const ADMIN_COOKIE: &str = "nightingale_admin_v2";
const USER_AGE: u64 = 7 * 24 * 60 * 60;
const ADMIN_AGE: u64 = 8 * 60 * 60;

pub(crate) const REMOTE_COMMANDS: &[&str] = &[
    "load_playback_queue",
    "search_online_videos",
    "submit_online_queue_request",
    "import_online_song",
    "load_online_queue_requests",
    "remove_online_queue_request",
    "load_remote_backgrounds",
    "get_temporary_background",
    "clear_temporary_background",
    "save_temporary_background",
    "select_remote_background",
    "add_playback_queue_entry",
    "move_playback_queue_entry",
    "remove_playback_queue_entry",
    "clear_playback_queue",
    "load_songs",
    "load_profiles",
    "load_interface_language",
    "load_remote_microphones",
    "load_playback_status",
    "load_playback_progress",
    "load_model_download_progress",
    "load_room_analysis_progress",
    "load_playback_options",
    "request_playback_command",
    "request_playback_control",
    "request_queue_playback",
    "load_remote_admin_settings",
    "patch_remote_admin_settings",
    "remove_remote_background",
    "load_analysis_queue",
    "load_analysis_diagnostics",
    "enqueue",
    "cancel_analysis",
    "reanalyze_full",
    "reanalyze_transcript",
    "reanalyze_force_transcribe",
    "realign",
    "refresh_metadata",
    "delete_song_cache",
    "load_lyrics",
    "save_lyrics",
    "provide_lrc",
    "apply_timed_lyrics",
    "align_lrc_lyrics",
    "search_lrclib_lyrics",
    "trigger_scan",
    "create_profile",
    "switch_profile",
    "delete_profile",
];


pub(crate) struct AuthStore {
    password: Option<String>,
    sessions: Mutex<HashMap<String, Principal>>,
    attempts: Mutex<Vec<Instant>>,
}

fn random_id() -> String { app_core::RemoteControl::default().token }

fn admin_password() -> Option<String> {
    if let Ok(password) = std::env::var("NIGHTINGALE_ADMIN_PASSWORD")
        .or_else(|_| std::env::var("NIGHTINGALE_OPERATOR_PASSWORD")) {
        if !password.trim().is_empty() { return Some(password); }
    }
    let password = std::fs::read_to_string(app_core::default_nightingale_dir().join("admin-password.txt")).ok()?;
    let password = password.trim().to_owned();
    (!password.is_empty()).then_some(password)
}

pub fn admin_password_configured() -> bool {
    admin_password().is_some()
}

fn valid_initial_password(password: &str) -> bool {
    (8..=256).contains(&password.chars().count())
        && password.trim() == password
        && !password.chars().any(|ch| matches!(ch, '\r' | '\n' | '\0'))
}

/// Trusted local host only; never exposed through HTTP command dispatch.
pub fn set_initial_admin_password(password: &str) -> Result<(), String> {
    if !valid_initial_password(password) {
        return Err("Invalid admin password".into());
    }
    if admin_password_configured() {
        return Err("Admin password already configured".into());
    }
    let dir = app_core::default_nightingale_dir();
    std::fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
    let path = dir.join("admin-password.txt");
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&path).map_err(|error| error.to_string())?;
    if let Err(error) = file.write_all(password.as_bytes()).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(&path);
        return Err(error.to_string());
    }
    Ok(())
}

impl AuthStore {
    pub(crate) fn new() -> Self {
        Self { password: admin_password(), sessions: Mutex::new(HashMap::new()), attempts: Mutex::new(Vec::new()) }
    }

    fn create(&self, role: RoomRole) -> Option<Principal> {
        let mut sessions = self.sessions.lock().ok()?;
        let now = Instant::now();
        sessions.retain(|_, session| session.expires > now);
        if sessions.len() >= 4096 { return None; }
        let session = Principal {
            role, owner_id: random_id(), token: random_id(),
            expires: now + Duration::from_secs(if role == RoomRole::Operator { ADMIN_AGE } else { USER_AGE }),
        };
        sessions.insert(session.token.clone(), session.clone());
        Some(session)
    }

    fn find(&self, headers: &HeaderMap, role: RoomRole) -> Option<Principal> {
        let name = if role == RoomRole::Operator { ADMIN_COOKIE } else { USER_COOKIE };
        let token = cookie(headers, name)?;
        self.sessions.lock().ok()?.get(token)
            .filter(|session| session.role == role && session.expires > Instant::now()).cloned()
    }

    pub(crate) fn valid(&self, principal: &Principal) -> bool {
        self.sessions.lock().ok().is_some_and(|sessions| {
            sessions.get(&principal.token).is_some_and(|session| session.expires > Instant::now())
        })
    }

    fn revoke(&self, principal: &Principal) {
        if let Ok(mut sessions) = self.sessions.lock() { sessions.remove(&principal.token); }
    }
}

fn cookie<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(header::COOKIE)?.to_str().ok()?.split(';')
        .filter_map(|pair| pair.trim().split_once('='))
        .find(|(key, _)| *key == name).map(|(_, value)| value)
}

fn query<'a>(query: Option<&'a str>, key: &str) -> Option<&'a str> {
    query?.split('&').filter_map(|pair| pair.split_once('='))
        .find(|(name, _)| *name == key).map(|(_, value)| value)
}

fn cookie_value(headers: &HeaderMap, role: RoomRole, token: &str, age: u64) -> String {
    let name = if role == RoomRole::Operator { ADMIN_COOKIE } else { USER_COOKIE };
    let secure = if headers.get("x-forwarded-proto").is_some_and(|v| v == "https") { "; Secure" } else { "" };
    format!("{name}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={age}{secure}")
}

fn set_cookie(response: &mut Response, value: &str) {
    if let Ok(value) = HeaderValue::from_str(value) { response.headers_mut().append(header::SET_COOKIE, value); }
}

fn same_origin(headers: &HeaderMap) -> bool {
    if headers.get("sec-fetch-site").is_some_and(|v| v == "cross-site" || v == "same-site") { return false; }
    if let Some(origin) = headers.get(header::ORIGIN) {
        let Ok(origin) = origin.to_str() else { return false; };
        let Some(host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) else { return false; };
        let scheme = headers.get("x-forwarded-proto").and_then(|v| v.to_str().ok()).unwrap_or("http");
        return origin == format!("{scheme}://{host}");
    }
    true
}

fn constant_time_eq(left: &str, right: &str) -> bool {
    left.len() == right.len() && left.bytes().zip(right.bytes()).fold(0_u8, |acc, (a,b)| acc | (a ^ b)) == 0
}

pub(crate) async fn protected_room(State(state): State<AppState>, mut request: Request, next: Next) -> Response {
    let path = request.uri().path();
    let get = request.method() == Method::GET;
    if (!get || path == "/ws") && !same_origin(request.headers()) {
        return (StatusCode::FORBIDDEN, "cross-site request rejected").into_response();
    }
    if get && matches!(path, "/q" | "/q/") {
        if let Some(token) = query(request.uri().query(), "t") {
            let expected = state.remote_token();
            if expected.is_empty() || !constant_time_eq(token, &expected) {
                return (StatusCode::UNAUTHORIZED, "Invalid room link").into_response();
            }
            let session = state.auth.find(request.headers(), RoomRole::Guest)
                .or_else(|| state.auth.create(RoomRole::Guest));
            let Some(session) = session else { return StatusCode::SERVICE_UNAVAILABLE.into_response(); };
            let mut response = Redirect::to("/q").into_response();
            response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            set_cookie(&mut response, &cookie_value(request.headers(), RoomRole::Guest, &session.token, USER_AGE));
            response.headers_mut().insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
            return response;
        }
    }
    let user_surface = request.headers().get("x-nightingale-surface").is_some_and(|v| v == "user")
        || query(request.uri().query(), "surface") == Some("user");
    let principal = if user_surface {
        state.auth.find(request.headers(), RoomRole::Guest)
    } else {
        state.auth.find(request.headers(), RoomRole::Operator)
            .or_else(|| state.auth.find(request.headers(), RoomRole::Guest))
    };
    let public = (get && (matches!(path, "/q" | "/q/" | "/admin" | "/admin/" | "/api/room-session" | "/favicon.png" | "/favicon.ico" | "/apple-touch-icon.png") || path.starts_with("/assets/")))
        || (request.method() == Method::POST && path == "/api/admin/login");
    if !public {
        let Some(ref principal) = principal else {
            return if get && !path.starts_with("/api/") && !path.starts_with("/media/") && path != "/ws" { Redirect::to("/admin").into_response() } else { StatusCode::UNAUTHORIZED.into_response() };
        };
        if principal.role == RoomRole::Guest && !(matches!(path, "/ws" | "/api/asset")
            || path.strip_prefix("/api/cmd/").is_some_and(app_api::user_command_allowed)) {
            return if get && !path.starts_with("/api/") && !path.starts_with("/media/") { Redirect::to("/admin").into_response() } else { StatusCode::FORBIDDEN.into_response() };
        }
    }
    if let Some(principal) = principal {
        request.extensions_mut().insert(principal.role);
        request.extensions_mut().insert(principal);
    }
    let mut response = next.run(request).await;
    if !response.headers().contains_key(header::CACHE_CONTROL) {
        response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    response
}

pub(crate) async fn full_session(principal: Option<axum::Extension<Principal>>) -> Json<serde_json::Value> {
    let Json(mut value) = session(principal).await;
    value["fullHost"] = json!(true);
    Json(value)
}

pub(crate) async fn session(principal: Option<axum::Extension<Principal>>) -> Json<serde_json::Value> {
    Json(match principal {
        Some(axum::Extension(p)) => json!({"role": if p.role == RoomRole::Operator { "admin" } else { "user" }, "ownerId": p.owner_id}),
        None => json!({"role": null}),
    })
}

#[derive(Deserialize)]
pub(crate) struct Login { password: String }

pub(crate) async fn login(State(state): State<AppState>, headers: HeaderMap, Json(login): Json<Login>) -> Response {
    let Some(password) = state.auth.password.clone().or_else(admin_password) else { return StatusCode::SERVICE_UNAVAILABLE.into_response(); };
    {
        let Ok(mut attempts) = state.auth.attempts.lock() else { return StatusCode::SERVICE_UNAVAILABLE.into_response(); };
        let now = Instant::now();
        attempts.retain(|time| now.duration_since(*time) < Duration::from_secs(60));
        if attempts.len() >= 10 { return StatusCode::TOO_MANY_REQUESTS.into_response(); }
        if !constant_time_eq(&password, &login.password) {
            attempts.push(now);
            return StatusCode::UNAUTHORIZED.into_response();
        }
    }
    if let Some(old) = state.auth.find(&headers, RoomRole::Operator) { state.auth.revoke(&old); }
    let Some(session) = state.auth.create(RoomRole::Operator) else { return StatusCode::SERVICE_UNAVAILABLE.into_response(); };
    let mut response = StatusCode::NO_CONTENT.into_response();
    set_cookie(&mut response, &cookie_value(&headers, RoomRole::Operator, &session.token, ADMIN_AGE));
    response
}

pub(crate) async fn logout(State(state): State<AppState>, headers: HeaderMap, axum::Extension(principal): axum::Extension<Principal>) -> Response {
    state.auth.revoke(&principal);
    let mut response = StatusCode::NO_CONTENT.into_response();
    set_cookie(&mut response, &cookie_value(&headers, RoomRole::Operator, "", 0));
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_password_policy() {
        assert!(!valid_initial_password(""));
        assert!(!valid_initial_password("short"));
        assert!(!valid_initial_password(" leading-space"));
        assert!(!valid_initial_password("newline\ninside"));
        assert!(valid_initial_password("my room password"));
    }

    #[test]
    fn multiple_admin_devices_keep_independent_sessions() {
        let auth = AuthStore {
            password: Some("test-only".to_string()),
            sessions: Mutex::new(HashMap::new()),
            attempts: Mutex::new(Vec::new()),
        };
        let Some(first) = auth.create(RoomRole::Operator) else { panic!("first admin session failed") };
        let Some(second) = auth.create(RoomRole::Operator) else { panic!("second admin session failed") };
        let Some(third) = auth.create(RoomRole::Operator) else { panic!("third admin session failed") };
        assert_ne!(first.token, second.token);
        assert_ne!(second.token, third.token);
        assert!(auth.valid(&first));
        assert!(auth.valid(&second));
        assert!(auth.valid(&third));
        auth.revoke(&second);
        assert!(!auth.valid(&second));
        assert!(auth.valid(&first));
        assert!(auth.valid(&third));
    }

    #[test]
    fn separate_user_sessions_and_admin_cookie() {
        let auth = AuthStore { password: None, sessions: Mutex::new(HashMap::new()), attempts: Mutex::new(Vec::new()) };
        let Some(a) = auth.create(RoomRole::Guest) else { panic!("session creation failed") };
        let Some(b) = auth.create(RoomRole::Guest) else { panic!("session creation failed") };
        let Some(admin) = auth.create(RoomRole::Operator) else { panic!("session creation failed") };
        assert_ne!(a.owner_id, b.owner_id);
        assert_ne!(a.owner_id, a.token);
        let mut headers = HeaderMap::new();
        let Ok(value) = HeaderValue::from_str(&format!("{USER_COOKIE}={}; {ADMIN_COOKIE}={}", a.token, admin.token)) else { panic!("invalid cookie") };
        headers.insert(header::COOKIE, value);
        assert_eq!(auth.find(&headers, RoomRole::Guest).map(|p| p.owner_id), Some(a.owner_id.clone()));
        assert_eq!(auth.find(&headers, RoomRole::Operator).map(|p| p.owner_id), Some(admin.owner_id.clone()));
        auth.revoke(&admin);
        assert!(!auth.valid(&admin));
        assert!(auth.valid(&a));
    }
}

