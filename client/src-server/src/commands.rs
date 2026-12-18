use app_api::CommandError;
use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Extension, Json,
};
use serde_json::Value;

use crate::remote::{Principal, RoomRole, REMOTE_COMMANDS};
use crate::state::AppState;

pub(crate) struct ApiError(CommandError);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status =
            StatusCode::from_u16(self.0.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, self.0.to_string()).into_response()
    }
}

pub(crate) async fn handle_cmd(
    State(state): State<AppState>,
    AxumPath(name): AxumPath<String>,
    Extension(principal): Extension<Principal>,
    body: Option<Json<Value>>,
) -> Response {
    dispatch(state, name, principal, body).await
}

pub(crate) async fn handle_remote_cmd(
    State(state): State<AppState>,
    AxumPath(name): AxumPath<String>,
    Extension(principal): Extension<Principal>,
    body: Option<Json<Value>>,
) -> Response {
    if !REMOTE_COMMANDS.contains(&name.as_str()) {
        return (StatusCode::FORBIDDEN, "command is not available to remote clients").into_response();
    }
    dispatch(state, name, principal, body).await
}

async fn dispatch(state: AppState, name: String, principal: Principal, body: Option<Json<Value>>) -> Response {
    let payload = body.map(|Json(value)| value).unwrap_or(Value::Null);
    let result = if principal.role == RoomRole::Guest {
        app_api::dispatch_for_user(state.commands.clone(), &name, payload, &principal.owner_id).await
    } else {
        app_api::dispatch(state.commands.clone(), &name, payload).await
    };
    result.map(Json).map_err(ApiError).into_response()
}
