/*! Unified Typed Error Definitions for Solver, Strategy I/O, Guards, and Live Runtime */

use thiserror::Error;

/** Unified crate-wide error enum covering storage, parsing, guard configs, and networking. */
#[derive(Debug, Error)]
pub enum PokerError {
    #[error("I/O failure: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization/deserialization failure: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid format for '{path}': {detail}")]
    InvalidFormat { path: String, detail: String },

    #[error("Invalid guard specification: {0}")]
    InvalidGuardSpec(String),

    #[error("Network transport failure: {0}")]
    Network(String),

    #[error("Protocol or server payload error: {0}")]
    Protocol(String),

    #[error("Operation timed out: {0}")]
    Timeout(String),

    #[error("Background task join failure: {0}")]
    TaskJoin(String),
}

#[cfg(feature = "live-client")]
impl From<reqwest::Error> for PokerError {
    fn from(err: reqwest::Error) -> Self {
        Self::Network(err.to_string())
    }
}

#[cfg(feature = "live-client")]
impl From<tokio_tungstenite::tungstenite::Error> for PokerError {
    fn from(err: tokio_tungstenite::tungstenite::Error) -> Self {
        Self::Network(err.to_string())
    }
}

#[cfg(feature = "live-client")]
impl From<tokio::task::JoinError> for PokerError {
    fn from(err: tokio::task::JoinError) -> Self {
        Self::TaskJoin(err.to_string())
    }
}

/** Convenient result alias using `PokerError`. */
pub type PokerResult<T> = Result<T, PokerError>;
