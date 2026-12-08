//! Library error type for loading fixtures, tasks, and trajectories.

use std::path::PathBuf;

use thiserror::Error;

/// Errors raised while loading or validating benchmark inputs.
#[derive(Debug, Error)]
pub enum LedgerError {
    /// A file could not be read or written.
    #[error("cannot access {}: {source}", path.display())]
    Io {
        /// File involved.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A file did not parse as the expected JSON document.
    #[error("cannot parse {}: {source}", path.display())]
    Json {
        /// File involved.
        path: PathBuf,
        /// Underlying parse error.
        #[source]
        source: serde_json::Error,
    },
    /// A fixture parsed but failed integrity checks.
    #[error("invalid fixture {}: {message}", path.display())]
    InvalidFixture {
        /// Fixture file.
        path: PathBuf,
        /// What is wrong.
        message: String,
    },
    /// A task definition failed integrity checks.
    #[error("invalid task {id}: {message}")]
    InvalidTask {
        /// Task identifier (or file name when the id is unknown).
        id: String,
        /// What is wrong.
        message: String,
    },
    /// A trajectory file is malformed.
    #[error("invalid trajectory: {0}")]
    InvalidTrajectory(String),
    /// A caller-supplied argument is out of range or malformed.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

/// Result alias for [`LedgerError`].
pub type Result<T> = std::result::Result<T, LedgerError>;
