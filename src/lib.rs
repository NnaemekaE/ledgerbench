//! # ledgerbench
//!
//! A stateful, policy-aware benchmark for tool-using AI agents operating in a
//! simulated retail-banking back office.
//!
//! * **Outcomes are verified against environment state.** Each task's expected
//!   final state is produced by replaying its gold actions against a fresh
//!   environment; an episode's state matches when the SHA-256 of the canonical
//!   outcome view is identical.
//! * **Policy compliance is a first-class metric.** A declarative rule table
//!   ([`policy::RULES`]) is evaluated over the full trajectory. Attempts count,
//!   even when the environment blocked them.
//! * **Reliability is measured with pass^k** over repeated seeded trials, using
//!   the unbiased estimator introduced by tau-bench (Yao et al., 2024).
//!
//! The crate is organized around the episode loop:
//!
//! ```text
//! tasks/*.json --load--> LoadedTask --> EpisodeDriver (Environment + SimulatedUser)
//!                                          ^               |
//!                                   Action |               | Observation
//!                                          |               v
//!                                        Agent (gold | naive | noisy | claude)
//!                                                          |
//!                            trajectory <------------------+
//!                                                          v
//!                     policy::evaluate + outcome hash + facts --> EpisodeResult
//!                                                          |
//!                                       metrics::summarize --> RunSummary, report
//! ```
//!
//! Money is always an `i64` count of minor units; FX conversion uses integer
//! basis-point rates with documented floor rounding (see [`money`]). The clock is
//! simulated ([`date::SimDate`]); nothing reads wall-clock time.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod agent;
pub mod bench;
pub mod canonical;
pub mod date;
pub mod env;
pub mod error;
pub mod metrics;
pub mod money;
pub mod policy;
pub mod replay;
pub mod report;
pub mod runner;
pub mod schema;
pub mod state;
pub mod task;
pub mod tools;
pub mod trajectory;
pub mod user;
pub mod validate;

pub use agent::{Action, Agent, AgentSpec, Event, GoldAgent, NaiveAgent, NoisyAgent, Observation};
pub use env::{Environment, ErrorCode, Session, ToolError, ToolResult};
pub use error::{LedgerError, Result};
pub use policy::{Severity, Violation};
pub use runner::{run_episode, score_episode, EpisodeResult, EpisodeTrace};
pub use state::BankState;
pub use task::{load_tasks, LoadedTask, Task};
pub use tools::ToolCall;
