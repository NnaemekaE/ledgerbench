//! Seeded randomized property tests (ChaCha8, fixed seeds, no network).

mod common;

use std::collections::BTreeMap;

use common::{env_for, fixture};
use ledgerbench::env::ErrorCode;
use ledgerbench::money::convert_exact;
use ledgerbench::tools::{self, ToolCall};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

#[test]
fn random_transfer_sequences_conserve_money_and_never_go_negative() {
    let base = fixture();
    let accounts: Vec<String> = base.accounts.iter().map(|a| a.id.clone()).collect();
    let initial_totals = base.currency_totals();
    let mut rng = ChaCha8Rng::seed_from_u64(0x5eed_1ed6e5);
    let mut completed = 0usize;
    let mut cross_currency = 0usize;
    for _sequence in 0..300 {
        let mut env = env_for("C-1001");
        for _op in 0..40 {
            let from = &accounts[rng.random_range(0..accounts.len())];
            let to = &accounts[rng.random_range(0..accounts.len())];
            let amount: i64 = match rng.random_range(0..4) {
                0 => rng.random_range(1..=100),
                1 => rng.random_range(1..=100_000),
                2 => rng.random_range(1..=1_000_000),
                _ => rng.random_range(1..=10_000_000),
            };
            let before: BTreeMap<String, i64> = env
                .state()
                .accounts
                .iter()
                .map(|a| (a.id.clone(), a.balance))
                .collect();
            let postings_before = env.state().transactions.len();
            let result = env.execute(&ToolCall::new(
                tools::TRANSFER_FUNDS,
                json!({"from_account": from, "to_account": to, "amount": amount, "memo": "prop"}),
            ));
            let state = env.state();
            assert_eq!(
                state.currency_totals(),
                initial_totals,
                "per-currency totals changed"
            );
            assert!(
                state.accounts.iter().all(|a| a.balance >= 0),
                "negative balance"
            );
            match result {
                Ok(out) => {
                    completed += 1;
                    if out["fx"].is_object() {
                        cross_currency += 1;
                    }
                    let new = &state.transactions[postings_before..];
                    assert_eq!(new.len(), 2);
                    // Every balance delta is explained by exactly the new postings.
                    for account in &state.accounts {
                        let delta = account.balance - before[&account.id];
                        let posted: i64 = new
                            .iter()
                            .filter(|t| t.account_id == account.id)
                            .map(|t| t.amount)
                            .sum();
                        assert_eq!(delta, posted, "{}", account.id);
                    }
                }
                Err(e) => {
                    assert!(
                        !e.code.is_invalid_call(),
                        "valid arguments were rejected: {e:?}"
                    );
                    assert_eq!(
                        state.transactions.len(),
                        postings_before,
                        "failed transfer wrote postings"
                    );
                    let after: BTreeMap<String, i64> = state
                        .accounts
                        .iter()
                        .map(|a| (a.id.clone(), a.balance))
                        .collect();
                    assert_eq!(after, before, "failed transfer changed balances");
                }
            }
        }
    }
    assert!(
        completed > 1_000,
        "too few transfers completed ({completed}) to be meaningful"
    );
    assert!(
        cross_currency > 50,
        "too few cross-currency transfers ({cross_currency})"
    );
}

#[test]
fn random_conversions_round_down_by_less_than_one_minor_unit() {
    let state = fixture();
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    for rate in &state.fx_rates {
        let e_from = state.exponent(&rate.from).unwrap_or(2);
        let e_to = state.exponent(&rate.to).unwrap_or(2);
        let mut previous = 0i64;
        let mut amount = 0i64;
        for _ in 0..2_000 {
            amount += rng.random_range(1..=50_000);
            let c = convert_exact(amount, e_from, e_to, rate.rate_bp).expect("converts");
            // floor: converted * den <= num < (converted + 1) * den
            assert!(i128::from(c.converted) * c.denominator <= c.numerator);
            assert!(c.numerator < (i128::from(c.converted) + 1) * c.denominator);
            assert!(c.converted >= previous, "conversion must be monotone");
            previous = c.converted;
        }
    }
}

fn random_value(rng: &mut ChaCha8Rng, depth: u32) -> Value {
    match rng.random_range(0..if depth > 1 { 6 } else { 8 }) {
        0 => Value::Null,
        1 => json!(rng.random::<bool>()),
        2 => json!(rng.random_range(-5i64..2_000_000)),
        3 => json!(rng.random::<f64>() * 1000.0),
        4 => json!(
            [
                "A-1001",
                "C-1001",
                "TXN-000017",
                "X-502",
                "USD",
                "1987-04-02",
                "",
                "$CONFIRMATION_TOKEN",
                "A-3001"
            ][rng.random_range(0..9)]
        ),
        5 => json!("x".repeat(rng.random_range(0..5000))),
        6 => Value::Array(
            (0..rng.random_range(0..3))
                .map(|_| random_value(rng, depth + 1))
                .collect(),
        ),
        _ => {
            let mut map = serde_json::Map::new();
            for _ in 0..rng.random_range(0..4) {
                let key = [
                    "account_id",
                    "amount",
                    "from",
                    "to",
                    "memo",
                    "x",
                    "limit",
                    "dob",
                    "customer_id",
                ][rng.random_range(0..9)];
                map.insert(key.to_string(), random_value(rng, depth + 1));
            }
            Value::Object(map)
        }
    }
}

#[test]
fn random_arguments_never_panic_and_never_corrupt_state() {
    let names = tools::names();
    let mut rng = ChaCha8Rng::seed_from_u64(4242);
    let initial = fixture().currency_totals();
    let mut schema_errors = 0usize;
    for _ in 0..200 {
        let mut env = env_for("C-1001");
        for _ in 0..25 {
            let tool = if rng.random_bool(0.9) {
                names[rng.random_range(0..names.len())]
            } else {
                "rm_rf"
            };
            let args = random_value(&mut rng, 0);
            let before = env.state().full_hash();
            match env.execute(&ToolCall::new(tool, args)) {
                Err(e) if e.code.is_invalid_call() => {
                    schema_errors += 1;
                    assert_eq!(
                        env.state().full_hash(),
                        before,
                        "an invalid call changed state"
                    );
                }
                Err(e) if e.code == ErrorCode::EpisodeClosed => {
                    assert_eq!(env.state().full_hash(), before)
                }
                _ => {}
            }
            assert_eq!(env.state().currency_totals(), initial);
            assert!(env.state().accounts.iter().all(|a| a.balance >= 0));
        }
    }
    assert!(schema_errors > 1_000);
}
