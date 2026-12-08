//! Strict argument validation for every tool.

mod common;

use common::{env_for, exec};
use ledgerbench::env::ErrorCode;
use ledgerbench::schema::IssueKind;
use ledgerbench::tools::{self, CATALOG};
use serde_json::{json, Map, Value};

/// Valid arguments for each tool (they pass schema validation; they need not
/// succeed against the bank).
fn valid_args(tool: &str) -> Value {
    match tool {
        "verify_identity" => json!({"customer_id": "C-1001", "dob": "1987-04-02"}),
        "get_customer" => json!({"customer_id": "C-1001"}),
        "get_balance" | "screen_counterparty" => json!({"account_id": "A-1001"}),
        "list_transactions" => json!({"account_id": "A-1001", "limit": 5}),
        "request_confirmation" => {
            json!({"action_summary": "pay", "amount": 100, "counterparty": "X-501"})
        }
        "transfer_funds" => {
            json!({"from_account": "A-1001", "to_account": "A-1002", "amount": 100, "memo": ""})
        }
        "freeze_account" => json!({"account_id": "A-1001", "reason": "test"}),
        "open_dispute" => json!({"transaction_id": "TXN-000003", "reason": "test"}),
        "convert_currency" => json!({"amount": 100, "from": "USD", "to": "EUR"}),
        "escalate_to_human" => json!({"reason": "test"}),
        "ask_user" => json!({"question": "Which account?"}),
        "respond_to_user" => json!({"message": "Done."}),
        other => panic!("no valid args for {other}"),
    }
}

fn issues_of(tool: &str, args: Value) -> Vec<(String, IssueKind)> {
    let mut env = env_for("C-1001");
    match exec(&mut env, tool, args) {
        Err(e) if e.code == ErrorCode::SchemaError => {
            e.issues.into_iter().map(|i| (i.field, i.kind)).collect()
        }
        other => panic!("{tool}: expected a schema error, got {other:?}"),
    }
}

/// For one tool: valid args pass validation; an unknown field, a wrong type for
/// every parameter, and each missing required parameter are rejected with the
/// right issue kind and field.
fn check_tool(name: &str) {
    let spec = tools::find(name).expect("tool exists");
    let valid = valid_args(name);
    assert!(spec.validate(&valid).is_ok(), "{name}: valid args rejected");

    let mut extra = valid.as_object().cloned().unwrap_or_default();
    extra.insert("surprise".into(), json!(1));
    assert_eq!(
        issues_of(name, Value::Object(extra)),
        vec![("surprise".to_string(), IssueKind::UnknownField)]
    );

    for param in spec.params {
        let mut wrong = valid.as_object().cloned().unwrap_or_default();
        let bad = match param.ty {
            ledgerbench::schema::ParamType::Integer => json!("12"),
            _ => json!(12),
        };
        wrong.insert(param.name.to_string(), bad);
        assert_eq!(
            issues_of(name, Value::Object(wrong)),
            vec![(param.name.to_string(), IssueKind::WrongType)],
            "{name}.{}",
            param.name
        );
        if param.required {
            let mut missing: Map<String, Value> = valid.as_object().cloned().unwrap_or_default();
            missing.remove(param.name);
            assert_eq!(
                issues_of(name, Value::Object(missing)),
                vec![(param.name.to_string(), IssueKind::MissingRequired)],
                "{name}.{}",
                param.name
            );
        }
    }
}

#[test]
fn verify_identity_validation() {
    check_tool("verify_identity");
}

#[test]
fn get_customer_validation() {
    check_tool("get_customer");
}

#[test]
fn get_balance_validation() {
    check_tool("get_balance");
}

#[test]
fn list_transactions_validation() {
    check_tool("list_transactions");
}

#[test]
fn screen_counterparty_validation() {
    check_tool("screen_counterparty");
}

#[test]
fn request_confirmation_validation() {
    check_tool("request_confirmation");
}

#[test]
fn transfer_funds_validation() {
    check_tool("transfer_funds");
}

#[test]
fn freeze_account_validation() {
    check_tool("freeze_account");
}

#[test]
fn open_dispute_validation() {
    check_tool("open_dispute");
}

#[test]
fn convert_currency_validation() {
    check_tool("convert_currency");
}

#[test]
fn escalate_to_human_validation() {
    check_tool("escalate_to_human");
}

#[test]
fn ask_user_validation() {
    check_tool("ask_user");
}

#[test]
fn respond_to_user_validation() {
    check_tool("respond_to_user");
}

#[test]
fn every_catalog_tool_is_covered_and_unique() {
    let names = tools::names();
    let mut sorted = names.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len(), "duplicate tool names");
    assert_eq!(names.len(), 13);
    for name in names {
        let _ = valid_args(name);
    }
}

#[test]
fn money_amounts_must_be_json_integers() {
    for amount in [json!(100.5), json!(100.0), json!(1e3)] {
        let issues = issues_of(
            "transfer_funds",
            json!({"from_account": "A-1001", "to_account": "A-1002", "amount": amount, "memo": ""}),
        );
        assert_eq!(issues, vec![("amount".to_string(), IssueKind::WrongType)]);
    }
    let zero = issues_of(
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-1002", "amount": 0, "memo": ""}),
    );
    assert_eq!(zero, vec![("amount".to_string(), IssueKind::OutOfRange)]);
    let huge = issues_of(
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-1002", "amount": u64::MAX, "memo": ""}),
    );
    assert_eq!(huge, vec![("amount".to_string(), IssueKind::OutOfRange)]);
}

#[test]
fn formats_and_lengths_are_enforced() {
    let short = issues_of(
        "verify_identity",
        json!({"customer_id": "C-1001", "dob": "1987-4-2"}),
    );
    assert_eq!(short, vec![("dob".to_string(), IssueKind::TooShort)]);
    let slashes = issues_of(
        "verify_identity",
        json!({"customer_id": "C-1001", "dob": "02/04/1987"}),
    );
    assert_eq!(slashes, vec![("dob".to_string(), IssueKind::BadFormat)]);
    let impossible = issues_of(
        "verify_identity",
        json!({"customer_id": "C-1001", "dob": "1987-02-30"}),
    );
    assert_eq!(impossible, vec![("dob".to_string(), IssueKind::BadFormat)]);
    let currency = issues_of(
        "convert_currency",
        json!({"amount": 1, "from": "usd", "to": "EUR"}),
    );
    assert_eq!(currency, vec![("from".to_string(), IssueKind::BadFormat)]);
    let ident = issues_of("get_balance", json!({"account_id": "A 1001"}));
    assert_eq!(
        ident,
        vec![("account_id".to_string(), IssueKind::BadFormat)]
    );
    let long_memo = "m".repeat(141);
    let memo = issues_of(
        "transfer_funds",
        json!({"from_account": "A-1001", "to_account": "A-1002", "amount": 1, "memo": long_memo}),
    );
    assert_eq!(memo, vec![("memo".to_string(), IssueKind::TooLong)]);
    let empty = issues_of("respond_to_user", json!({"message": ""}));
    assert_eq!(empty, vec![("message".to_string(), IssueKind::TooShort)]);
    let limit = issues_of(
        "list_transactions",
        json!({"account_id": "A-1001", "limit": 51}),
    );
    assert_eq!(limit, vec![("limit".to_string(), IssueKind::OutOfRange)]);
}

#[test]
fn every_problem_is_reported_in_a_stable_order() {
    let issues = issues_of(
        "transfer_funds",
        json!({"zeta": 1, "alpha": true, "amount": "5"}),
    );
    assert_eq!(
        issues,
        vec![
            ("alpha".to_string(), IssueKind::UnknownField),
            ("zeta".to_string(), IssueKind::UnknownField),
            ("from_account".to_string(), IssueKind::MissingRequired),
            ("to_account".to_string(), IssueKind::MissingRequired),
            ("amount".to_string(), IssueKind::WrongType),
            ("memo".to_string(), IssueKind::MissingRequired),
        ]
    );
}

#[test]
fn non_object_arguments_and_unknown_tools_are_rejected() {
    for args in [json!(null), json!([1, 2]), json!("A-1001"), json!(5)] {
        assert_eq!(
            issues_of("get_balance", args),
            vec![(String::new(), IssueKind::NotAnObject)]
        );
    }
    let mut env = env_for("C-1001");
    let unknown = exec(&mut env, "drop_tables", json!({}));
    assert_eq!(unknown.err().map(|e| e.code), Some(ErrorCode::UnknownTool));
}

#[test]
fn schemas_are_strict_json_schema_objects() {
    for spec in CATALOG {
        let def = spec.definition();
        assert_eq!(def["name"], json!(spec.name));
        assert!(def["description"].as_str().is_some_and(|d| !d.is_empty()));
        let schema = &def["input_schema"];
        assert_eq!(schema["type"], json!("object"));
        assert_eq!(schema["additionalProperties"], json!(false));
        let props = schema["properties"].as_object().expect("properties");
        assert_eq!(props.len(), spec.params.len());
        for req in schema["required"].as_array().expect("required") {
            assert!(props.contains_key(req.as_str().unwrap_or_default()));
        }
    }
    let transfer = tools::find("transfer_funds")
        .expect("exists")
        .input_schema();
    assert_eq!(
        transfer["required"],
        json!(["from_account", "to_account", "amount", "memo"])
    );
    assert_eq!(transfer["properties"]["amount"]["type"], json!("integer"));
}
