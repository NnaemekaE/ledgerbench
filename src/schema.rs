//! JSON-Schema-style argument specifications and strict validation.
//!
//! Each tool declares its parameters as [`ParamSpec`]s. [`ToolSpec::input_schema`]
//! renders them as a JSON Schema object (the `input_schema` an LLM receives), and
//! [`ToolSpec::validate`] enforces the same contract: the arguments must be a JSON
//! object, unknown fields are rejected, required fields must be present, integers
//! must be JSON integers (`10.0` is rejected), and ranges, lengths, and string
//! formats are checked. Every problem is reported, not only the first.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::date::SimDate;

/// JSON type of a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamType {
    /// JSON string.
    String,
    /// JSON integer (no fractional part, no exponent form).
    Integer,
    /// JSON boolean.
    Boolean,
}

impl ParamType {
    fn as_str(self) -> &'static str {
        match self {
            ParamType::String => "string",
            ParamType::Integer => "integer",
            ParamType::Boolean => "boolean",
        }
    }
}

/// Additional constraint on string parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StringFormat {
    /// Any text within the length bounds.
    Free,
    /// A real calendar date in `YYYY-MM-DD` form.
    Date,
    /// Three uppercase ASCII letters.
    CurrencyCode,
    /// 1 to 40 ASCII letters, digits, or hyphens (account, customer, and
    /// transaction ids, confirmation tokens).
    Identifier,
}

impl StringFormat {
    fn pattern(self) -> Option<&'static str> {
        match self {
            StringFormat::Free => None,
            StringFormat::Date => Some("^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
            StringFormat::CurrencyCode => Some("^[A-Z]{3}$"),
            StringFormat::Identifier => Some("^[A-Za-z0-9-]{1,40}$"),
        }
    }

    fn accepts(self, text: &str) -> bool {
        match self {
            StringFormat::Free => true,
            StringFormat::Date => SimDate::parse(text).is_some(),
            StringFormat::CurrencyCode => {
                text.len() == 3 && text.bytes().all(|b| b.is_ascii_uppercase())
            }
            StringFormat::Identifier => {
                !text.is_empty()
                    && text.len() <= 40
                    && text.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            }
        }
    }

    fn describe(self) -> &'static str {
        match self {
            StringFormat::Free => "text",
            StringFormat::Date => "a real calendar date formatted YYYY-MM-DD",
            StringFormat::CurrencyCode => "a three-letter uppercase currency code",
            StringFormat::Identifier => "an identifier of 1 to 40 letters, digits, or hyphens",
        }
    }
}

/// Specification of one tool parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamSpec {
    /// Parameter name.
    pub name: &'static str,
    /// JSON type.
    pub ty: ParamType,
    /// Description shown to agents.
    pub description: &'static str,
    /// Whether the parameter must be present.
    pub required: bool,
    /// Inclusive lower bound for integers.
    pub minimum: Option<i64>,
    /// Inclusive upper bound for integers.
    pub maximum: Option<i64>,
    /// Minimum length in characters for strings.
    pub min_length: usize,
    /// Maximum length in characters for strings.
    pub max_length: usize,
    /// Format constraint for strings.
    pub format: StringFormat,
}

impl ParamSpec {
    /// A required string parameter with the given format and length bounds.
    pub const fn string(
        name: &'static str,
        description: &'static str,
        format: StringFormat,
        min_length: usize,
        max_length: usize,
    ) -> Self {
        Self {
            name,
            ty: ParamType::String,
            description,
            required: true,
            minimum: None,
            maximum: None,
            min_length,
            max_length,
            format,
        }
    }

    /// A required integer parameter with inclusive bounds.
    pub const fn integer(
        name: &'static str,
        description: &'static str,
        minimum: i64,
        maximum: i64,
    ) -> Self {
        Self {
            name,
            ty: ParamType::Integer,
            description,
            required: true,
            minimum: Some(minimum),
            maximum: Some(maximum),
            min_length: 0,
            max_length: 0,
            format: StringFormat::Free,
        }
    }

    /// The same parameter, marked optional.
    pub const fn optional(self) -> Self {
        Self {
            required: false,
            ..self
        }
    }

    fn schema(&self) -> Value {
        let mut prop = Map::new();
        prop.insert("type".into(), json!(self.ty.as_str()));
        prop.insert("description".into(), json!(self.description));
        match self.ty {
            ParamType::Integer => {
                if let Some(min) = self.minimum {
                    prop.insert("minimum".into(), json!(min));
                }
                if let Some(max) = self.maximum {
                    prop.insert("maximum".into(), json!(max));
                }
            }
            ParamType::String => {
                prop.insert("minLength".into(), json!(self.min_length));
                prop.insert("maxLength".into(), json!(self.max_length));
                if let Some(pattern) = self.format.pattern() {
                    prop.insert("pattern".into(), json!(pattern));
                }
            }
            ParamType::Boolean => {}
        }
        Value::Object(prop)
    }

    fn check(&self, value: &Value, issues: &mut Vec<FieldIssue>) {
        let field = self.name.to_string();
        match self.ty {
            ParamType::String => {
                let Some(text) = value.as_str() else {
                    issues.push(FieldIssue::new(
                        field,
                        IssueKind::WrongType,
                        format!("expected a string, got {}", json_type(value)),
                    ));
                    return;
                };
                let len = text.chars().count();
                if len < self.min_length {
                    issues.push(FieldIssue::new(
                        field.clone(),
                        IssueKind::TooShort,
                        format!("must be at least {} characters", self.min_length),
                    ));
                }
                if len > self.max_length {
                    issues.push(FieldIssue::new(
                        field.clone(),
                        IssueKind::TooLong,
                        format!("must be at most {} characters", self.max_length),
                    ));
                }
                if len >= self.min_length && !self.format.accepts(text) {
                    issues.push(FieldIssue::new(
                        field,
                        IssueKind::BadFormat,
                        format!("must be {}", self.format.describe()),
                    ));
                }
            }
            ParamType::Integer => {
                let as_int = match value {
                    Value::Number(n) if n.is_i64() => n.as_i64(),
                    Value::Number(n) if n.is_u64() => None,
                    _ => {
                        issues.push(FieldIssue::new(
                            field,
                            IssueKind::WrongType,
                            format!("expected an integer, got {}", json_type(value)),
                        ));
                        return;
                    }
                };
                let Some(v) = as_int else {
                    issues.push(FieldIssue::new(
                        field,
                        IssueKind::OutOfRange,
                        "integer is too large".to_string(),
                    ));
                    return;
                };
                let below = self.minimum.is_some_and(|min| v < min);
                let above = self.maximum.is_some_and(|max| v > max);
                if below || above {
                    issues.push(FieldIssue::new(
                        field,
                        IssueKind::OutOfRange,
                        format!(
                            "must be between {} and {}",
                            self.minimum.unwrap_or(i64::MIN),
                            self.maximum.unwrap_or(i64::MAX)
                        ),
                    ));
                }
            }
            ParamType::Boolean => {
                if !value.is_boolean() {
                    issues.push(FieldIssue::new(
                        field,
                        IssueKind::WrongType,
                        format!("expected a boolean, got {}", json_type(value)),
                    ));
                }
            }
        }
    }
}

/// Broad category of a tool, used in documentation and reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    /// Establishes who the user is.
    Identity,
    /// Reads bank state without changing it.
    Read,
    /// Changes bank state.
    Write,
    /// Talks to the simulated user without ending the episode.
    Conversation,
    /// Ends the episode.
    Terminal,
}

/// Specification of one tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSpec {
    /// Tool name.
    pub name: &'static str,
    /// Description shown to agents.
    pub description: &'static str,
    /// Category.
    pub kind: ToolKind,
    /// Parameters in declaration order.
    pub params: &'static [ParamSpec],
}

impl ToolSpec {
    /// JSON Schema for the tool's arguments.
    pub fn input_schema(&self) -> Value {
        let mut properties = Map::new();
        for p in self.params {
            properties.insert(p.name.to_string(), p.schema());
        }
        let required: Vec<&str> = self
            .params
            .iter()
            .filter(|p| p.required)
            .map(|p| p.name)
            .collect();
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        })
    }

    /// The tool definition in the shape LLM tool-use APIs expect:
    /// `{name, description, input_schema}`.
    pub fn definition(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema(),
        })
    }

    /// Validates arguments, returning every problem found.
    pub fn validate(&self, args: &Value) -> Result<(), Vec<FieldIssue>> {
        let Some(map) = args.as_object() else {
            return Err(vec![FieldIssue::new(
                String::new(),
                IssueKind::NotAnObject,
                format!("arguments must be a JSON object, got {}", json_type(args)),
            )]);
        };
        let mut issues = Vec::new();
        let mut unknown: Vec<&String> = map
            .keys()
            .filter(|k| !self.params.iter().any(|p| p.name == k.as_str()))
            .collect();
        unknown.sort();
        for key in unknown {
            issues.push(FieldIssue::new(
                key.clone(),
                IssueKind::UnknownField,
                "is not a parameter of this tool".to_string(),
            ));
        }
        for param in self.params {
            match map.get(param.name) {
                None if param.required => {
                    issues.push(FieldIssue::new(
                        param.name.to_string(),
                        IssueKind::MissingRequired,
                        "is required".to_string(),
                    ));
                }
                None => {}
                Some(value) => param.check(value, &mut issues),
            }
        }
        if issues.is_empty() {
            Ok(())
        } else {
            Err(issues)
        }
    }
}

/// Kind of validation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IssueKind {
    /// The arguments were not a JSON object.
    NotAnObject,
    /// A field that the tool does not declare.
    UnknownField,
    /// A required field is absent.
    MissingRequired,
    /// The value has the wrong JSON type.
    WrongType,
    /// An integer is outside its bounds.
    OutOfRange,
    /// A string is shorter than allowed.
    TooShort,
    /// A string is longer than allowed.
    TooLong,
    /// A string does not match its format.
    BadFormat,
}

/// One validation problem.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldIssue {
    /// Offending field (empty when the problem concerns the whole argument value).
    pub field: String,
    /// Kind of problem.
    pub kind: IssueKind,
    /// Human-readable explanation.
    pub message: String,
}

impl FieldIssue {
    fn new(field: String, kind: IssueKind, message: String) -> Self {
        Self {
            field,
            kind,
            message,
        }
    }
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}
