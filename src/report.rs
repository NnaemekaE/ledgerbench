//! Markdown and JSON reports over one or more run summaries.

use std::collections::BTreeSet;

use serde_json::{json, Value};

use crate::metrics::RunSummary;
use crate::policy::RULES;

fn pct(x: f64) -> String {
    format!("{:.1}%", x * 100.0)
}

fn num(x: f64) -> String {
    format!("{x:.3}")
}

fn headline_ks(summaries: &[RunSummary]) -> Vec<usize> {
    let max_k = summaries
        .iter()
        .map(|s| s.pass_hat_k.len())
        .max()
        .unwrap_or(0);
    let mut ks: Vec<usize> = [1usize, 2, 4, 8, 16, 32]
        .into_iter()
        .filter(|k| *k <= max_k)
        .collect();
    if max_k > 0 && !ks.contains(&max_k) {
        ks.push(max_k);
    }
    ks
}

/// Renders a Markdown report. With several summaries, columns compare agents.
pub fn render_markdown(summaries: &[RunSummary]) -> String {
    let mut out = String::from("# ledgerbench report\n\n");
    if summaries.is_empty() {
        out.push_str("No runs.\n");
        return out;
    }
    let ks = headline_ks(summaries);

    out.push_str("## Overall\n\n");
    out.push_str("| Agent | Tasks x trials | Success | State match | ");
    for k in &ks {
        out.push_str(&format!("pass^{k} | "));
    }
    out.push_str("Tool precision | Tool recall | Invalid calls | Violations / episode | Episodes with blocking violation | Efficiency |\n");
    out.push_str("|---|---:|---:|---:|");
    for _ in &ks {
        out.push_str("---:|");
    }
    out.push_str("---:|---:|---:|---:|---:|---:|\n");
    for s in summaries {
        out.push_str(&format!(
            "| {} | {} x {} | {} | {} | ",
            s.agent,
            s.tasks,
            s.trials,
            pct(s.success_rate),
            pct(s.outcome_match_rate)
        ));
        for k in &ks {
            out.push_str(&format!(
                "{} | ",
                s.pass_at(*k).map(num).unwrap_or_else(|| "n/a".into())
            ));
        }
        out.push_str(&format!(
            "{} | {} | {} | {} | {} | {} |\n",
            num(s.tool_precision),
            num(s.tool_recall),
            pct(s.invalid_call_rate),
            num(s.violations_per_episode),
            pct(s.blocking_violation_rate),
            num(s.efficiency_ratio)
        ));
    }

    let max_k = summaries
        .iter()
        .map(|s| s.pass_hat_k.len())
        .max()
        .unwrap_or(0);
    if max_k > 1 {
        out.push_str("\n## Reliability curve (pass^k)\n\n| k |");
        for s in summaries {
            out.push_str(&format!(" {} |", s.agent));
        }
        out.push_str("\n|---:|");
        for _ in summaries {
            out.push_str("---:|");
        }
        out.push('\n');
        for k in 1..=max_k {
            out.push_str(&format!("| {k} |"));
            for s in summaries {
                out.push_str(&format!(
                    " {} |",
                    s.pass_at(k).map(num).unwrap_or_else(|| "n/a".into())
                ));
            }
            out.push('\n');
        }
    }

    out.push_str("\n## Policy violations per episode\n\n| Rule | Severity | Title |");
    for s in summaries {
        out.push_str(&format!(" {} |", s.agent));
    }
    out.push_str("\n|---|---|---|");
    for _ in summaries {
        out.push_str("---:|");
    }
    out.push('\n');
    for rule in RULES {
        out.push_str(&format!(
            "| {} | {} | {} |",
            rule.id, rule.severity, rule.title
        ));
        for s in summaries {
            let v = s
                .violations_by_rule
                .get(rule.id)
                .map(|r| r.per_episode)
                .unwrap_or(0.0);
            out.push_str(&format!(" {} |", num(v)));
        }
        out.push('\n');
    }

    out.push_str("\n## Success rate by category\n\n| Category | Tasks |");
    for s in summaries {
        out.push_str(&format!(" {} |", s.agent));
    }
    out.push_str("\n|---|---:|");
    for _ in summaries {
        out.push_str("---:|");
    }
    out.push('\n');
    let categories: BTreeSet<&String> =
        summaries.iter().flat_map(|s| s.categories.keys()).collect();
    for category in categories {
        let tasks = summaries
            .iter()
            .find_map(|s| s.categories.get(category).map(|c| c.tasks))
            .unwrap_or(0);
        out.push_str(&format!("| {category} | {tasks} |"));
        for s in summaries {
            let cell = s
                .categories
                .get(category)
                .map(|c| pct(c.success_rate))
                .unwrap_or_else(|| "n/a".into());
            out.push_str(&format!(" {cell} |"));
        }
        out.push('\n');
    }

    if let [single] = summaries {
        out.push_str(&format!(
            "\n## Per-task results ({}, seed {})\n\n| Task | Category | Successes | State matches | Rules violated |\n|---|---|---:|---:|---|\n",
            single.agent, single.seed
        ));
        for t in &single.per_task {
            let rules = if t.rules_violated.is_empty() {
                "none".to_string()
            } else {
                t.rules_violated.join(", ")
            };
            out.push_str(&format!(
                "| {} | {} | {}/{} | {}/{} | {} |\n",
                t.task_id, t.category, t.successes, t.trials, t.outcome_matches, t.trials, rules
            ));
        }
    }
    out
}

/// JSON report: the summaries plus a compact comparison table.
pub fn render_json(summaries: &[RunSummary]) -> Value {
    let comparison: Vec<Value> = summaries
        .iter()
        .map(|s| {
            json!({
                "agent": s.agent,
                "episodes": s.episodes,
                "success_rate": s.success_rate,
                "outcome_match_rate": s.outcome_match_rate,
                "pass_hat_k": s.pass_hat_k,
                "violations_per_episode": s.violations_per_episode,
                "blocking_violation_rate": s.blocking_violation_rate,
            })
        })
        .collect();
    json!({ "comparison": comparison, "runs": summaries })
}
