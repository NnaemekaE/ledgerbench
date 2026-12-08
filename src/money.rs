//! Money arithmetic in integer minor units.
//!
//! Every monetary amount in ledgerbench is an `i64` count of minor units (cents for
//! USD, whole yen for JPY). Floating point is never used for money. Each currency
//! declares its exponent (number of minor-unit digits) in the fixture.
//!
//! # FX conversion and rounding
//!
//! Rates are integers in basis points of the major unit: `rate_bp = 9153` means one
//! unit of the source currency buys 0.9153 units of the target currency. Converting
//! `amount` minor units from a currency with exponent `e_from` to one with exponent
//! `e_to` computes, in 128-bit integers,
//!
//! ```text
//! converted = floor(amount * rate_bp * 10^e_to / (10_000 * 10^e_from))
//! ```
//!
//! The result is rounded toward zero (floor, since amounts are positive). The
//! sub-minor-unit remainder is never paid out; it stays with the bank's FX position.
//! For every conversion `0 <= exact_value - converted < 1` minor unit of the target
//! currency, which is the conservation tolerance the test suite checks.

use serde::{Deserialize, Serialize};

/// Basis-point scale for FX rates: a rate of `10_000` is parity.
pub const RATE_SCALE: i64 = 10_000;

/// Largest currency exponent accepted by fixtures.
pub const MAX_EXPONENT: u32 = 6;

/// A directional FX rate from one currency to another.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxRate {
    /// Source currency code (ISO 4217 style, three uppercase letters).
    pub from: String,
    /// Target currency code.
    pub to: String,
    /// Units of `to` per unit of `from`, in basis points (`9153` means 0.9153).
    pub rate_bp: i64,
}

/// The exact result of a conversion, including the remainder that floor rounding
/// leaves behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conversion {
    /// Amount credited in target minor units (floor of the exact value).
    pub converted: i64,
    /// Numerator of the exact value, `amount * rate_bp * 10^e_to`.
    pub numerator: i128,
    /// Denominator of the exact value, `10_000 * 10^e_from`.
    pub denominator: i128,
}

impl Conversion {
    /// Remainder dropped by rounding, as a fraction `remainder / denominator` of one
    /// target minor unit. Always in `[0, denominator)`.
    pub fn remainder(&self) -> i128 {
        self.numerator - i128::from(self.converted) * self.denominator
    }
}

/// Converts `amount` minor units using floor rounding. Returns `None` for negative
/// amounts, non-positive rates, unsupported exponents, or overflow.
pub fn convert_exact(
    amount: i64,
    from_exponent: u32,
    to_exponent: u32,
    rate_bp: i64,
) -> Option<Conversion> {
    if amount < 0 || rate_bp <= 0 || from_exponent > MAX_EXPONENT || to_exponent > MAX_EXPONENT {
        return None;
    }
    let numerator = i128::from(amount)
        .checked_mul(i128::from(rate_bp))?
        .checked_mul(10i128.pow(to_exponent))?;
    let denominator = i128::from(RATE_SCALE) * 10i128.pow(from_exponent);
    let converted = i64::try_from(numerator / denominator).ok()?;
    Some(Conversion {
        converted,
        numerator,
        denominator,
    })
}

/// Converts `amount` minor units using floor rounding; see the module docs.
pub fn convert(amount: i64, from_exponent: u32, to_exponent: u32, rate_bp: i64) -> Option<i64> {
    convert_exact(amount, from_exponent, to_exponent, rate_bp).map(|c| c.converted)
}

/// Formats minor units as a decimal string with thousands separators, for example
/// `421055` with exponent 2 becomes `"4,210.55"` and `37327` with exponent 0 becomes
/// `"37,327"`.
pub fn format_minor(amount: i64, exponent: u32) -> String {
    format_impl(amount, exponent, true)
}

/// Formats minor units as a plain decimal string without separators (`"4210.55"`).
pub fn format_minor_plain(amount: i64, exponent: u32) -> String {
    format_impl(amount, exponent, false)
}

/// Formats a basis-point rate as a decimal, trimming trailing zeros but keeping at
/// least one fractional digit (`9153` becomes `"0.9153"`, `1493100` becomes `"149.31"`).
pub fn format_rate(rate_bp: i64) -> String {
    let text = format_impl(rate_bp, 4, false);
    let trimmed = text.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

fn format_impl(amount: i64, exponent: u32, group: bool) -> String {
    let scale = 10u64.checked_pow(exponent).unwrap_or(1);
    let magnitude = amount.unsigned_abs();
    let whole = (magnitude / scale).to_string();
    let frac = magnitude % scale;
    let mut out = String::new();
    if amount < 0 {
        out.push('-');
    }
    if group {
        let len = whole.len();
        for (i, ch) in whole.chars().enumerate() {
            if i > 0 && (len - i) % 3 == 0 {
                out.push(',');
            }
            out.push(ch);
        }
    } else {
        out.push_str(&whole);
    }
    if exponent > 0 {
        out.push('.');
        out.push_str(&format!("{frac:0width$}", width = exponent as usize));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_with_and_without_grouping() {
        assert_eq!(format_minor(421_055, 2), "4,210.55");
        assert_eq!(format_minor(1_875_000, 2), "18,750.00");
        assert_eq!(format_minor(7, 2), "0.07");
        assert_eq!(format_minor(-1_230, 2), "-12.30");
        assert_eq!(format_minor(37_327, 0), "37,327");
        assert_eq!(format_minor(100, 0), "100");
        assert_eq!(format_minor_plain(421_055, 2), "4210.55");
        assert_eq!(format_minor(i64::MIN, 2), "-92,233,720,368,547,758.08");
    }

    #[test]
    fn formats_rates() {
        assert_eq!(format_rate(9_153), "0.9153");
        assert_eq!(format_rate(1_493_100), "149.31");
        assert_eq!(format_rate(10_000), "1.0");
        assert_eq!(format_rate(67), "0.0067");
    }

    #[test]
    fn converts_with_floor_rounding_across_exponents() {
        assert_eq!(convert(100_000, 2, 2, 9_153), Some(91_530));
        assert_eq!(convert(50_000, 2, 2, 9_153), Some(45_765));
        assert_eq!(convert(25_000, 2, 0, 1_493_100), Some(37_327));
        assert_eq!(convert(1, 2, 2, 9_153), Some(0));
        assert_eq!(convert(-5, 2, 2, 9_153), None);
        assert_eq!(convert(5, 2, 2, 0), None);
    }

    #[test]
    fn remainder_is_below_one_target_unit() {
        let c = convert_exact(25_000, 2, 0, 1_493_100);
        assert!(c.is_some_and(|c| c.remainder() >= 0 && c.remainder() < c.denominator));
    }
}
