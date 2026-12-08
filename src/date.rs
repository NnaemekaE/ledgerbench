//! Calendar dates for the simulated clock.
//!
//! The environment never reads the wall clock. Every date is a [`SimDate`], stored as
//! a day count since 1970-01-01 and serialized as a strict ISO 8601 calendar string
//! (`YYYY-MM-DD`). Conversions use the proleptic Gregorian calendar (Howard Hinnant's
//! `days_from_civil` algorithm), so day arithmetic such as dispute windows is exact.

use std::fmt;
use std::str::FromStr;

use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

/// A calendar date on the simulated clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SimDate {
    days: i64,
}

impl SimDate {
    /// Builds a date from year, month (1 to 12), and day. Returns `None` for dates
    /// that do not exist, such as 2026-02-30.
    pub fn from_ymd(year: i32, month: u32, day: u32) -> Option<Self> {
        if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
            return None;
        }
        Some(Self {
            days: days_from_civil(i64::from(year), i64::from(month), i64::from(day)),
        })
    }

    /// Parses a strict `YYYY-MM-DD` string. Any other shape, or a day that does not
    /// exist in the calendar, yields `None`.
    pub fn parse(text: &str) -> Option<Self> {
        let bytes = text.as_bytes();
        if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
            return None;
        }
        let number = |range: std::ops::Range<usize>| -> Option<u32> {
            let mut value = 0u32;
            for &c in &bytes[range] {
                if !c.is_ascii_digit() {
                    return None;
                }
                value = value * 10 + u32::from(c - b'0');
            }
            Some(value)
        };
        let year = i32::try_from(number(0..4)?).ok()?;
        let month = number(5..7)?;
        let day = number(8..10)?;
        Self::from_ymd(year, month, day)
    }

    /// Returns `(year, month, day)`.
    pub fn ymd(self) -> (i32, u32, u32) {
        let (y, m, d) = civil_from_days(self.days);
        (y as i32, m as u32, d as u32)
    }

    /// Days since 1970-01-01 (negative for earlier dates).
    pub fn days_since_epoch(self) -> i64 {
        self.days
    }

    /// Number of days from `self` to `later` (negative when `later` is earlier).
    pub fn days_until(self, later: SimDate) -> i64 {
        later.days - self.days
    }

    /// Returns the date `n` days after `self` (or before, for negative `n`).
    pub fn add_days(self, n: i64) -> Self {
        Self {
            days: self.days + n,
        }
    }
}

impl fmt::Display for SimDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (y, m, d) = self.ymd();
        write!(f, "{y:04}-{m:02}-{d:02}")
    }
}

impl FromStr for SimDate {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| format!("`{s}` is not a valid YYYY-MM-DD date"))
    }
}

impl Serialize for SimDate {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for SimDate {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        SimDate::parse(&text)
            .ok_or_else(|| de::Error::custom(format!("`{text}` is not a valid YYYY-MM-DD date")))
    }
}

fn is_leap(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_is_day_zero() {
        let d = SimDate::from_ymd(1970, 1, 1).map(SimDate::days_since_epoch);
        assert_eq!(d, Some(0));
    }

    #[test]
    fn round_trips_through_text() {
        for text in [
            "2026-03-16",
            "1996-02-29",
            "2000-02-29",
            "1958-06-17",
            "2025-12-31",
        ] {
            let parsed = SimDate::parse(text).map(|d| d.to_string());
            assert_eq!(parsed.as_deref(), Some(text));
        }
    }

    #[test]
    fn rejects_impossible_and_malformed_dates() {
        for text in [
            "2026-02-29",
            "2026-13-01",
            "2026-00-10",
            "2026-1-01",
            "26-01-01",
            "2026/01/01",
            "2026-01-32",
        ] {
            assert!(SimDate::parse(text).is_none(), "{text} should be rejected");
        }
    }

    #[test]
    fn day_differences_cross_month_and_year_boundaries() {
        let clock = SimDate::parse("2026-03-16");
        let cases = [
            ("2026-01-15", 60),
            ("2026-01-14", 61),
            ("2025-12-20", 86),
            ("2026-02-10", 34),
        ];
        for (date, expected) in cases {
            let diff = SimDate::parse(date)
                .zip(clock)
                .map(|(d, c)| d.days_until(c));
            assert_eq!(diff, Some(expected), "{date}");
        }
    }
}
