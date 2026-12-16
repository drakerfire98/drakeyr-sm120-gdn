//! Integer changes to a single unambiguous quantity in user turns.
//! The result is private to verification. Retries receive only operands.
use super::{LazyLock, Regex};
use serde_json::{json, Value};

pattern!(
    CHANGE,
    r"(?ix)^(?:please\x20)?(?:
        (?P<op>add|subtract)\x20(?P<amount>[a-z0-9-]+)
            (?:\x20(?P<unit>points?))?
            (?:\x20(?P<prep>to|from)\x20(?P<target>.+?)|\x20(?P<again>again))?
      | (?P<verb>increase|decrease)\x20(?P<field>.+?)\x20by\x20(?P<size>[a-z0-9-]+)
    )$"
);
pattern!(
    IDENTIFIER,
    r"(?i)\b(?:id|identifier|code|pin|password|passcode|account|phone|key|serial|tag|badge|label|name)\b|(?:^| )number$"
);

pattern!(SPLIT_DIGITS, r"[0-9]\s+[0-9]");

pub(super) fn can_adjust(key: &str) -> bool {
    !IDENTIFIER.is_match(key) || key.eq_ignore_ascii_case("number")
}

fn magnitude(text: &str) -> Option<i64> {
    let small = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    if text.bytes().all(|b| b.is_ascii_digit()) {
        return text.parse().ok();
    }
    if let Some(n) = small.iter().position(|s| text.eq_ignore_ascii_case(s)) {
        return Some(n as i64);
    }
    let (tens, ones) = text
        .split_once('-')
        .map_or((text, None), |(t, o)| (t, Some(o)));
    let n = [
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ]
    .iter()
    .position(|s| tens.eq_ignore_ascii_case(s))? as i64
        + 2;
    let extra = match ones {
        None => 0,
        Some(o) => {
            small[1..10]
                .iter()
                .position(|s| o.eq_ignore_ascii_case(s))? as i64
                + 1
        }
    };
    Some(n * 10 + extra)
}

pub(super) fn offset(op: &str, amount: &str) -> Option<i64> {
    let n = magnitude(amount)?;
    match op.to_ascii_lowercase().as_str() {
        "plus" | "add" | "increase" => Some(n),
        "minus" | "subtract" | "decrease" => Some(-n),
        _ => None,
    }
}

pub(super) struct Change<'a> {
    pub target: Option<&'a str>,
    pub points: bool,
    pub repeat: bool,
    pub delta: i64,
}

pub(super) fn change(text: &str) -> Option<Change<'_>> {
    let text = text.trim();
    let c = CHANGE.captures(text.strip_suffix('.').unwrap_or(text))?;
    let op = c.name("op").or_else(|| c.name("verb"))?.as_str();
    let amount = c.name("amount").or_else(|| c.name("size"))?.as_str();
    if let Some(prep) = c.name("prep") {
        if prep.as_str().eq_ignore_ascii_case("to") != op.eq_ignore_ascii_case("add") {
            return None;
        }
    }
    Some(Change {
        target: c
            .name("target")
            .or_else(|| c.name("field"))
            .map(|m| m.as_str()),
        points: c.name("unit").is_some(),
        repeat: c.name("again").is_some(),
        delta: offset(op, amount)?,
    })
}

pub(super) struct Calculation {
    answer: i64,
    expression: String,
    indices: Vec<usize>,
    previous_delta: Option<i64>,
    subtotal: i64,
}

impl Calculation {
    pub fn start(initial: &str) -> Option<Self> {
        let answer = initial.parse::<i64>().ok()?;
        // Avoid treating a zero-padded identifier as a count.
        if answer.to_string() != initial {
            return None;
        }
        Some(Self {
            answer,
            expression: initial.to_owned(),
            indices: vec![],
            previous_delta: None,
            subtotal: answer,
        })
    }

    pub fn apply(&mut self, delta: i64, index: Option<usize>, repeat: bool) -> Option<()> {
        if repeat && self.previous_delta != Some(delta) {
            return None;
        }
        // Don't crowd the prompt or try to summarize an unbounded transcript.
        if self.indices.len() >= 24 {
            return None;
        }
        let next = self.answer.checked_add(delta)?;
        self.subtotal = self.answer;
        self.answer = next;
        let sign = if delta < 0 { '-' } else { '+' };
        self.expression
            .push_str(&format!(" {sign} {}", delta.unsigned_abs()));
        if let Some(i) = index {
            self.indices.push(i);
        }
        self.previous_delta = Some(delta);
        Some(())
    }

    pub fn metadata(&self) -> Value {
        json!({"expression":self.expression,"history_indices":self.indices})
    }

    /// Accept the original expression or the last operation on an independently
    /// verified subtotal. Never execute model-supplied expressions.
    pub fn equation<'a>(&self, text: &'a str) -> Option<&'a str> {
        let raw = text.strip_suffix('.').unwrap_or(text);
        let (lhs, rhs) = raw.split_once('=')?;
        if lhs.len() > 1024 || SPLIT_DIGITS.is_match(lhs) {
            return None;
        }
        let lhs = lhs.replace('−', "-");
        let compact = lhs.chars().filter(|c| !c.is_ascii_whitespace());
        if !compact
            .clone()
            .eq(self.expression.chars().filter(|c| *c != ' '))
        {
            let last = self.previous_delta?;
            let final_step = format!("{}{:+}", self.subtotal, last);
            if !compact.eq(final_step.chars()) {
                return None;
            }
        }
        let rhs = rhs.trim();
        let span = rhs
            .strip_prefix("**")
            .and_then(|s| s.strip_suffix("**"))
            .unwrap_or(rhs);
        self.agrees(span).then_some(span)
    }

    pub fn agrees(&self, span: &str) -> bool {
        span == self.answer.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_and_replay() {
        assert_eq!(magnitude("twenty-one"), Some(21));
        for s in [
            "twenty-ten",
            "-1",
            "6.0",
            "1,200",
            "one-more",
            "three-ten",
            "",
        ] {
            assert_eq!(magnitude(s), None, "{s}");
        }
        assert!(change("Subtract 5 to balance.").is_none());
        assert!(change("Add two from balance.").is_none());
        assert!(Calculation::start("029").is_none());
        let mut c = Calculation::start("9").unwrap();
        assert!(c.apply(2, Some(2), true).is_none());
        c.apply(-10, Some(2), false).unwrap();
        c.apply(-10, Some(4), true).unwrap();
        assert!(c.agrees("-11"));
        assert_eq!(c.equation("-1 - 10 = -11"), Some("-11"));
        assert!(c.equation("-3 - 8 = -11").is_none());
        assert_eq!(c.equation("9 - 10 − 10 = **-11**."), Some("-11"));
        for false_eq in [
            "9 - 10 - 10 = -10",
            "9 - 20 = -11",
            "9 - 1 0 - 10 = -11",
            "9 + 10 + 10 = -11",
            "9 - 10 - 10 = -11 or 2",
            "9 - 10 - 10 = -11 = -11",
        ] {
            assert!(c.equation(false_eq).is_none(), "{false_eq}");
        }
        assert_eq!(
            c.metadata(),
            json!({"expression":"9 - 10 - 10","history_indices":[2,4]})
        );
        assert!(Calculation::start(&i64::MAX.to_string())
            .unwrap()
            .apply(1, None, false)
            .is_none());
        assert!(Calculation::start(&i64::MIN.to_string())
            .unwrap()
            .apply(-1, None, false)
            .is_none());
    }
}
