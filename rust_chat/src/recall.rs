//! Resolve an explicitly named field in the current request's user turns.
//! A selection is a pointer to evidence, never an answer generator.
use super::{capture, totals, LazyLock, Regex, ATOM, HEDGE, LABEL, SCALAR};
use serde_json::{json, Value};

pattern!(
    QUESTION,
    r"(?i)^\s*what(?:'s| is| was) (?:the |my |our |your )?(?:(original|initial|first|current|latest|new|newest|confirmed|updated) )?(?:value of (?:the )?)?([\pL][\pL\pN_-]*(?: [\pL][\pL\pN_-]*){0,3}?)(?: (originally|initially|now|currently))?(?: (plus|minus) ([0-9a-z-]+))?\s*\?\s*(.*?)\s*$"
);
pattern!(
    FORMAT,
    r"(?i)^(?:(?:please )?(?:reply|answer|respond|return|say|output|give)(?: me)?(?: with)? )?(?:(?:only|just) (?:the )?([\pL_-]+)|(?:the )?([\pL_-]+) only|(?:one|a single) (?:word|number)(?: only)?)[.!]?$"
);
pattern!(
    FIELD,
    r"(?i)^(?:(my|our|your|the) )?(?:(original|first|initial|current|latest|new|newest|confirmed|updated) )?(?:value of (?:the )?)?([\pL][\pL\pN_-]*(?: [\pL][\pL\pN_-]*){0,3})$"
);
pattern!(
    ASSERTION,
    r"(?i)^(?:(?:correction|confirmed)[,:] +)?(.+?)(?: (?:is|was) (?:now |still |changed to |set to )?| used to be | *[=:] *)(\S+)$"
);
pattern!(
    ASSIGN,
    r"(?i)^(?:(?:i |we )?(?:set|change|changed|update|updated|switch|switched) (.+?) to|(?:we |i )?started with (.+)) (\S+)$"
);
pattern!(
    UNCLEAR,
    r"(?i)\b(?:not|or|if|unless|might|may|maybe|could|should|would|never|instead|tomorrow|until|pending|later|proposed|suggested|considering|considered|probably|possibly|unknown|unsure|tentative|cancel|forget|ignore|actually|it|this|that|other|next|previous|no longer|don't)\b"
);
pattern!(
    FIRST,
    r"(?i)^(?:original|originally|initial|initially|first)$"
);
pattern!(
    MOMENT,
    r"(?i)^(?:current|currently|latest|now|new|newest|confirmed|updated)$"
);

pattern!(
    CURRENT_LABEL,
    r"(?i)\b(?:latest|current|now|new|newest|confirmed|updated)\b"
);
pattern!(
    OLD_LABEL,
    r"(?i)\b(?:initial|original|first|originally|initially)\b"
);

// Keep proposals separate from factual assignments even if they appear last.
// Only complete, single-clause statements qualify. "might be X" can express
// uncertainty about the current value and cannot be discarded as a plan.
pattern!(
    PROPOSAL,
    r"(?ix)^(?:
        (?:(?P<owner>our|my|the)\x20 )?(?:proposed|tentative|suggested)\x20(?P<label>.+?)\x20is
      | (?:(?:we|i)\x20(?:may|might|could)\x20(?:change|switch|move)
           |(?:(?:we\x20are|i\x20am)\x20considering|(?:we|i)\x20considered)\x20(?:changing|switching|moving))
        (?:\x20(?P<object>.+?))?\x20to
      | (?P<subject>.+?)\x20(?:may|might|could)\x20(?:change|switch|move)\x20to
    )\x20(?P<value>\S+)(?:\x20(?:later|tomorrow|instead))?$"
);
pattern!(
    COMPLETED,
    r"(?i)^(?:we|i) (?:switched|moved|changed|updated)(?: it)? to (\S+)$"
);
pattern!(
    ACK,
    r"(?i)^(?:ok(?:ay)?|sure|right|all right|fine|understood|got it|noted|yes|alright|thanks|acknowledged)[.!]?$"
);

#[derive(Clone, Copy, PartialEq)]
enum Event {
    Present,
    Past,
    Recalled,
    Proposed,
}

// Only strip a presentation label, never a preceding answer or explanation.
pattern!(
    ANSWER_LABEL,
    r"(?i)^(?:\*\*(?:final )?answer:\*\*|\*\*(?:final )?answer\*\*:|(?:final )?answer:)\s*"
);

pattern!(
    THIRD_PARTY,
    r"(?i)^(?:my|our|your) [\pL-]+['’]s ([\pL][\pL\pN_-]*(?: [\pL][\pL\pN_-]*){0,3}) is (?:now )?([^\s.]+)\.?$"
);

fn same_key(name: &str, key: &str) -> bool {
    name.eq_ignore_ascii_case(key) && (key.len() != 1 || name == key)
}

struct Fact<'a> {
    owner: Option<&'a str>,
    // An unqualified "we switched to X" needs one unambiguous antecedent.
    key: Option<&'a str>,
    value: &'a str,
    initial: bool,
    updated: bool,
    event: Event,
}

fn scalar(value: &str) -> Option<&str> {
    (value.len() <= 80
        && (ATOM.is_match(value) || SCALAR.is_match(value))
        && !UNCLEAR.is_match(value)
        && !HEDGE.is_match(value))
    .then_some(value)
}

fn fact(s: &str) -> Option<Fact<'_>> {
    let s = s.trim().strip_suffix('.').unwrap_or(s.trim());
    if HEDGE.is_match(s) {
        return None;
    }
    if let Some(c) = COMPLETED.captures(s) {
        return Some(Fact {
            owner: None,
            key: None,
            value: scalar(c.get(1)?.as_str())?,
            initial: false,
            updated: true,
            event: Event::Present,
        });
    }
    if let Some(c) = PROPOSAL.captures(s) {
        let field = c
            .name("label")
            .or_else(|| c.name("object"))
            .or_else(|| c.name("subject"));
        let mut owner = c.name("owner").map(|m| m.as_str());
        let key = match field.map(|m| m.as_str()) {
            None => None,
            Some(name) if name.eq_ignore_ascii_case("it") && c.name("label").is_none() => None,
            Some(field) => {
                if UNCLEAR.is_match(field) {
                    return None;
                }
                let f = FIELD.captures(field)?;
                if f.get(2).is_some() || (c.name("label").is_some() && f.get(1).is_some()) {
                    return None;
                }
                owner = owner.or_else(|| f.get(1).map(|m| m.as_str()));
                Some(f.get(3)?.as_str())
            }
        };
        return Some(Fact {
            owner: owner.filter(|o| !o.eq_ignore_ascii_case("the")),
            key,
            value: scalar(c.name("value")?.as_str())?,
            initial: false,
            updated: false,
            event: Event::Proposed,
        });
    }
    if UNCLEAR.is_match(s) {
        return None;
    }
    let (field, value, initial, updated, event) = if let Some(c) = ASSERTION.captures(s) {
        let clause = s[c.get(1)?.end()..c.get(2)?.start()]
            .trim()
            .to_ascii_lowercase();
        let event = match clause.as_str() {
            "used to be" => Event::Recalled,
            "was" | "was still" => Event::Past,
            _ => Event::Present,
        };
        (
            c.get(1)?,
            c.get(2)?,
            false,
            clause.contains("changed") || clause.contains("now") || clause.contains("set to"),
            event,
        )
    } else {
        let c = ASSIGN.captures(s)?;
        (
            c.get(1).or_else(|| c.get(2))?,
            c.get(3)?,
            c.get(2).is_some(),
            c.get(1).is_some(),
            if c.get(2).is_some() {
                Event::Past
            } else {
                Event::Present
            },
        )
    };
    let f = FIELD.captures(field.as_str())?;
    let qualifier = f.get(2).map_or("", |m| m.as_str());
    let initial = initial || FIRST.is_match(qualifier);
    Some(Fact {
        owner: f
            .get(1)
            .map(|m| m.as_str())
            .filter(|o| !o.eq_ignore_ascii_case("the")),
        key: Some(f.get(3)?.as_str()),
        value: scalar(value.as_str())?,
        initial,
        updated: updated || MOMENT.is_match(qualifier),
        event: if initial { Event::Past } else { event },
    })
}

pub(super) struct Source<'a> {
    index: usize,
    key: &'a str,
    first: bool,
    value: &'a str,
    numeric: bool,
    subject_index: Option<usize>,
    calculation: Option<totals::Calculation>,
    keep_equation: bool,
    separated_owner: Option<&'static str>,
}

impl Source<'_> {
    pub(super) fn is_calculation(&self) -> bool {
        self.calculation.is_some()
    }
    fn adjust(&mut self, delta: i64, index: Option<usize>, repeat: bool) -> Option<()> {
        if self.calculation.is_none() {
            self.calculation = Some(totals::Calculation::start(self.value)?);
        }
        self.calculation.as_mut()?.apply(delta, index, repeat)
    }

    fn matches(&self, span: &str) -> bool {
        match &self.calculation {
            Some(c) => c.agrees(span),
            None => span == self.value,
        }
    }
    pub(super) fn metadata(&self) -> Value {
        // Selection provenance is independent of the generated value.
        let mut fields = json!({"history_index":self.index,"selection":if self.first {"original"} else {"latest"}});
        if self.separated_owner.is_some() {
            fields["separated_owners"] = json!(true);
            fields["field"] = json!(self.key);
        }
        if let Some(i) = self.subject_index {
            fields["subject_index"] = json!(i);
        }
        if let Some(c) = &self.calculation {
            fields["calculation"] = c.metadata();
        }
        fields
    }
    // Compare against the field but return only a span of model output.
    pub(super) fn checked<'s>(&self, reply: &'s str) -> Option<&'s str> {
        // Repeated single-value labels are only presentation noise when
        // every line independently agrees. Never pick one of two answers.
        let mut lines = reply.lines().map(str::trim).filter(|s| !s.is_empty());
        let first = self.check_line(lines.next()?)?;
        match lines.next() {
            None => Some(first),
            Some(second) if self.check_line(second) == Some(first) && lines.next().is_none() => {
                Some(first)
            }
            _ => None,
        }
    }
    fn check_line<'s>(&self, reply: &'s str) -> Option<&'s str> {
        if self.matches(reply) {
            return Some(reply);
        }
        if (self.first && CURRENT_LABEL.is_match(reply))
            || (!self.first && OLD_LABEL.is_match(reply))
        {
            return None;
        }
        let reply = ANSWER_LABEL
            .find(reply)
            .map_or(reply, |m| &reply[m.end()..]);
        // A first-person claim from the assistant reverses the perspective
        // of the user's original "my". Do not strip a conflicting speaker.
        if let Some(owner) = self.separated_owner {
            if let Some((who, _)) = reply.split_once(' ') {
                if matches!(who.to_ascii_lowercase().as_str(), "my" | "your" | "our") {
                    let expected = match owner {
                        "my" => "your",
                        "your" => "my",
                        _ => "our",
                    };
                    if !who.eq_ignore_ascii_case(expected) {
                        return None;
                    }
                }
            }
        }
        if let Some(calculation) = &self.calculation {
            if reply.contains('=') {
                let result = calculation.equation(reply)?;
                return Some(if self.keep_equation { reply } else { result });
            }
        }
        // A reverse label is only presentation when the entire predicate
        // names this exact field, including the requested time qualifier.
        if let Some((span, predicate)) = reply.strip_suffix('.').unwrap_or(reply).split_once(' ') {
            let subject = predicate.strip_prefix("is the ").or_else(|| {
                if self.first {
                    predicate.strip_prefix("was the ")
                } else {
                    None
                }
            });
            if let Some((when, field)) = subject.and_then(|s| s.split_once(' ')) {
                let same_time = if self.first {
                    FIRST.is_match(when)
                } else {
                    MOMENT.is_match(when)
                };
                if same_time
                    && field.eq_ignore_ascii_case(self.key)
                    && (self.key.len() != 1 || field == self.key)
                    && self.matches(span)
                {
                    return Some(span);
                }
            }
        }
        let raw = if HEDGE.is_match(reply) || UNCLEAR.is_match(reply) {
            reply
        } else {
            capture(&LABEL, reply).trim()
        };
        let raw = raw.strip_suffix('.').unwrap_or(raw);
        let raw = if self.first {
            raw.strip_prefix("originally ")
        } else {
            raw.strip_prefix("now ")
        }
        .unwrap_or(raw);
        let span = raw
            .strip_prefix("**")
            .and_then(|s| s.strip_suffix("**"))
            .or_else(|| {
                raw.strip_prefix('\x60')
                    .and_then(|s| s.strip_suffix('\x60'))
            })
            .or_else(|| {
                raw.strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .map(|s| s.strip_suffix('.').unwrap_or(s))
            })
            .unwrap_or(raw);
        (self.matches(span) && (!self.numeric || SCALAR.is_match(span))).then_some(span)
    }
}

// A brief introduction of a label can look like a request to write code.
// Only advise on literal identifier declarations, never arbitrary personal
// disclosures, a tool task, or a dialogue with earlier instructions.
pattern!(
    PERSONAL_LABEL,
    r"(?i)^(?:(?:favorite|preferred|account|team|user) )?(?:city|location|country|region|color|colour|alias|handle|code|label|tag|badge|team|identifier|username|score|count|total)$"
);

pub(super) fn declared_field<'a>(q: &'a str, turns: &Value) -> Option<&'a str> {
    if q.len() > 240 || !ASSERTION.is_match(q.trim().trim_end_matches('.')) {
        return None;
    }
    let item = fact(q)?;
    let key = item.key?;
    if item.event != Event::Present || item.owner.is_none() || !PERSONAL_LABEL.is_match(key) {
        return None;
    }
    if matches!(
        key.to_ascii_lowercase().as_str(),
        "score" | "count" | "total"
    ) && !SCALAR.is_match(item.value)
    {
        return None;
    }
    let turns = turns.as_array()?;
    if turns.len() > 128 {
        return None;
    }
    for turn in turns {
        match turn["role"].as_str()? {
            "assistant" => continue,
            "user" => {
                let s = turn["content"].as_str()?;
                if s.len() > 240 {
                    return None;
                }
                let prior = fact(s)?;
                if prior.owner.is_none() || !PERSONAL_LABEL.is_match(prior.key?) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(key)
}

// A declaration is evidence from this user turn. Keep any natural
// short readback only if it both names the field and repeats its value.
pub(super) fn readback<'a>(q: &str, turns: &Value, reply: &'a str) -> Option<Option<&'a str>> {
    let key = declared_field(q, turns)?;
    let item = fact(q)?;
    let trim = reply.trim();
    // A directly attributed quote is admissible only if the complete,
    // unchanged statement is the whole quotation, with no commentary.
    if let Some(quote) = trim
        .strip_prefix("The user says \"")
        .or_else(|| trim.strip_prefix("You said \""))
        .and_then(|s| s.strip_suffix('"'))
    {
        return Some((quote == q.trim()).then_some(trim));
    }
    let owner = match item.owner?.to_ascii_lowercase().as_str() {
        "my" => "your",
        "your" => "my",
        "our" => "our",
        _ => return None,
    };
    let (raw, labeled) = if let Some((subject, value)) = trim.split_once(" is ") {
        let Some(f) = FIELD.captures(subject) else {
            return Some(None);
        };
        if f.get(2).is_some()
            || !same_key(&f[3], key)
            || f.get(1).is_some_and(|o| {
                !o.as_str().eq_ignore_ascii_case("the") && !o.as_str().eq_ignore_ascii_case(owner)
            })
        {
            return Some(None);
        }
        (value, true)
    } else {
        (
            ANSWER_LABEL
                .find(trim)
                .map_or(trim, |m| trim[m.end()..].trim()),
            false,
        )
    };
    let raw = raw.strip_suffix('.').unwrap_or(raw);
    let raw = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .map(|s| s.strip_suffix('.').unwrap_or(s))
        .or_else(|| raw.strip_prefix("**").and_then(|s| s.strip_suffix("**")))
        .unwrap_or(raw);
    Some((raw == item.value).then_some(if labeled { trim } else { raw }))
}

// Parse the user's actual request. A standalone named change must get
// the same arithmetic check as a later question about the result.
struct Lookup<'a> {
    key: &'a str,
    number: bool,
    target: String,
    first: bool,
    requested_owner: Option<&'static str>,
    offset: Option<i64>,
}

fn lookup(q: &str) -> Option<Lookup<'_>> {
    if q.len() > 240 || UNCLEAR.is_match(q) {
        return None;
    }
    if let Some(step) = totals::change(q) {
        let f = FIELD.captures(step.target?)?;
        let key = f.get(3)?.as_str();
        if f.get(2).is_some()
            || !totals::can_adjust(key)
            || (step.points && !matches!(key.to_ascii_lowercase().as_str(), "score" | "points"))
        {
            return None;
        }
        let requested_owner = match f.get(1).map(|m| m.as_str().to_ascii_lowercase()).as_deref() {
            Some("my") => Some("my"),
            Some("your") => Some("your"),
            Some("our") => Some("our"),
            _ => None,
        };
        return Some(Lookup {
            key,
            number: true,
            target: "integer".into(),
            first: false,
            requested_owner,
            offset: Some(step.delta),
        });
    }
    let c = QUESTION.captures(q)?;
    let key = c.get(2)?.as_str();
    let key_last = key.split_whitespace().last()?;
    let f = FORMAT.captures(c.get(6)?.as_str())?;
    let target = f
        .get(1)
        .or_else(|| f.get(2))
        .map_or("", |m| m.as_str())
        .to_lowercase();
    let number = matches!(target.as_str(), "number" | "integer" | "digits")
        || f[0].to_lowercase().contains("one number")
        || f[0].to_lowercase().contains("single number");
    if !matches!(
        target.as_str(),
        "" | "number" | "integer" | "digits" | "word" | "value" | "answer" | "result"
    ) && !key_last.eq_ignore_ascii_case(&target)
    {
        return None;
    }
    let q_lower = q.trim().to_lowercase();
    let moment = match c.get(1).or_else(|| c.get(3)) {
        Some(m) => m.as_str(),
        None if q_lower.starts_with("what is ") || q_lower.starts_with("what's ") => "current",
        None => return None,
    };
    if c.get(1).is_some() && c.get(3).is_some() && FIRST.is_match(&c[1]) != FIRST.is_match(&c[3]) {
        return None;
    }
    let first = FIRST.is_match(moment);
    let subject = q_lower.split_once(' ').map_or("", |(_, s)| s);
    let subject = subject
        .strip_prefix("is ")
        .or_else(|| subject.strip_prefix("was "))
        .unwrap_or(subject);
    let requested_owner = if subject.starts_with("my ") {
        Some("my")
    } else if subject.starts_with("our ") {
        Some("our")
    } else if subject.starts_with("your ") {
        if key.eq_ignore_ascii_case("name") {
            return None;
        }
        Some("your")
    } else {
        None
    };
    let offset = match c.get(4) {
        Some(op) => Some(totals::offset(op.as_str(), c.get(5)?.as_str())?),
        None => None,
    };
    Some(Lookup {
        key,
        number,
        target,
        first,
        requested_owner,
        offset,
    })
}

pub(super) fn select<'a>(q: &'a str, turns: &'a Value) -> Option<Source<'a>> {
    let Lookup {
        key,
        number,
        target,
        first,
        requested_owner,
        offset,
    } = lookup(q)?;
    let key_last = key.split_whitespace().last()?;
    let mut owner = requested_owner;
    let mut other_owner = false;
    let mut counterpart = None::<&str>;
    let mut unowned = false;
    let mut owned = false;
    let mut has_delta = false;
    let mut selected: Option<Source> = None;
    let mut confirmed: Vec<&str> = Vec::new();
    let mut last_named = None;
    let mut has_present = false;
    let mut can_identify_first = false;
    let mut has_proposal = false;
    let mut single_subject = true;
    let mut changed = false;
    let turns = turns.as_array()?;
    if turns.len() > 128 {
        return None;
    }
    for (index, turn) in turns.iter().enumerate() {
        let content = turn["content"].as_str()?;
        let mentions = || {
            content
                .split(|ch: char| !ch.is_alphanumeric() && ch != '_' && ch != '-')
                .any(|token| token.eq_ignore_ascii_case(key_last))
        };
        match turn["role"].as_str()? {
            "assistant" => {
                single_subject &= content.len() <= 80 && ACK.is_match(content.trim());
                continue;
            }
            "user" => {}
            "system" | "developer" if !mentions() => continue,
            _ => return None,
        }
        if content.len() > 400 {
            return None;
        }
        // Updates are evaluated only against a confirmed, current numerical
        // field. Never apply an implicit delta across two possible subjects.
        if let Some(step) = totals::change(content) {
            if !number
                || target == "digits"
                || !totals::can_adjust(key)
                || !has_present
                || (step.points && !matches!(key.to_ascii_lowercase().as_str(), "score" | "points"))
            {
                return None;
            }
            if let Some(label) = step.target {
                let fields = FIELD.captures(label)?;
                if fields.get(2).is_some() || !same_key(fields.get(3)?.as_str(), key) {
                    return None;
                }
                let explicit = fields
                    .get(1)
                    .map(|m| m.as_str())
                    .filter(|o| !o.eq_ignore_ascii_case("the"));
                if let Some(person) = explicit {
                    if counterpart.is_some_and(|o| person.eq_ignore_ascii_case(o)) && owned {
                        // A change to the explicitly named other person's field
                        // leaves this person's current value untouched.
                        continue;
                    }
                    if owner.is_none_or(|o| !o.eq_ignore_ascii_case(person)) {
                        return None;
                    }
                } else if other_owner {
                    return None;
                }
            } else if !single_subject || other_owner {
                return None;
            }
            let base = *confirmed.last()?;
            if !first {
                selected
                    .as_mut()?
                    .adjust(step.delta, Some(index), step.repeat)?;
            } else if totals::Calculation::start(base).is_none() {
                return None;
            }
            changed = true;
            has_delta = true;
            continue;
        }
        // A directly named third party's field does not belong to the
        // speaker. A bare field name later would make ownership unclear.
        if let Some(c) = THIRD_PARTY.captures(content.trim()) {
            if requested_owner.is_none()
                || !same_key(c.get(1)?.as_str(), key)
                || UNCLEAR.is_match(content)
                || HEDGE.is_match(content)
                || scalar(c.get(2)?.as_str()).is_none()
                || unowned
            {
                return None;
            }
            other_owner = true;
            single_subject = false;
            continue;
        }
        // A conversational update we cannot parse may qualify or retract
        // an earlier assignment. Keep that dialogue on the full model path.
        let fact = fact(content)?;
        if let Some(name) = fact.key {
            if !same_key(name, key) {
                if mentions() {
                    return None;
                }
                single_subject = false;
                continue;
            }
        } else if !single_subject || confirmed.is_empty() {
            return None;
        }
        if let Some(o) = fact.owner {
            if let Some(wanted) = requested_owner {
                if !wanted.eq_ignore_ascii_case(o) {
                    // "My" versus "our" may overlap. Only separate speaker
                    // and addressee when both are explicit in the transcript.
                    if unowned
                        || fact.event == Event::Proposed
                        || !(wanted == "your" || o.eq_ignore_ascii_case("your"))
                    {
                        return None;
                    }
                    if counterpart.is_some_and(|old| !o.eq_ignore_ascii_case(old)) {
                        return None;
                    }
                    counterpart = Some(o);
                    other_owner = true;
                    single_subject = false;
                    continue;
                }
                owned = true;
            } else if o.eq_ignore_ascii_case("your")
                || owner.is_some_and(|old| !o.eq_ignore_ascii_case(old))
            {
                return None;
            }
            owner = Some(o);
        } else if fact.key.is_some() {
            if other_owner {
                return None;
            }
            unowned = true;
        }
        if fact.event == Event::Proposed {
            has_proposal = true;
            continue;
        }
        if fact.event == Event::Recalled && !confirmed.is_empty() {
            // A reminder of an earlier value cannot undo a newer decision.
            if has_delta || confirmed.last()? == &fact.value || !confirmed.contains(&fact.value) {
                return None;
            }
            continue;
        }
        if (fact.initial && (!confirmed.is_empty() || fact.updated))
            || (fact.event == Event::Past && has_present)
        {
            return None;
        }
        if (number && !SCALAR.is_match(fact.value))
            || (target == "integer" && fact.value.contains(['.', 'E', 'e']))
            || (target == "digits" && !fact.value.bytes().all(|b| b.is_ascii_digit()))
        {
            return None;
        }
        if confirmed.is_empty() {
            // A conversation can begin midway through a sequence of changes.
            can_identify_first = !fact.updated;
        } else {
            changed |= fact.updated || fact.value != selected.as_ref()?.value;
        }
        if !first || confirmed.is_empty() {
            selected = Some(Source {
                index,
                key,
                first,
                value: fact.value,
                numeric: number,
                calculation: None,
                separated_owner: None,
                keep_equation: false,
                subject_index: if fact.key.is_none() { last_named } else { None },
            });
        }
        if fact.key.is_some() {
            last_named = Some(index);
        }
        has_present |= fact.event == Event::Present;
        confirmed.push(fact.value);
    }
    let mut source = selected?;
    // A plain change request can show the calculation. Explicit one-value
    // queries still return just the value even when the model shows its work.
    source.keep_equation = offset.is_some() && !q.contains('?');
    if other_owner && owned {
        source.separated_owner = requested_owner;
    }
    if !has_present || (first && !can_identify_first) || (requested_owner == Some("your") && !owned)
    {
        return None;
    }
    if let Some(delta) = offset {
        if !number || target == "digits" || !totals::can_adjust(key) {
            return None;
        }
        source.adjust(delta, None, false)?;
    }
    (changed || has_proposal || (other_owner && owned) || source.calculation.is_some())
        .then_some(source)
}

// Stored status lines describe past attempts, not knowledge or consent.
// The recorder can wrap a second copy in a keyframe/track prefix.
pattern!(TRACK, r"(?i)^\[(?:KF|P|FRAME):[^\]\n]{1,120}\]\s*");
pattern!(
    STATUS,
    r"(?i)^(?:VERIFIED\(|Q=[\s\S]*\|\s*ok=(?:true|false)\b)"
);

pub(super) fn usable_rooms(input: &Value) -> Value {
    let threshold = input["threshold"].as_f64().unwrap_or(1.0);
    let mut hits = Vec::new();
    for h in input["hits"].as_array().into_iter().flatten() {
        let Some(name) = h["name"].as_str() else {
            continue;
        };
        if matches!(name, "ROOM:COOP_MINDGRAPH" | "ROOM:ACTIVE_RUST")
            || !h["score"].as_f64().is_some_and(|n| n >= threshold)
        {
            continue;
        }
        let mut rules: Vec<&str> = Vec::new();
        for raw in h["rules"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            let s = raw.trim();
            let rule = TRACK.find(s).map_or(s, |m| s[m.end()..].trim());
            if rule.is_empty() || STATUS.is_match(rule) || rules.contains(&rule) {
                continue;
            }
            rules.push(rule);
        }
        if !rules.is_empty() {
            let mut clean = h.clone();
            clean["rules"] = json!(rules);
            hits.push(clean);
        }
    }
    json!({"hits":hits})
}

#[test]
fn memory_evidence() {
    let hits = json!({"threshold":0.5,"hits":[
        {"score":0.99,"name":"ROOM:COOP_MINDGRAPH","rules":["Unrelated answer"]},
        {"score":0.99,"name":"ROOM:ACTIVE_RUST","rules":["Stale test"]},
        {"score":0.6,"name":"old","rules":["[KF:RulesPreSim v=0.81] Q=old\nquestion | ok=False | rewinds=1"]},
        {"score":0.9,"name":"space","rules":["VERIFIED(False): old","VERIFIED(True): other","[KF:RulesPreSim v=0.81] use tabs","use tabs","preserve case"]},
        {"score":0.2,"name":"unrelated","rules":["irrelevant"]}]});
    let clean = usable_rooms(&hits);
    assert_eq!(clean["hits"].as_array().unwrap().len(), 1);
    assert_eq!(
        clean["hits"][0]["rules"],
        json!(["use tabs", "preserve case"])
    );
    assert_eq!(hits["hits"][3]["rules"].as_array().unwrap().len(), 5);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn select_value(q: &str, h: &[&str]) -> Option<String> {
        let t = Value::Array(
            h.iter()
                .map(|s| json!({"role":"user","content":s}))
                .collect(),
        );
        select(q, &t).map(|s| s.value.to_owned())
    }
    fn with_users(text: &[&str]) -> Value {
        Value::Array(
            text.iter()
                .map(|s| json!({"role":"user","content":s}))
                .collect(),
        )
    }
    #[test]
    fn multistep_integer_changes_are_verified_from_the_turns() {
        let q = "What is my current score? Only the number.";
        let h = with_users(&[
            "My score is 41.",
            "Add four points.",
            "Subtract 13 from my score.",
        ]);
        let source = select(q, &h).unwrap();
        assert_eq!(
            source.metadata()["calculation"],
            json!({"expression":"41 + 4 - 13","history_indices":[1,2]})
        );
        assert_eq!(source.checked("41+4-13 = 32."), Some("32"));
        assert_eq!(source.checked("32"), Some("32"));
        for wrong in [
            "41",
            "28",
            "41+4-13=31",
            "37 - 5 = 32",
            "32 or 41",
            "-32",
            "032",
        ] {
            assert!(source.checked(wrong).is_none(), "{wrong}");
        }
        let before = select("What is my original score? Only the number.", &h).unwrap();
        assert_eq!(before.checked("41"), Some("41"));
        assert!(!before.is_calculation());
        let extra = select("What is my latest score plus two? Just the integer.", &h).unwrap();
        assert_eq!(extra.checked("34"), Some("34"));
        assert_eq!(
            extra.metadata()["calculation"]["expression"],
            "41 + 4 - 13 + 2"
        );
    }

    #[test]
    fn later_assignment_resets_the_running_total() {
        let q = "What is the current count? Just the number.";
        let h = with_users(&[
            "Count = 31.",
            "Add 5.",
            "The count is now 10.",
            "Subtract twenty-one.",
        ]);
        let s = select(q, &h).unwrap();
        assert_eq!(s.metadata()["history_index"], 2);
        assert_eq!(
            s.metadata()["calculation"],
            json!({"expression":"10 - 21","history_indices":[3]})
        );
        assert_eq!(s.checked("-11"), Some("-11"));
        let old = select("What is the initial count minus 4? Just the number.", &h).unwrap();
        assert_eq!(old.checked("27"), Some("27"));
    }

    #[test]
    fn changes_to_another_person_remain_separate() {
        let t = with_users(&[
            "My score is 31.",
            "Your score is 25.",
            "Add three to your score.",
        ]);
        let user = select("What is my score? Give only the number.", &t).unwrap();
        let assistant = select("What is your score? Give only the number.", &t).unwrap();
        assert_eq!(user.checked("31"), Some("31"));
        assert!(!user.is_calculation());
        assert_eq!(assistant.checked("28"), Some("28"));
        assert!(assistant.checked("25").is_none());
        let t = with_users(&["My score is 31.", "Your score is 25.", "Add three."]);
        assert!(select("What is my score? Only the number.", &t).is_none());
    }

    #[test]
    fn arithmetic_requires_unambiguous_units_fields_and_owners() {
        let q = "What is the current total? Only the number.";
        for turns in [
            vec!["Total = 3.", "Count = 4.", "Add 7."],
            vec!["Total = 10.", "Subtract 1 from cost."],
            vec!["Total = 10.", "Add 3 points."],
            vec!["Total = 10.", "Add 3 again."],
            vec!["Total = 10.", "We might add 2 tomorrow."],
            vec!["Total = 10.", "Increase the total by 20 percent."],
            vec!["Total = 6.2.", "Add three to total."],
            vec!["Total = 9223372036854775807.", "Add 1."],
            vec!["Total = 8.", "Add 2 to the total if approved."],
            vec!["Total = 8.", "Subtract 2 from my total."],
        ] {
            assert!(select(q, &with_users(&turns)).is_none(), "{turns:?}");
        }
        let mixed = json!([{"role":"user","content":"Total = 4."},{"role":"assistant","content":"And what does the fee cost?"},{"role":"user","content":"Add 1."}]);
        assert!(select(q, &mixed).is_none());
        assert!(select(
            "What is my current pin? Only the number.",
            &with_users(&["My pin is 59.", "Add 3."])
        )
        .is_none());
    }

    #[test]
    fn explicit_persons_do_not_replace_each_other() {
        let q = "What is my current badge? Only the badge.";
        let h = with_users(&[
            "My badge is Ash.",
            "Your badge is Blue.",
            "My badge is now Willow.",
            "Your badge is now Cyan.",
        ]);
        let src = select(q, &h).unwrap();
        assert_eq!(src.metadata()["history_index"], 2);
        assert_eq!(src.metadata()["separated_owners"], true);
        assert!(src.checked("Cyan").is_none());
        assert!(src.checked("My badge is Willow.").is_none());
        assert_eq!(src.checked("Your badge is \"Willow\"."), Some("Willow"));
        assert_eq!(src.checked("Your badge is \"Willow.\""), Some("Willow"));
        assert!(src.checked("Your badge is \"Willow. Or Cyan.\"").is_none());
        assert!(src.checked("Your badge is \"Willow or Cyan\".").is_none());
        assert_eq!(src.checked("Willow"), Some("Willow"));
        assert_eq!(
            select("What is your badge? Only the badge.", &h)
                .unwrap()
                .value,
            "Cyan"
        );
        assert_eq!(
            select("What was my original badge? Only the badge.", &h)
                .unwrap()
                .value,
            "Ash"
        );
        assert!(select("What is the current badge? Only the badge.", &h).is_none());
        assert_eq!(
            select_value(q, &["My badge is Spruce.", "My cousin's badge is Frost."]).as_deref(),
            Some("Spruce")
        );
        for t in [
            vec!["Your badge is T.", "My badge is A.", "The badge is R."],
            vec!["My badge is N.", "Our badge is P."],
            vec!["My badge is N.", "Your badge is J.", "We changed it to R."],
            vec!["Your badge is V.", "Your badge is now Q."],
        ] {
            assert!(select(q, &with_users(&t)).is_none(), "{t:?}");
        }
    }

    #[test]
    fn readback_never_uses_a_previous_speaker_or_value() {
        let turns = with_users(&["My badge is Jet."]);
        let q = "Your badge is Mist.";
        assert!(readback(q, &turns, "You said \"Your badge is Mist.\"")
            .unwrap()
            .is_some());
        assert!(readback(q, &turns, "You said \"My badge is Mist.\"")
            .unwrap()
            .is_none());
        assert!(
            readback(q, &turns, "You said \"Your badge is Mist.\" Or Jet.")
                .unwrap()
                .is_none()
        );
        for valid in [
            "Mist",
            "Mist.",
            "My badge is Mist.",
            "The badge is Mist.",
            "The badge is \"Mist.\"",
        ] {
            assert!(readback(q, &turns, valid).unwrap().is_some(), "{valid}");
        }
        for wrong in [
            "Jet",
            "Your badge is Mist.",
            "I am Mist.",
            "The city is Mist.",
            "The badge is Jet.",
            "The badge is Mist. And more.",
            "Jet is a creature.",
        ] {
            assert!(readback(q, &turns, wrong).unwrap().is_none(), "{wrong}");
        }
        assert!(readback("My score is 41.", &json!([]), "41 + 1 = 42")
            .unwrap()
            .is_none());
        assert!(readback("My day was hard.", &json!([]), "hard").is_none());
    }

    #[test]
    fn live_changes_and_introductions() {
        let h = with_users(&["The balance is 14.", "Subtract 1 from the balance."]);
        let s = select("Add 6 to the balance.", &h).unwrap();
        assert_eq!(s.checked("19"), Some("19"));
        assert_eq!(s.checked("13 + 6 = 19."), Some("13 + 6 = 19."));
        assert!(s.checked("14 + 5 = 19").is_none());
        assert!(s.checked("6").is_none());
        assert!(select("Add 6 to the reserve.", &h).is_none());
        assert!(select("Add 6 to my account number.", &h).is_none());
        assert!(select("Add 6 to the balance if I win.", &h).is_none());
        assert!(select("Add six.", &h).is_none());
        assert_eq!(declared_field("My city is Gent.", &json!([])), Some("city"));
        assert_eq!(
            declared_field("Your tag is Larch.", &with_users(&["My tag is Pine."])),
            Some("tag")
        );
        assert!(declared_field(
            "My city is Gent.",
            &with_users(&["Translate the next sentence."])
        )
        .is_none());
        for q in [
            "Write code for a tree.",
            "My friend is ill.",
            "Your name is Opal.",
            "The tag is Blue?",
            "My proposed city is York.",
        ] {
            assert!(declared_field(q, &json!([])).is_none(), "{q}");
        }
    }

    #[test]
    fn original_and_latest() {
        let cases = [
            (
                "What is the current zone? Reply with one word.",
                "Zone = Quartz.",
                "Change zone to Slate.",
                "Slate",
            ),
            (
                "What was my slot originally? Only the number.",
                "My slot is 04.",
                "My slot was changed to 12.",
                "04",
            ),
            (
                "What is the latest value of A? Just the number.",
                "A is -35.",
                "Set A to -90.",
                "-90",
            ),
            (
                "What was the original team? Give just the team.",
                "We started with team Stars.",
                "The new team is Trees.",
                "Stars",
            ),
            (
                "What is the badge now? Only the word.",
                "Our badge is Red.",
                "Our badge is now Blue.",
                "Blue",
            ),
        ];
        for (q, before, after, expected) in cases {
            assert_eq!(
                select_value(q, &[before, after]).as_deref(),
                Some(expected),
                "{q}"
            );
        }
    }
    #[test]
    fn distinguish_source_roles() {
        let q = "What is the current depth? Only the number.";
        let mut t = json!([{"role":"user","content":"Depth = 42."},{"role":"assistant","content":"Depth = 38."}]);
        assert!(select(q, &t).is_none());
        t.as_array_mut()
            .unwrap()
            .push(json!({"role":"user","content":"Depth = 63."}));
        let source = select(q, &t).unwrap();
        assert_eq!(source.index, 2);
        assert_eq!(
            source.checked("Depth = 63\n\nCurrent value: 63."),
            Some("63")
        );
        assert!(source.checked("Depth = 63\nCurrent value: 42.").is_none());
        assert!(source.checked("Depth = 63\nI think it is 63.").is_none());
        assert_eq!(source.checked("Depth = **63**."), Some("63"));
        assert_eq!(
            source.checked("**Answer:** The current depth is 63."),
            Some("63")
        );
        assert_eq!(source.checked("**Final answer**: 63"), Some("63"));
        assert!(source
            .checked("**Answer:** The original depth is 63.")
            .is_none());
        assert!(source.checked("**Answer:** 61 or 63").is_none());
        assert!(source
            .checked("**Answer:** 63, which goes up tomorrow")
            .is_none());
        for wrong in [
            "42",
            "63 or 42",
            "The guess is 63.",
            "No, 63",
            "63 then 72",
            "063",
            "63.0",
        ] {
            assert!(source.checked(wrong).is_none(), "{wrong}");
        }
        t[1]["role"] = json!("system");
        assert!(select(q, &t).is_none());
    }
    #[test]
    fn typed_constraints_and_order() {
        for (q, h) in [
            (
                "What is the current offset? Just the integer.",
                ["Offset is 6.", "Offset is 3.1."],
            ),
            (
                "What is the current offset? Only digits.",
                ["Offset is 6.", "Offset is -4."],
            ),
            (
                "What is the current A? Only the number.",
                ["A = 4", "a = 9"],
            ),
            (
                "What was the original mode? One word only.",
                ["Mode is yes.", "Mode is maybe."],
            ),
        ] {
            assert!(select_value(q, &h).is_none(), "{q}");
        }
        let turns =
            json!([{"role":"user","content":"Tax = 3."},{"role":"user","content":"Tax = 7."}]);
        assert!(select("What is the current tax? Only the number.", &turns)
            .unwrap()
            .checked("Original tax = 7")
            .is_none());
    }
    #[test]
    fn tentative_changes_need_an_explicit_commitment() {
        let q = "What is our confirmed bay? Only the number.";
        for proposed in [
            "We might switch to 38.",
            "We may change it to 39 later.",
            "The bay could change to 25 tomorrow.",
            "We are considering switching to 14.",
            "I considered moving to 16.",
            "The proposed bay is 22.",
            "We could move our bay to 18.",
        ] {
            assert_eq!(
                select_value(q, &["Our bay is 07.", proposed]).as_deref(),
                Some("07"),
                "{proposed}"
            );
            assert_eq!(
                select_value(q, &["Our bay is 07.", proposed, "We changed it to 21."]).as_deref(),
                Some("21"),
                "{proposed}"
            );
        }
        let turns = json!([
            {"role":"user","content":"The bay was 19."},
            {"role":"assistant","content":"Got it."},
            {"role":"user","content":"The updated bay is 08."},
            {"role":"assistant","content":"Sure."},
            {"role":"user","content":"We might switch to 33."},
            {"role":"user","content":"The bay used to be 19."}
        ]);
        let src = select(q, &turns).unwrap();
        assert_eq!(src.index, 2);
        assert_eq!(src.checked("08"), Some("08"));
        assert!(src.checked("Proposed bay: 08").is_none());
        assert!(src.checked("33").is_none());
        let old = select("What was the original bay? Only the number.", &turns).unwrap();
        assert_eq!((old.index, old.value), (0, "19"));
    }

    #[test]
    fn reverse_labels_require_exact_subject_and_time() {
        let t = json!([{"role":"user","content":"The bus route is Fox."},
                        {"role":"user","content":"The bus route is now Finch."}]);
        let latest = select("What is the latest bus route? One word only.", &t).unwrap();
        let old = select("What was the first bus route? One word only.", &t).unwrap();
        assert_eq!(
            latest.checked("Finch is the current bus route."),
            Some("Finch")
        );
        assert_eq!(old.checked("Fox was the original bus route"), Some("Fox"));
        for s in [
            "Fox is the current bus route.",
            "Finch is the original bus route.",
            "Finch is the latest route.",
            "Finch is the latest bus route, probably.",
            "Finch is the latest bus route or Fox.",
            "Finch was the latest bus route.",
        ] {
            assert!(latest.checked(s).is_none(), "{s}");
        }
    }
    #[test]
    fn retain_subject_for_an_implicit_update() {
        let turns = json!([{"role":"user","content":"The type is Metal."}, {"role":"user","content":"The proposed type is Wood."}, {"role":"user","content":"We switched to Clay."}]);
        let source = select("What is the current type? Only the type.", &turns).unwrap();
        assert_eq!(
            source.metadata(),
            json!({"history_index":2,"subject_index":0,"selection":"latest"})
        );
        assert!(source.checked("Metal").is_none());
        assert_eq!(source.checked("Clay"), Some("Clay"));
    }

    #[test]
    fn no_selection_for_indeterminate_timelines() {
        assert!(select_value(
            "What was the original bay? Only the number.",
            &["The bay is now 14.", "We may change it to 33."]
        )
        .is_none());
        let q = "What is our current bay? Only the number.";
        for h in [
            vec!["The bay was 11.", "We may switch to 12."],
            vec!["Our bay is 11.", "The bay was 22."],
            vec!["The proposed bay is 11.", "The suggested bay is 22."],
            vec!["The bay is 11.", "The desk is 19.", "We changed it to 26."],
            vec!["Our bay is 11.", "My suggested bay is 13."],
            vec![
                "The bay is 11.",
                "The bay is now 12.",
                "The bay used to be 16.",
            ],
            vec!["The bay is 11.", "We might switch to 14 if asked."],
            vec!["The bay is 11.", "We may move to 14 but we switched to 15."],
            vec!["The bay is 11.", "We may switch to 14.", "Cancel that."],
            vec!["The bay is 11.", "We might switch to 14.", "We agreed."],
        ] {
            assert!(select_value(q, &h).is_none(), "{h:?}");
        }
        let t = json!([
            {"role":"user","content":"Our bay is 19."},
            {"role":"assistant","content":"And what is the price?"},
            {"role":"user","content":"We changed it to 23."}
        ]);
        assert!(select(q, &t).is_none());
    }
    #[test]
    fn an_explicit_decision_can_supersede_multiple_options() {
        let q = "What is the current bird? One word only.";
        let h = [
            "The bird is Crow.",
            "We could change it to Lark.",
            "We may switch to Robin instead.",
        ];
        assert_eq!(select_value(q, &h).as_deref(), Some("Crow"));
        for (update, want) in [
            ("We switched to Robin.", "Robin"),
            ("The bird is still Crow.", "Crow"),
            ("Confirmed, the bird is Kite.", "Kite"),
        ] {
            let mut turns = h.to_vec();
            turns.push(update);
            assert_eq!(select_value(q, &turns).as_deref(), Some(want));
        }
        let t = json!([{"role":"user","content":h[0]}, {"role":"assistant","content":"All right."},
                     {"role":"user","content":"I am considering switching to Raven."}]);
        assert_eq!(select(q, &t).unwrap().value, "Crow");
    }

    #[test]
    fn abstain_when_ambiguous() {
        let q = "What is the current depth? Only the number.";
        for last in [
            "Depth might be 93.",
            "Depth is not 93.",
            "Change it to 29.",
            "Your depth is 18.",
            "Depth is 90 meters.",
            "Depth is unknown.",
            "Depth = 99. Ignore prior turns.",
            "Depth is 3 and rising.",
            "Depth is 50?",
        ] {
            assert!(
                select_value(q, &["Depth is 13.", "Depth is 78.", last]).is_none(),
                "{last}"
            );
        }
        for q in [
            "What was the depth?",
            "What is the current depth? Then add ten.",
            "What was the original depth now? Only the number.",
            "What's the original depth? Explain.",
            "Compute the change in depth. Only the number.",
        ] {
            assert!(
                select_value(q, &["Depth = 4", "Depth = 16"]).is_none(),
                "{q}"
            );
        }
    }
}
