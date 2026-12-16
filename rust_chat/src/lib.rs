//! Check explicit reply formats. Return only spans of the actual model reply.
//! A presentation check is never proof of factual correctness.
use regex::Regex;
use serde_json::{json, Value};
use std::{
    ffi::{c_char, CStr, CString},
    sync::LazyLock,
};

macro_rules! pattern {
    ($name:ident,$s:literal) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($s).unwrap());
    };
}
mod recall;
mod totals;

pattern!(
    NUMBER,
    r"(?i)\b(?:(?:only|just) (?:the |a |an |single )*(?:number|integer|digits?|numeric (?:value|answer|result))|(?:number|integer|digits?) only|as (?:a |one |a single )?digit)\b"
);
pattern!(
    WORD,
    r"(?i)\b(?:(?:one|a single|1)[ -](?:lowercase |uppercase )?word(?: only)?|word only)\b"
);
pattern!(
    JSON,
    r"(?i)\b(?:(?:only|just|raw|strict|valid) (?:a |an |the |valid |raw )*json|json(?: object| array)? only|(?:output|respond|return|reply|emit)(?: with| in| as)? (?:a |an )?json)\b"
);
pattern!(
    NEG,
    r"(?i)\b(?:not|don't|never|no|avoid|without|omit)(?: \w+){0,3}\s*$"
);
pattern!(DIGITS, r"[0-9]+");
pattern!(
    SCALAR,
    r"^[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
);
pattern!(ATOM, r"^[\pL\pN_][\pL\pM\pN_'-]*$");
pattern!(
    LABEL,
    r"(?i)^[\pL_][\pL_ ]{0,50}\s*(?:=|:| is | was | equals | is: | is set to )\s*(.+)$"
);
pattern!(
    FENCE,
    r"(?is)^(?:here (?:is|are) [^:\n]{1,60}:\s*|the json [^:\n]{0,60}:\s*)?\x60{3}(?:json)?\s*([\{\[].*[\}\]])\s*\x60{3}$"
);
pattern!(
    RECALL,
    r"(?i)^\s*(?:what|which)\b.{0,80}\b(?:did (?:i|we) (?:say|set|assign|give|tell|call|name|choose|put|pick)|(?:earlier|first|previous) (?:message|turn))\b"
);
pattern!(
    MATH,
    r"(?i)\b(?:calculate|compute|sum|add|multiply|subtract|divide|times|plus|minus|difference|double|triple|product|increase|decrease|percent)\b|[+*/×÷]"
);

pattern!(
    INT_REQ,
    r"(?i)\b(?:only|just) (?:the |an? |single )*(?:integer|digits?)\b|\b(?:integer|digits?) only\b"
);
pattern!(
    DIGIT_REQ,
    r"(?i)\b(?:as (?:a |one |a single )?digit|(?:only|just) (?:a |the |single )*digit|digit only)\b"
);
pattern!(
    ONE_CHAR,
    r"(?i)\b(?:only|just) (?:that |a |the |one |single )*(?:lowercase |uppercase )?(?:letter|character)\b"
);
pattern!(
    NO_CODE,
    r"(?i)\b(?:without (?:any )?code|no code|do not include code)\b"
);
pattern!(
    HEDGE,
    r"(?i)\b(?:not|never|unknown|uncertain|guess|maybe|possibly|probably|perhaps|unsure|either|or|think|wrong|incorrect|hypothetical|if)\b"
);
pattern!(OBJ, r"(?i)\bjson object\b");
pattern!(ARRAY, r"(?i)\bjson array\b");
pattern!(
    EXCEPTION,
    r"(?i)\b(?:change|replace|edit|insert|choose|remove|find|delete|modify|replace|count|define|describe|translate|contain|use)\s*$"
);
pattern!(
    EXTRA,
    r"(?i)^\s*(?:,?\s*(?:and|then|before|after|per|for each|at a time|in (?:the |this |a )?(?:sentence|paragraph|string)))\b"
);
pattern!(
    JSON_ACTION,
    r"(?i)\b(?:reply|return|emit|give|as|in|output|respond|only|just|produce|generate|write|convert)\b"
);
pattern!(
    SINGLE_SENTENCE,
    r"(?i)\b(?:in |with |exactly |to |as )?(?:one|a single|1) (?:short |simple |friendly |brief |concise )?sentence\b"
);
pattern!(MORE_SENTENCES, r"[.!?]\s+[\p{Lu}\d*]|[.!?]\s*\n");

fn requested(re: &Regex, q: &str) -> bool {
    re.find_iter(q).any(|m| {
        let before = &q[..m.start()];
        !NEG.is_match(before) && !EXCEPTION.is_match(before) && !EXTRA.is_match(&q[m.end()..])
    })
}
fn capture<'a>(re: &Regex, s: &'a str) -> &'a str {
    re.captures(s)
        .and_then(|c| c.get(1))
        .map_or(s, |m| m.as_str())
}
// Inspect the root shape without converting the answer back to a string.
// A normal Value silently keeps only the last occurrence of each object key.
#[derive(PartialEq)]
enum JsonKind {
    Object,
    Array,
    Scalar,
}
struct Shape;
impl<'de> serde::Deserialize<'de> for JsonKind {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(Shape)
    }
}
impl<'de> serde::de::Visitor<'de> for Shape {
    type Value = JsonKind;

    fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.write_str("one JSON value with unique keys")
    }
    fn visit_map<M: serde::de::MapAccess<'de>>(self, mut m: M) -> Result<JsonKind, M::Error> {
        let mut keys = std::collections::HashSet::new();
        while let Some(k) = m.next_key::<String>()? {
            if !keys.insert(k) {
                return Err(serde::de::Error::custom("duplicate JSON key"));
            }
            m.next_value::<JsonKind>()?;
        }
        Ok(JsonKind::Object)
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> Result<JsonKind, A::Error> {
        while a.next_element::<JsonKind>()?.is_some() {}
        Ok(JsonKind::Array)
    }
    fn visit_unit<E>(self) -> Result<JsonKind, E> {
        Ok(JsonKind::Scalar)
    }
    fn visit_str<E>(self, _: &str) -> Result<JsonKind, E> {
        Ok(JsonKind::Scalar)
    }
    fn visit_bool<E>(self, _: bool) -> Result<JsonKind, E> {
        Ok(JsonKind::Scalar)
    }
    fn visit_i64<E>(self, _: i64) -> Result<JsonKind, E> {
        Ok(JsonKind::Scalar)
    }
    fn visit_u64<E>(self, _: u64) -> Result<JsonKind, E> {
        Ok(JsonKind::Scalar)
    }
    fn visit_f64<E>(self, _: f64) -> Result<JsonKind, E> {
        Ok(JsonKind::Scalar)
    }
}

pattern!(
    BARE_CODE,
    r"(?i)\b(?:(?:only|just) (?:(?:give|return|provide|output|write|show) )?(?:me )?(?:the |a |an |single |one |raw |bare )*(?:(?:rust|python|javascript|typescript|sql|go|c\+\+|c|java) )?(?:function|code|source(?: code)?)|(?:code|source code|function) only|raw (?:rust )?(?:code|source))\b"
);
pattern!(
    MARKUP,
    r"(?i)\b(?:markdown|fenced|fences?|code block|backticks?)\b"
);
pattern!(
    EXPLAIN,
    r"(?i)\b(?:explain|explanation|commentary|walkthrough|preamble|followed by)\b"
);
pattern!(OPEN_FENCE, r"^\x60{3}[\w.+#-]*[ \t]*\r?$");
pattern!(INNER_FENCE, r"(?m)^[ \t]*\x60{3}");
pattern!(LOWER, r"(?i)\blowercase (?:letter|character|word)\b");
pattern!(UPPER, r"(?i)\buppercase (?:letter|character|word)\b");

// Validate a single explicitly requested Rust function without compiling,
// expanding macros or executing any code. Leave ambiguous signatures alone.
pattern!(RUST_FUNCTION, r"(?i)\brust function\b");
pattern!(
    PUB_SIG,
    r"\bpub\s+(fn\s+[a-zA-Z_]\w*\s*\([^()\n]*\)\s*->\s*(?:[iu](?:8|16|32|64|128|size)|f32|f64|bool|String|char|Option<[^<>;\n]+>|Vec<[^<>;\n]+>))"
);
fn rust_function_error(q: &str, code: &str) -> Option<&'static str> {
    if !RUST_FUNCTION.is_match(q) {
        return None;
    }
    let mut signatures = PUB_SIG.captures_iter(q);
    let m = signatures.next()?;
    let suffix = &q[m.get(0)?.end()..];
    if signatures.next().is_some()
        || suffix.starts_with(['_', ':', '<'])
        || suffix.starts_with(char::is_alphanumeric)
    {
        return None;
    }
    // The parser is recursive. Keep unusually complex inputs out of
    // the synchronous DLL check, including unbalanced generated syntax.
    let mut depth = 0usize;
    for ch in m[1].chars().chain(code.chars()) {
        match ch {
            '(' | '[' | '{' | '<' => depth += 1,
            ')' | ']' | '}' | '>' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth > 48 {
            return Some("Rust function too deeply nested for the reply check.");
        }
    }
    let expected = syn::parse_str::<syn::Signature>(&m[1]).ok()?;
    let Ok(item) = syn::parse_str::<syn::ItemFn>(code) else {
        return Some("Return exactly one syntactically complete Rust function, with no prose.");
    };
    let sig = item.sig;
    if !matches!(item.vis, syn::Visibility::Public(_))
        || sig.ident != expected.ident
        || sig.asyncness != expected.asyncness
        || sig.constness != expected.constness
        || sig.safety != expected.safety
        || sig.abi != expected.abi
        || sig.generics != expected.generics
        || sig.variadic.is_some()
        || sig.inputs.len() != expected.inputs.len()
        || sig.output != expected.output
        || sig.inputs.iter().zip(&expected.inputs).any(
            |(a, b)| !matches!((a,b),(syn::FnArg::Typed(a),syn::FnArg::Typed(b)) if a.ty == b.ty),
        )
    {
        return Some("Match the requested public Rust function name, argument types and return type exactly.");
    }
    None
}

fn bare_source(s: &str) -> Option<&str> {
    if !INNER_FENCE.is_match(s) {
        return (!s.is_empty()).then_some(s);
    }
    let (first, rest) = s.split_once('\n')?;
    let (code, last) = rest.rsplit_once('\n')?;
    let code = code.strip_suffix('\r').unwrap_or(code);
    (OPEN_FENCE.is_match(first)
        && last.trim() == "\x60\x60\x60"
        && !code.trim().is_empty()
        && !INNER_FENCE.is_match(code))
    .then_some(code)
}

fn inspect(input: &Value) -> Value {
    if input["op"] == "rooms" {
        return recall::usable_rooms(input);
    }
    if input["op"] == "recall" {
        let q = input["query"].as_str().unwrap_or_default();
        let turns = &input["turns"];
        let source = recall::select(q, turns);
        let declaration = if source.is_none() {
            recall::declared_field(q, turns)
        } else {
            None
        };
        return json!({"recall_source":source.map(|s|s.metadata()),"field":declaration});
    }
    let (Some(q), Some(answer)) = (input["query"].as_str(), input["answer"].as_str()) else {
        return json!({"error":"Missing query or answer"});
    };
    let s = answer.trim();
    let mut out = s;
    let mut err = None;
    let mut format = "free";
    let object_mode = input["response_format"] == "json_object";
    if !object_mode && input["turns"].is_array() {
        if let Some(valid) = recall::readback(q, &input["turns"], s) {
            return json!({"format":"readback","answer":valid.unwrap_or(s),
                "error":valid.is_none().then_some("Confirm only the given value. Do not add unrelated information.")});
        }
        if let Some(source) = recall::select(q, &input["turns"]) {
            let valid = source.checked(s);
            let error = if source.is_calculation() {
                "Evaluate the requested integer expression. Return only the result."
            } else {
                "Use the selected earlier statement. Reply with exactly its requested value, without commentary."
            };
            return json!({"format":if source.is_calculation() {"calculation"} else {"recall"},"answer":valid.unwrap_or(s),
                "error":valid.is_none().then_some(error)});
        }
    }
    let wants_markup = requested(&MARKUP, q);
    let wants_explanation = requested(&EXPLAIN, q);
    if object_mode
        || (!wants_markup
            && !wants_explanation
            && requested(&JSON, q)
            && (JSON_ACTION.is_match(q) || q.trim().eq_ignore_ascii_case("valid JSON")))
    {
        format = if object_mode { "json_object" } else { "json" };
        let inside = capture(&FENCE, s);
        // The explicit API mode sets the outer shape. A nested array in
        // an object does not make the outer reply an array.
        let first_object = OBJ.find(q).map(|m| m.start());
        let first_array = ARRAY.find(q).map(|m| m.start());
        let required =
            if object_mode || first_object.is_some_and(|i| first_array.is_none_or(|j| i < j)) {
                Some(JsonKind::Object)
            } else if first_array.is_some() {
                Some(JsonKind::Array)
            } else {
                None
            };
        if serde_json::from_str::<JsonKind>(inside)
            .is_ok_and(|kind| required.as_ref().is_none_or(|v| *v == kind))
        {
            out = inside;
        } else {
            err = Some(match required {
                Some(JsonKind::Object) => "Return exactly one JSON object with unique keys. No Markdown or preamble.",
                Some(JsonKind::Array) => "Return exactly one JSON array with unique keys in each object. No Markdown or preamble.",
                _ => "Return one complete valid JSON value with unique keys. No Markdown or preamble."
            });
        }
    } else if !wants_markup
        && !wants_explanation
        && requested(&BARE_CODE, q)
        && !NO_CODE.is_match(q)
    {
        format = "code";
        if let Some(code) = bare_source(s) {
            err = rust_function_error(q, code);
            out = code;
        } else {
            err = Some("Return only the requested source code without commentary or Markdown.");
        }
    } else if !wants_markup
        && !wants_explanation
        && (requested(&NUMBER, q) || requested(&WORD, q) || requested(&ONE_CHAR, q))
    {
        let numeric = requested(&NUMBER, q);
        format = if numeric { "number" } else { "word" };
        let raw = if HEDGE.is_match(s) {
            s
        } else {
            capture(&LABEL, s).trim()
        };
        let raw = raw.strip_suffix('.').unwrap_or(raw);
        let candidate = raw
            .strip_prefix("**")
            .and_then(|r| r.strip_suffix("**"))
            .or_else(|| {
                raw.strip_prefix('\x60')
                    .and_then(|r| r.strip_suffix('\x60'))
            })
            .unwrap_or(raw);
        let valid = if numeric {
            SCALAR.is_match(candidate)
                && (!requested(&DIGIT_REQ, q)
                    || (candidate.len() == 1 && candidate.as_bytes()[0].is_ascii_digit()))
                && (!requested(&INT_REQ, q) || !candidate.contains(['.', 'e', 'E']))
        } else {
            ATOM.is_match(candidate)
                && (!requested(&LOWER, q) || candidate.chars().all(char::is_lowercase))
                && (!requested(&UPPER, q) || candidate.chars().all(char::is_uppercase))
                && (!requested(&ONE_CHAR, q) || candidate.chars().count() == 1)
        };
        if valid {
            out = candidate;
        } else {
            err = Some(if numeric {
                "Reply with one number without units, equations or commentary."
            } else {
                "Reply with one word without explanation."
            });
        }
    }
    if format == "free" && NO_CODE.is_match(q) && s.contains("\x60\x60\x60") {
        err = Some("Answer in words without code blocks.");
    }
    if format == "free" && requested(&SINGLE_SENTENCE, q) && MORE_SENTENCES.is_match(s) {
        err = Some("Use one sentence without a separate preamble or follow-up.");
    }
    if let Some(h) = input["history"].as_str().filter(|h| !h.is_empty()) {
        if !object_mode && RECALL.is_match(q) && !MATH.is_match(q) {
            let allowed = |n: &str| {
                DIGITS
                    .find_iter(h)
                    .chain(DIGITS.find_iter(q))
                    .any(|x| x.as_str() == n)
            };
            if DIGITS.find_iter(s).any(|m| !allowed(m.as_str())) {
                err=Some("Recall only the fact from the conversation. Omit unsupported numbers and calculations.");
            }
        }
    }
    json!({"format":format,"answer":if err.is_some(){s}else{out},"error":err})
}

/// # Safety
/// Input must be null or a valid NUL-terminated UTF-8 JSON string.
/// Free a nonnull result once with yuri_chat_free.
#[no_mangle]
pub unsafe extern "C" fn yuri_chat_check(input: *const c_char) -> *mut c_char {
    if input.is_null() {
        return std::ptr::null_mut();
    }
    std::panic::catch_unwind(|| {
        let req = serde_json::from_slice(unsafe { CStr::from_ptr(input) }.to_bytes()).ok()?;
        CString::new(inspect(&req).to_string())
            .ok()
            .map(CString::into_raw)
    })
    .ok()
    .flatten()
    .unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// Pass null or a live allocation from yuri_chat_check exactly once.
#[no_mangle]
pub unsafe extern "C" fn yuri_chat_free(p: *mut c_char) {
    if !p.is_null() {
        drop(unsafe { CString::from_raw(p) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(q: &str, s: &str) -> Value {
        inspect(&json!({"query":q,"answer":s}))
    }
    #[test]
    fn values() {
        for (s, v) in [
            ("cost = -3.78.", "-3.78"),
            ("The answer is **+1.2e-9**.", "+1.2e-9"),
            ("007.", "007"),
        ] {
            assert_eq!(check("Reply with only the number.", s)["answer"], v);
        }
        assert_eq!(
            check("One word only", "The bin is **violet**.")["answer"],
            "violet"
        );
    }
    #[test]
    fn ambiguous() {
        for s in ["5,000", "5.88 or 6.0", "3+4=7", "2\n4", "8 apples", "1.2.3"] {
            let r = check("Just the number", s);
            assert_eq!(r["answer"], s);
            assert!(r["error"].is_string());
        }
    }
    #[test]
    fn preserve() {
        for q in [
            "Don't return just a number",
            "Explain the procedure",
            "Do not use just the number",
            "Why is JSON useful?",
            "Is this valid JSON?",
            "Change one word in this sentence.",
            "Use one word per line.",
            "Write just the number and explain how you got it.",
        ] {
            assert_eq!(check(q, "X = 4.")["format"], "free");
        }
    }
    #[test]
    fn constraints() {
        for (q, a) in [
            ("Return as a digit", "12"),
            ("Only the integer", "3.4"),
            ("One word only", "My guess is purple."),
            ("Output only that lowercase letter", "cat"),
            ("JSON object only", "[]"),
            ("In one sentence.", "Many. More."),
            ("No code.", "\x60\x60\x60rust\nfoo()"),
        ] {
            assert!(check(q, a)["error"].is_string(), "{q} {a}");
        }
    }
    #[test]
    fn json_format() {
        let q = "Return just a JSON object";
        let raw = r#"{"fruit":"🍐","meta":{"id":7}}"#;
        let fenced = format!("Here is the JSON:\n\x60\x60\x60json\n{raw}\n\x60\x60\x60");
        assert_eq!(check(q, &fenced)["answer"], raw);
        for s in [
            r#"{"key": "#,
            r#"{"a":1} {}"#,
            "I cannot verify this.\n\x60\x60\x60json\n{}\n\x60\x60\x60",
        ] {
            assert!(check(q, s)["error"].is_string());
        }
    }
    #[test]
    fn explicit_json_mode() {
        let reply = |s: &str| {
            inspect(&json!({"query":"Give me a list. Use Markdown.",
            "response_format":"json_object","answer":s}))
        };
        let good = r#"{"a": [true, false, null, {"value": -3.0e-12}], "A": "<think>"}"#;
        assert_eq!(reply(good)["answer"], good);
        assert!(reply(good)["error"].is_null());
        assert!(reply("{}")["error"].is_null());
        for bad in [
            "1",
            "[]",
            r#"{"a": null, "\u0061": 2}"#,
            r#"{"v":[{"n":3,"n":4}]}"#,
            r#"{"n": NaN}"#,
            r#"{} garbage"#,
        ] {
            assert!(reply(bad)["error"].is_string(), "{bad}");
        }
        assert!(check("Return a JSON object with a JSON array", good)["error"].is_null());
        assert!(check("Return a JSON array of JSON objects", "[{}]")["error"].is_null());
    }
    #[test]
    fn source_only() {
        let code = "    fn example() { let _ = \"\x60\x60\x60\"; }";
        let fenced = format!("\x60\x60\x60rust\r\n{code}\r\n\x60\x60\x60");
        for q in [
            "Write only a Rust function",
            "Only output the function.",
            "Code only, no Markdown.",
            "Return just one Rust function",
            "Only give the Rust function",
            "Give me only a single Rust function",
        ] {
            assert_eq!(check(q, &fenced)["answer"], code, "{q}");
        }
        for bad in [
            format!("{fenced}\n{fenced}"),
            format!("Sorry.\n{fenced}"),
            format!("{fenced}\nExplanation"),
            "\x60\x60\x60rust\nfn x()".to_owned(),
        ] {
            let r = check("Return only the Rust function.", &bad);
            assert_eq!(r["answer"], bad);
            assert!(r["error"].is_string());
        }
    }
    #[test]
    fn explicit_signature() {
        let q = "Give only a Rust function pub fn top(xs: &[i16]) -> Option<i16>.";
        for bad in [
            "pub fn top(xs: &[i16]) -> Option<i16> {",
            "pub fn top(xs: &[i32]) -> Option<i16> { None }",
            "pub fn top(xs: &[i16]) -> i16 { 2 }",
            "fn top(xs: &[i16]) -> Option<i16> {None}",
            "pub fn other(xs: &[i16]) -> Option<i16> {None}",
            "pub fn top(xs: &[i16]) -> Option<i16> {None} fn extra() {}",
        ] {
            assert!(check(q, bad)["error"].is_string(), "{bad}");
        }
        assert!(check(
            q,
            "pub fn top(a: &[i16]) -> Option<i16> { a.iter().max().copied() }"
        )["error"]
            .is_null());
        assert!(check(q, &"(".repeat(100))["error"].is_string());
        // The parser checks structure only. It does not prove correctness.
        assert!(check(q, "pub fn top(x:&[i16])->Option<i16>{None}")["error"].is_null());
    }
    #[test]
    fn explicit_markup_and_case() {
        let a = "\x60\x60\x60json\n{}\n\x60\x60\x60";
        for q in [
            "Return JSON in Markdown.",
            "Only code in a fenced block.",
            "Give only code and then explain.",
            "Return a JSON object followed by an explanation.",
        ] {
            assert_eq!(check(q, a)["format"], "free", "{q}");
        }
        assert!(check("Only that lowercase letter", "D")["error"].is_string());
        assert!(check("One uppercase word", "ÉTÉ")["error"].is_null());
        assert!(check("One uppercase word", "été")["error"].is_string());
    }
    #[test]
    fn recall() {
        let r = |q: &str, s: &str| inspect(&json!({"query":q,"history":"set N = 105","answer":s}));
        let q = "What value did I set for N in turn 1?";
        assert!(r(q, "You set N to 105.")["error"].is_null());
        assert!(r(q, "105, which is worth 200 credits.")["error"].is_string());
        assert!(r("What did I set N to? Double it.", "210")["error"].is_null());
    }
}
