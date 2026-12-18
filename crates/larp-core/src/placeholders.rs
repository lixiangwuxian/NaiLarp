// Placeholder scanning shared by the runtime catalog test and the build script.
//
// `{{` and `}}` are literal braces; a `{digits}` pair is a numbered placeholder.
// Counts, not just the set of ids, so dropping one of two `{0}` occurrences is caught.

use std::collections::BTreeMap;

pub(crate) fn counts(text: &str) -> BTreeMap<&str, usize> {
    let mut found = BTreeMap::new();
    let mut rest = text;
    while let Some((_, after_open)) = rest.split_once('{') {
        // `{{` is a literal `{`, not the start of a placeholder.
        if let Some(after_escape) = after_open.strip_prefix('{') {
            rest = after_escape;
            continue;
        }
        let Some((token, after_close)) = after_open.split_once('}') else {
            break;
        };
        if !token.is_empty() && token.bytes().all(|byte| byte.is_ascii_digit()) {
            *found.entry(token).or_insert(0) += 1;
        }
        rest = after_close;
    }
    found
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::counts;

    fn expected(pairs: &[(&'static str, usize)]) -> BTreeMap<&'static str, usize> {
        pairs.iter().copied().collect()
    }

    #[test]
    fn escaped_braces_are_literal_and_placeholders_are_counted() {
        assert!(counts("{{0}}").is_empty());
        assert_eq!(counts("{{{0}}}"), expected(&[("0", 1)]));
        assert_ne!(counts("{{{0}}}"), counts("{{{1}}}"));
        assert_eq!(counts("{0}{1}"), expected(&[("0", 1), ("1", 1)]));
        assert_eq!(counts("{0}{0}"), expected(&[("0", 2)]));
        assert_eq!(counts("{0} {{1}} {2}"), expected(&[("0", 1), ("2", 1)]));
        assert!(counts("{}").is_empty());
    }
}
