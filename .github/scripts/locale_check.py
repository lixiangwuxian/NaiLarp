"""Check UTF-8 locale catalogs for malformed JSON and likely encoding damage."""

import json
from pathlib import Path
import re
import sys

URL_RE = re.compile(r"https?://(?:(?!\?\?)[A-Za-z0-9\-._~:/?#\[\]@!$&'*+,;=%])+")
CORRUPT_Q_RE = re.compile(r"\?\?|\w\?\w|(?<!\S)\?\w|\?\s+\?")
TYPOGRAPHIC_PUNCT = "\u00a0«»„“”‘’…–—"


def strip_urls(text):
    """Remove bounded HTTP(S) URLs without swallowing trailing corruption."""
    return URL_RE.sub("", text)


def unique_object(pairs):
    """Reject duplicate keys before the JSON decoder can overwrite them."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key {key!a}")
        obj[key] = value
    return obj


def is_single_char_mojibake(codec, char):
    """Match high-precision single-character mojibake without tripping typography."""
    cp = ord(char)
    if 0x2010 <= cp <= 0x2026 or cp == 0xFEFF:
        return True
    if 0x00C0 <= cp <= 0x00FF:
        pair = char.encode("utf-8").decode(codec)
        if len(pair) == 2:
            if pair[1] in TYPOGRAPHIC_PUNCT:
                return False
            if codec == "cp1251" and "\u0400" <= pair[1] <= "\u04ff":
                return False
        return True
    return False


def check_text(text, field, *, question=False):
    """Allow sentence punctuation in questions, but never inside a word."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{field}: expected a nonempty string")
    if "\ufffd" in text:
        raise ValueError(f"{field}: U+FFFD replacement character")
    if re.search(r"[\u0080-\u009f]", text):
        raise ValueError(f"{field}: C1 control character")
    if re.search(r"[\ud800-\udfff]", text):
        raise ValueError(f"{field}: unpaired surrogate")

    plain = strip_urls(text)
    if "?" in plain and (not question or CORRUPT_Q_RE.search(plain)):
        raise ValueError(f"{field}: possible character replacement with '?'")

    if text.isascii():
        return
    for codec in ("cp1252", "cp1251"):
        # Reverse a wrong single-byte decode locally. Unrelated characters
        # and invalid bytes must break runs rather than join distant bytes.
        raw = text.encode(codec, errors="replace")
        decoded = raw.decode("utf-8", errors="surrogateescape")
        for run in re.findall(r"[^\x00-\x7f\udc80-\udcff]+", decoded):
            if len(run) >= 2 or is_single_char_mojibake(codec, run):
                raise ValueError(f"{field}: likely UTF-8 decoded as {codec} (mojibake)")


def read_catalog(path, english, *, is_english=False):
    """Validate one catalog, returning its messages for punctuation checks."""
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, dict) or not messages:
        raise ValueError("expected a nonempty messages object")

    for field in sorted(data.keys() - {"messages", "aliases"}):
        check_text(field, "field name")
        check_text(data[field], ascii(field))
    aliases = data.get("aliases", [])
    if not isinstance(aliases, list):
        raise ValueError("expected aliases to be a list")
    for alias in aliases:
        check_text(alias, "aliases")

    for key, value in messages.items():
        check_text(key, ascii(key))
        question = is_english or (
            english is not None and "?" in strip_urls(english.get(key, ""))
        )
        check_text(value, ascii(key), question=question)
    return messages


def escape(value):
    """Keep annotation data on one line and escape literal percent sequences."""
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main():
    """Report one error per broken catalog as a GitHub Actions annotation."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    root = Path("locales")
    source = root / "en.json"
    english = None
    failed = False
    translations = sorted(path for path in root.glob("*.json") if path != source)
    for path in [source, *translations]:
        try:
            if path == source:
                english = read_catalog(path, None, is_english=True)
            else:
                read_catalog(path, english)
        except (OSError, ValueError) as error:
            failed = True
            name = escape(path.as_posix()).replace(":", "%3A").replace(",", "%2C")
            print(f"::error file={name}::Invalid locale: {escape(str(error))}")
    if not failed:
        print(f"Validated {1 + len(translations)} locale catalogs.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
