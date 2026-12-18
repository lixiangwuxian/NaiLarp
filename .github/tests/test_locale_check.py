"""Run the Hygiene entry point against isolated UTF-8 catalogs."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "locale_check.py"
KEY = "setting.rt_local_shadows.about"
EN = {"messages": {KEY: "Medium and above", "ask": "Apply settings?"}}


def load_module():
    spec = importlib.util.spec_from_file_location("locale_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(files, *, env_override=None):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "locales"
        folder.mkdir()
        for tag, data in files.items():
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            (folder / f"{tag}.json").write_bytes(data)
        env = os.environ.copy()
        if env_override:
            env.update(env_override)
        return subprocess.run(
            [sys.executable, str(SCRIPT)],
            cwd=tmp,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )


class LocaleTests(unittest.TestCase):
    def assert_rejected(self, data, reason, tag="de", *, en=EN):
        result = check({"en": en, tag: data})
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"::error file=locales/{tag}.json::", result.stdout)
        self.assertIn(reason, result.stdout)

    def test_valid_catalogs(self):
        result = check({
            "en": EN,
            "es": {"messages": {"ask": "¿Aplicar cambios?"}},
            "fr": {"name": "Français", "messages": {"ask": "Appliquer ? Sur ce PC ? Rien."}},
            "ru": {"messages": {KEY: "Чёрный, Тёмный, Рёбра"}},
            "zh-TW": {"messages": {"ask": "套用設定？"}},
            "de": {"messages": {KEY: "Höher – https://example.org/help?lang=de"}},
        })
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_valid_multilingual_typography_and_cyrillic_pairs(self):
        samples = [
            "Гёте", "Вё", "Ещё о Гёте",
            "„Groß“", "„Weiß“", "Groß…", "Weiß–Schwarz", "„MENÜ“",
            "«ПК»", "«ГП»", "«ОЗУ»", "ПК—настройки", "В\u00a0игре", "«Выкл»…", "её…",
            "«\u00a0Activé\u00a0»", "«\u00a0Qualité\u00a0»", "«QUALITÉ»",
            "“MENÚ”", "«Qualità\u00a0»", "“ATÉ”", "«GÖRÜNTÜ»",
            "копії", "студії", "клієнт",
        ]
        for text in samples:
            with self.subTest(text=text):
                result = check({"en": EN, "ru": {"messages": {KEY: text}}})
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_lossy_shadow_translations(self):
        for tag, text in {
            "ru": "??????? ? ???? ???? ??????? ???? (#2806); ??????????? ???????? ??? ???????? ?? ?????????.",
            "zh-CN": "????????????#2806?????????????",
            "zh-TW": "????????????#2806?????????????",
        }.items():
            with self.subTest(tag=tag):
                self.assert_rejected({"messages": {KEY: text}}, KEY, tag)

    def test_question_marks(self):
        for tag, key, text in [
            ("en", KEY, "The driver?s memory"),
            ("de", "ask", "Zur?cksetzen?"),
            ("de", "ask", "Anwenden??"),
            ("de", "ask", "?berprüfen?"),
            ("en", "ask", "?ber the limit"),
            ("fr", "ask", "Activ? ?"),
            ("pt", KEY, "op??es"),
            ("it", KEY, "Qualit?"),
            ("de", KEY, "?ber das Menü"),
            ("zh-CN", KEY, "详情见https://example.com????"),
            ("en", KEY, "See (https://example.com)???"),
        ]:
            with self.subTest(text=text):
                self.assert_rejected({"messages": {key: text}}, key, tag)

    def test_english_url_query_does_not_allow_question_mark_in_translation(self):
        en_with_query = {"messages": {
            "with_query": "See guide https://example.org/faq?id=1",
            "no_query": "See guide https://example.org/faq",
            "genuine_q": "Apply settings?",
        }}
        self.assert_rejected({"messages": {"with_query": "Qualit?"}}, "with_query", "it", en=en_with_query)
        self.assert_rejected({"messages": {"no_query": "Qualit?"}}, "no_query", "it", en=en_with_query)
        result = check({"en": en_with_query, "it": {"messages": {"genuine_q": "Applicare?"}}})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_broken_english_still_checks_single_question_mark_in_translations(self):
        result = check({"en": None, "it": {"messages": {KEY: "Qualit?"}}})
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("::error file=locales/en.json::", result.stdout)
        self.assertIn("::error file=locales/it.json::", result.stdout)

    def test_mojibake_in_mixed_text(self):
        for codec, text in [
            ("latin1", "café"), ("cp1252", "it’s"), ("cp1251", "Привет"),
            ("cp1251", "café"),
            ("cp1252", "中文"), ("cp1251", "中文"),
        ]:
            with self.subTest(codec=codec, text=text):
                bad = text.encode("utf-8").decode(codec)
                self.assert_rejected({"messages": {KEY: "正常 " + bad}}, "mojibake")

    def test_keys_and_metadata(self):
        for field, value in [("name", "Fran?ais"), ("tag", "??"), ("aliases", ["fr", "\ufffd"])]:
            with self.subTest(field=field):
                self.assert_rejected({**EN, field: value}, field)
        self.assert_rejected({**EN, "bad\ufffd": "Valid"}, "field name")
        self.assert_rejected({**EN, "aliases": "fr"}, "expected aliases to be a list")
        self.assert_rejected({"messages": {"bad\ufffd": "Valid"}}, "U+FFFD")
        self.assert_rejected({"messages": {KEY: "\u0085text"}}, "C1")
        self.assert_rejected({"messages": {KEY: "bad\ufffd"}}, "U+FFFD")

    def test_duplicate_keys(self):
        for raw in [b'{"messages":{"a":"x"},"messages":{"b":"y"}}',
                    b'{"messages":{"a":"first","a":"last"}}']:
            with self.subTest(raw=raw):
                self.assert_rejected(raw, "Duplicate key")

    def test_bad_catalogs(self):
        for data in [None, {}, {"messages": None}, {"messages": {}}, {**EN, "aliases": [None]},
                     b"{", b'{"messages":{"a":"\xff"}}', b'{"messages":{"a":"\\ud800"}}']:
            with self.subTest(data=data):
                self.assert_rejected(data, "Invalid")
        for value in [None, "", "  ", 42, False]:
            with self.subTest(value=value):
                self.assert_rejected({"messages": {KEY: value}}, KEY)

    def test_missing_english(self):
        for files in [{}, {"de": EN}]:
            with self.subTest(files=files):
                result = check(files)
                self.assertEqual(result.returncode, 1)
                self.assertIn("en.json", result.stdout)

    def test_errors_stay_on_one_line_and_escape_annotation_fields(self):
        mod = load_module()
        self.assertEqual(mod.escape("a%b\rc\nd"), "a%25b%0Dc%0Ad")

        result = check({"en": None, "de,1": {"messages": {"bad\n%0A": ""}}})
        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(result.stdout.splitlines()), 2)
        self.assertIn("::error file=locales/de%2C1.json::", result.stdout)
        self.assertIn("en.json", result.stdout)
        self.assertNotIn("%0A", result.stdout)

    def test_non_ascii_filename_under_ascii_stdout(self):
        result = check(
            {"en": EN, "café": {"messages": {KEY: "Qualit?"}}},
            env_override={"PYTHONIOENCODING": "ascii"},
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertIn("::error file=locales/café.json::", result.stdout)


if __name__ == "__main__":
    unittest.main()
