from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from indirect_report import collect_records, decode_one, main, parse_bytes_file


SAME_CAPTURE = """draw bytes (LARP_DUMP_DRAW_BYTES)
op 121 stage f22a76fcb967ee59
  indirect arguments 0x1234 12 bytes (kind 2, 1 record(s) of 12 bytes, as the execution reads them) host upload: same
    both  00000002 00000003 00000004
"""

DIFF_CAPTURE = """op 121 stage f22a76fcb967ee59
  indirect arguments 0x1234 12 bytes (kind 2, 1 record(s) of 12 bytes, as the execution reads them) host upload: DIFFERS (4 of 12 bytes)
    title  00000002 00000003 00000004
    host  00000002 00000009 00000004
"""

UNREAD_CAPTURE = """op 121 stage f22a76fcb967ee59
  indirect arguments 0x1234 12 bytes (kind 2, 1 record(s) of 12 bytes, as the execution reads them) host not read: clamped into the scratch buffer in parts: not read; title read
    title  00000002 00000003 00000004
"""

TRUNCATED_CAPTURE = """op 123 stage f22a76fcb967ee59
  indirect arguments 0x9abc 12 bytes (kind 2, 1 record(s) of 12 bytes, as the execution reads them) host upload: same (host cut at the end of what it holds)
    both  00000002 00000003 00000004
"""

MULTI_CAPTURE = """op 122 stage f22a76fcb967ee59
  indirect arguments 0x5678 24 bytes (kind 2, 2 record(s) of 12 bytes, as the execution reads them) host upload: same
    both  00000001 00000002 00000003 00000004 00000005 00000006
"""

DRAW_CAPTURE = """op 124 stage f22a76fcb967ee59
  indirect arguments 0x1111 16 bytes (kind 0, 1 record(s) of 16 bytes, as the execution reads them) host upload: same
    both  0000000c 00000002 00000005 00000007
"""

INDEXED_CAPTURE = """op 125 stage f22a76fcb967ee59
  indirect arguments 0x2222 20 bytes (kind 1, 1 record(s) of 20 bytes, as the execution reads them) host upload: same
    both  0000000c 00000002 00000005 ffffffff 00000007
"""

MESH_CAPTURE = """op 126 stage f22a76fcb967ee59
  indirect arguments 0x3333 12 bytes (kind 10, 1 record(s) of 12 bytes, as the execution reads them) host upload: same
    both  00000002 00000003 00000004
"""

TITLE_UNREADABLE_CAPTURE = """op 127 stage f22a76fcb967ee59
  indirect arguments 0x4444 12 bytes (kind 2, 1 record(s) of 12 bytes, as the execution reads them) host upload; title unreadable
    host  00000002 00000003 00000004
"""

NO_INDIRECT_CAPTURE = """draw bytes (LARP_DUMP_DRAW_BYTES)
op 128 stage f22a76fcb967ee59
  dispatch 2 groups (2, 3, 4)
"""


EMPTY_WORDS_CAPTURE = """op 125 stage f22a76fcb967ee59
  indirect arguments 0x5555 12 bytes (kind 2, 1 record(s) of 12 bytes, as the execution reads them) host upload: DIFFERS (0 of 0 bytes)
    title
    host
"""

EMPTY_BOTH_CAPTURE = """op 126 stage f22a76fcb967ee59
  indirect arguments 0x6666 12 bytes (kind 2, 1 record(s) of 12 bytes, as the execution reads them) host upload: same
    both
"""

DRAW_WITH_FOLLOWING_VIEW_CAPTURE = """op 129 stage f22a76fcb967ee59
  indirect arguments 0x7777 16 bytes (kind 0, 1 record(s) of 16 bytes, as the execution reads them) host upload: same
    both  00000003 00000001 00000000 00000000
  vertex buffer 0 0x8888 16 bytes (view 16) host upload: same
    both  00000063 00000001 00000000 00000000
"""

DRAW_WITH_FOLLOWING_DIFFERENT_VIEW_CAPTURE = """op 130 stage f22a76fcb967ee59
  indirect arguments 0x7777 16 bytes (kind 0, 1 record(s) of 16 bytes, as the execution reads them) host upload: same
    both  00000003 00000001 00000000 00000000
  vertex buffer 0 0x8888 16 bytes (view 16) host upload: DIFFERS (4 of 16 bytes)
    title  00000063 00000001 00000000 00000000
    host  00000062 00000001 00000000 00000000
"""


class IndirectReportTests(unittest.TestCase):
    def write_capture(self, folder: Path, text: str, frame: int = 17) -> Path:
        path = folder / f"frame-{frame}-bytes.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def test_decodes_dispatch_arguments_from_real_same_line_header(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write_capture(folder, SAME_CAPTURE)
            records = collect_records(folder, frame=17, op=121, shader="F22A76")
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record.address, 0x1234)
        self.assertEqual(record.host_status, "same")
        self.assertEqual(record.title_status, "read")
        expected = [{"group_count_x": 2, "group_count_y": 3, "group_count_z": 4}]
        self.assertEqual(record.as_report()["title_records"], expected)
        self.assertEqual(record.as_report()["host_records"], expected)

    def test_reports_different_title_and_host_values_from_real_header(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame-17-bytes.txt"
            path.write_text(DIFF_CAPTURE, encoding="utf-8")
            record = parse_bytes_file(path)[0]
        self.assertEqual(record.host_status, "differs")
        self.assertEqual(record.title_words, [2, 3, 4])
        self.assertEqual(record.host_words, [2, 9, 4])
        self.assertEqual(
            record.as_report()["host_records"],
            [{"group_count_x": 2, "group_count_y": 9, "group_count_z": 4}],
        )

    def test_keeps_title_values_when_host_copy_was_not_read(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame-17-bytes.txt"
            path.write_text(UNREAD_CAPTURE, encoding="utf-8")
            record = parse_bytes_file(path)[0]
        self.assertEqual(record.host_status, "not-read")
        self.assertIn("scratch buffer", record.host_reason or "")
        self.assertEqual(record.title_status, "read")
        self.assertEqual(record.title_words, [2, 3, 4])
        self.assertIsNone(record.host_words)

    def test_truncated_same_copy_does_not_claim_title_words_as_host_words(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame-17-bytes.txt"
            path.write_text(TRUNCATED_CAPTURE, encoding="utf-8")
            record = parse_bytes_file(path)[0]
        self.assertEqual(record.host_status, "same-truncated")
        self.assertEqual(record.title_status, "read")
        self.assertEqual(record.title_words, [2, 3, 4])
        self.assertIn("shorter than title", record.host_reason or "")
        self.assertIsNone(record.host_words)
        self.assertIsNone(record.as_report()["host_records"])

    def test_decodes_mesh_dispatch_using_runtime_kind_ten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame-17-bytes.txt"
            path.write_text(MESH_CAPTURE, encoding="utf-8")
            record = parse_bytes_file(path)[0]
        self.assertEqual(record.kind, 10)
        self.assertEqual(record.as_report()["kind_name"], "mesh-dispatch")
        self.assertEqual(
            record.as_report()["title_records"],
            [{"group_count_x": 2, "group_count_y": 3, "group_count_z": 4}],
        )

    def test_decodes_draw_and_indexed_draw_runtime_kinds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write_capture(folder, DRAW_CAPTURE)
            self.write_capture(folder, INDEXED_CAPTURE, frame=18)
            draw = parse_bytes_file(folder / "frame-17-bytes.txt")[0]
            indexed = parse_bytes_file(folder / "frame-18-bytes.txt")[0]
        self.assertEqual(draw.as_report()["kind_name"], "draw")
        self.assertEqual(
            draw.as_report()["title_records"],
            [{
                "vertex_count": 12,
                "instance_count": 2,
                "start_vertex": 5,
                "start_instance": 7,
            }],
        )
        self.assertEqual(indexed.as_report()["kind_name"], "draw-indexed")
        self.assertEqual(
            indexed.as_report()["title_records"],
            [{
                "index_count": 12,
                "instance_count": 2,
                "start_index": 5,
                "base_vertex": -1,
                "start_instance": 7,
            }],
        )

    def test_decodes_multiple_records_using_the_reported_stride(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame-17-bytes.txt"
            path.write_text(MULTI_CAPTURE, encoding="utf-8")
            record = parse_bytes_file(path)[0]
        self.assertEqual(record.count, 2)
        self.assertEqual(
            record.as_report()["title_records"],
            [
                {"group_count_x": 1, "group_count_y": 2, "group_count_z": 3},
                {"group_count_x": 4, "group_count_y": 5, "group_count_z": 6},
            ],
        )

    def test_preserves_host_bytes_when_title_is_unreadable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame-17-bytes.txt"
            path.write_text(TITLE_UNREADABLE_CAPTURE, encoding="utf-8")
            record = parse_bytes_file(path)[0]
        self.assertEqual(record.host_status, "read")
        self.assertEqual(record.title_status, "unreadable")
        self.assertIsNone(record.title_words)
        self.assertEqual(record.host_words, [2, 3, 4])

    def test_accepts_empty_title_and_host_word_lines(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame-17-bytes.txt"
            path.write_text(EMPTY_WORDS_CAPTURE, encoding="utf-8")
            record = parse_bytes_file(path)[0]

        self.assertEqual(record.host_status, "differs")
        self.assertEqual(record.title_status, "read")
        self.assertEqual(record.title_words, [])
        self.assertEqual(record.host_words, [])
        self.assertEqual(record.as_report()["title_records"], [])
        self.assertEqual(record.as_report()["host_records"], [])

    def test_accepts_empty_both_word_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "frame-17-bytes.txt"
            path.write_text(EMPTY_BOTH_CAPTURE, encoding="utf-8")
            record = parse_bytes_file(path)[0]

        self.assertEqual(record.host_status, "same")
        self.assertEqual(record.title_words, [])
        self.assertEqual(record.host_words, [])

    def test_parser_stops_before_following_ordinary_view_payloads(self) -> None:
        captures = (
            DRAW_WITH_FOLLOWING_VIEW_CAPTURE,
            DRAW_WITH_FOLLOWING_DIFFERENT_VIEW_CAPTURE,
        )
        for capture in captures:
            with self.subTest(capture=capture):
                with tempfile.TemporaryDirectory() as temporary:
                    path = self.write_capture(Path(temporary), capture)
                    record = parse_bytes_file(path)[0]

                expected = [3, 1, 0, 0]
                self.assertEqual(record.title_words, expected)
                self.assertEqual(record.host_words, expected)
                self.assertEqual(record.host_status, "same")
                expected_record = [{
                    "vertex_count": 3,
                    "instance_count": 1,
                    "start_vertex": 0,
                    "start_instance": 0,
                }]
                self.assertEqual(record.as_report()["title_records"], expected_record)
                self.assertEqual(
                    record.as_report()["host_records"],
                    expected_record,
                )

    def test_capture_with_operations_but_no_indirect_views_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write_capture(folder, NO_INDIRECT_CAPTURE)
            self.assertEqual(collect_records(folder), [])

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exit_code = main([str(folder), "--json"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(output.getvalue().strip(), "[]")

    def test_filters_out_non_matching_operations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.write_capture(folder, SAME_CAPTURE)
            self.assertEqual(collect_records(folder, op=120), [])
            self.assertEqual(collect_records(folder, shader="different"), [])

    def test_decodes_signed_base_vertex(self) -> None:
        self.assertEqual(
            decode_one(1, [12, 2, 5, 0xFFFFFFFF, 7])["base_vertex"],
            -1,
        )

    def test_invalid_capture_filename_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "not-a-frame.txt"
            path.write_text(SAME_CAPTURE, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not a frame byte report"):
                parse_bytes_file(path)


if __name__ == "__main__":
    unittest.main()
