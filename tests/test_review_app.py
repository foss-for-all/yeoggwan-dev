"""Tests for the transcript review web server (review_app/server.py)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "review_app"))
sys.path.insert(0, str(REPO_ROOT))

import server  # noqa: E402


class DatasetUpdateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "화자" / "clips").mkdir(parents=True)
        (root / "화자" / "clips" / "0001.wav").write_bytes(b"RIFF")
        self.rows = [
            {"audio": "/x/화자/clips/0000.wav", "text": "첫 문장", "duration": 1.0, "speaker": "화자"},
            {"audio": "/x/화자/clips/0001.wav", "text": "기터부 얘기", "duration": 2.0, "speaker": "화자"},
        ]
        self.manifest = root / "화자" / "manifest.jsonl"
        self.manifest.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows), encoding="utf-8"
        )
        self.ds = server.Dataset(root)

    def tearDown(self):
        self.tmp.cleanup()

    def read(self):
        return [json.loads(l) for l in self.manifest.read_text(encoding="utf-8").splitlines()]

    def test_save_keeps_auto_text_and_other_lines(self):
        self.ds.update("화자", "0001", {"text": "GitHub\n 얘기", "reviewed": True})
        self.ds.update("화자", "0001", {"text": "GitHub 얘기요", "reviewed": True})
        rows = self.read()
        self.assertEqual(rows[0], self.rows[0])
        self.assertEqual(rows[1]["text"], "GitHub 얘기요")
        self.assertEqual(rows[1]["auto_text"], "기터부 얘기")
        self.assertTrue(rows[1]["reviewed"])

    def test_exclude_toggle_and_empty_text(self):
        with self.assertRaises(ValueError):
            self.ds.update("화자", "0000", {"text": " "})
        self.ds.update("화자", "0000", {"text": "", "exclude": True})
        self.assertTrue(self.read()[0]["exclude"])
        self.ds.update("화자", "0000", {"text": "첫 문장", "exclude": False})
        self.assertNotIn("exclude", self.read()[0])

    def test_audio_path_rejects_traversal(self):
        self.assertTrue(self.ds.audio_path("화자", "0001").is_file())
        for bad in ("../manifest", "0000", "0001.wav"):
            with self.assertRaises(KeyError):
                self.ds.audio_path("화자", bad)
        with self.assertRaises(KeyError):
            self.ds.audio_path("..", "0001")


class ReviewCsvInteropTest(unittest.TestCase):
    setUp = DatasetUpdateTest.setUp
    tearDown = DatasetUpdateTest.tearDown

    def test_export_keeps_web_exclusion(self):
        import csv
        import review_csv

        self.ds.update("화자", "0000", {"text": "", "exclude": True, "reviewed": True})
        out = Path(self.tmp.name) / "review.csv"
        stats = review_csv.export_csv(dataset_dir=Path(self.tmp.name), output=out)
        rows = {r["clip_id"]: r for r in csv.DictReader(out.open(encoding="utf-8-sig"))}
        self.assertEqual(rows["0000"]["exclude"], "1")
        self.assertEqual(rows["0001"]["exclude"], "")
        self.assertEqual(stats["remaining_violations"], 0)


class ReferenceDataTest(unittest.TestCase):
    def test_glossary_and_guidelines(self):
        entries = server.glossary()
        self.assertEqual(entries[0]["preferred"], "Kubernetes")
        self.assertIn("쿠버네티스", entries[0]["variants"])
        self.assertIn("고유명사", server.guidelines())


if __name__ == "__main__":
    unittest.main()
