"""End-to-end verification tests for the yeoggwan-dev ASR dataset pipeline."""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "data" / "f4a-conf-2025-dataset"
# Real-data totals are read from the manifests so adding talks does not break the cross-tool checks.
REAL_SPEAKERS = len(list(DATASET_DIR.glob("*/manifest.jsonl")))
REAL_CLIPS = sum(
    1 for mf in DATASET_DIR.glob("*/manifest.jsonl") for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()
)
GLOSSARY_CSV = REPO_ROOT / "glossary.csv"
FINETUNE_SH = REPO_ROOT / "finetune.sh"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import audit  # noqa: E402
import eval_sensevoice  # noqa: E402
import export_sensevoice  # noqa: E402
import review_csv  # noqa: E402
import rules  # noqa: E402
import split_silence  # noqa: E402


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


def _has_emoji(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (
            0x1F300 <= cp <= 0x1FAFF
            or 0x2600 <= cp <= 0x27BF
            or 0xFE00 <= cp <= 0xFE0F
            or cp == 0x200D
        ):
            return True
    return False


class TestRepoConventions(unittest.TestCase):
    PY_SCRIPTS = (
        "audit.py",
        "rules.py",
        "review_csv.py",
        "export_sensevoice.py",
        "eval_sensevoice.py",
        "split_silence.py",
    )

    def test_python310_ast_and_stdlib_only(self) -> None:
        stdlib = sys.stdlib_module_names
        local_mods = {Path(name).stem for name in self.PY_SCRIPTS}
        for name in (*self.PY_SCRIPTS, "tests/test_pipeline.py"):
            src = (REPO_ROOT / name).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=name, feature_version=(3, 10))
            if name.startswith("tests/"):
                continue
            ext_imports: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in stdlib and top not in local_mods:
                            ext_imports.add(top)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top not in stdlib and top not in local_mods:
                        ext_imports.add(top)
            if name == "eval_sensevoice.py":
                self.assertEqual(ext_imports, {"funasr"})
            else:
                self.assertEqual(ext_imports, set(), f"Unexpected external imports in {name}: {ext_imports}")

    def test_no_emoji_or_em_dash(self) -> None:
        files = [REPO_ROOT / name for name in self.PY_SCRIPTS] + [
            GLOSSARY_CSV,
            FINETUNE_SH,
            Path(__file__).resolve(),
        ]
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Found em dash in {path.name}")
            self.assertFalse(_has_emoji(text), f"Found emoji in {path.name}")

    def test_glossary_csv_integrity(self) -> None:
        with GLOSSARY_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
        self.assertGreater(len(rows), 4)
        self.assertEqual(rows[0], ["선호표기", "비선호표기", "비고", "예외"])
        self.assertEqual(rows[1][0], "Kubernetes")
        self.assertEqual(rows[2][0], "LLM")
        self.assertEqual(rows[3][0], "PyTorch")

        seen_pref: set[str] = set()
        seen_var: set[str] = set()
        for idx, row in enumerate(rows[1:], 2):
            self.assertEqual(len(row), 4, f"glossary.csv:{idx} must have 4 columns")
            pref = rules.normalize_nfc(row[0].strip())
            self.assertTrue(pref, f"glossary.csv:{idx} empty preferred term")
            self.assertNotIn(pref, seen_pref, f"Duplicate preferred term: {pref}")
            seen_pref.add(pref)
            variants = [rules.normalize_nfc(v.strip()) for v in row[1].split(",") if v.strip()]
            self.assertTrue(variants, f"glossary.csv:{idx} has no variants")
            for var in variants:
                self.assertNotEqual(var, pref, f"Self-replacement: {var}")
                self.assertNotIn(var, seen_var, f"Duplicate variant: {var}")
                seen_var.add(var)
            for word in [rules.normalize_nfc(w.strip()) for w in row[3].split(",") if w.strip()]:
                self.assertTrue(
                    any(word.startswith(v) for v in variants),
                    f"glossary.csv:{idx} exception {word} must start with one of its variants",
                )
                self.assertNotIn(word, variants, f"glossary.csv:{idx} exception {word} is also a variant")

        repls = rules.load_replacements(GLOSSARY_CSV)
        for pref in seen_pref:
            self.assertEqual(
                rules._replace_glossary(pref, repls),
                pref,
                f"Preferred term triggers chained glossary replacement: {pref}",
            )

    def test_finetune_sh_syntax_and_wrapper(self) -> None:
        self.assertTrue(os.access(FINETUNE_SH, os.X_OK), "finetune.sh must be executable")
        syn = subprocess.run(["bash", "-n", str(FINETUNE_SH)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, syn.stderr)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            train_jsonl = tmp / "train.jsonl"
            val_jsonl = tmp / "val.jsonl"
            train_jsonl.write_text('{"key":"k1"}\n', encoding="utf-8")
            val_jsonl.write_text('{"key":"k2"}\n', encoding="utf-8")

            base_env = _clean_env(
                {
                    "VENV_DIR": str(tmp / "no_venv"),
                    "TRAIN_JSONL": str(train_jsonl),
                    "VAL_JSONL": str(val_jsonl),
                    "OUT_DIR": str(tmp / "out"),
                }
            )
            base_env.pop("PYTHONPATH", None)

            # Fail-fast when train JSONL is missing.
            miss_res = subprocess.run(
                [str(FINETUNE_SH)],
                env={**base_env, "TRAIN_JSONL": str(tmp / "missing.jsonl")},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(miss_res.returncode, 0)
            self.assertIn("train JSONL missing", miss_res.stderr)

            # Fail-fast when funasr is unavailable.
            nofunasr_res = subprocess.run(
                [str(FINETUNE_SH)],
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(nofunasr_res.returncode, 0)
            self.assertIn("funasr is not installed", nofunasr_res.stderr)

            # Verify env overrides and train_ds.py invocation using a stub funasr package.
            fake_site = tmp / "site"
            (fake_site / "funasr" / "bin").mkdir(parents=True)
            (fake_site / "funasr" / "__init__.py").write_text("", encoding="utf-8")
            (fake_site / "funasr" / "bin" / "train_ds.py").write_text(
                "import json, sys; print('ARGS=' + json.dumps(sys.argv[1:]))\n",
                encoding="utf-8",
            )
            run_env = {
                **base_env,
                "PYTHONPATH": str(fake_site),
                "MODEL": "custom/SenseVoiceSmall",
                "EPOCHS": "7",
                "LR": "1e-4",
                "BATCH_BINS": "12000",
                "DEVICE": "0",
            }
            ok_res = subprocess.run(
                [str(FINETUNE_SH), "++train_conf.log_interval=5"],
                env=run_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
            self.assertIn("++model=custom/SenseVoiceSmall", ok_res.stdout)
            self.assertIn("++train_conf.max_epoch=7", ok_res.stdout)
            self.assertIn("++optim_conf.lr=1e-4", ok_res.stdout)
            self.assertIn("++dataset_conf.batch_size=12000", ok_res.stdout)
            self.assertIn("++device=cuda:0", ok_res.stdout)
            self.assertIn("++train_conf.log_interval=5", ok_res.stdout)
            self.assertTrue((tmp / "out" / "train.log").is_file())


class TestRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repls = rules.load_replacements(GLOSSARY_CSV)

    def test_normalization_and_boundaries(self) -> None:
        nfd = unicodedata.normalize("NFD", "데비안 커널 팀에서 10 GB 사용!")
        self.assertEqual(rules.apply_rules(nfd, lang="ko", replacements=self.repls), "Debian 커널 팀에서 10GB 사용.")

        # Leading-dot domains/dotfiles must preserve preceding space.
        bsky = "혹은 블루스카이에 가입을 하게 되시면 .bsky.social이라는 계정이 자동으로 생성이 돼요."
        bsky_out = rules.apply_rules(bsky, lang="ko", replacements=self.repls)
        self.assertEqual(
            bsky_out,
            "혹은 Bluesky에 가입을 하게 되시면 .bsky.social이라는 계정이 자동으로 생성이 돼요.",
        )
        self.assertEqual(rules.find_violations(bsky_out, replacements=self.repls, lang="ko"), [])

        # Quotes, brackets, ellipses, contractions, technical hyphens/dots.
        en = "Um, “don’t” break RISC-V, llama.cpp, or Apache-2.0 (v1)... Right?!"
        en_out = rules.apply_rules(en, lang="en", replacements=self.repls)
        self.assertEqual(en_out, "don't break RISC-V, llama.cpp, or Apache-2.0 v1 Right?")
        self.assertEqual(rules.find_violations(en_out, replacements=self.repls, lang="en"), [])

        # 예외 column: 메타 -> Meta, but 메타데이터 and 메타버스 stay and are not violations.
        meta = "메타에서 만든 메타데이터와 메타버스"
        self.assertEqual(
            rules.apply_rules(meta, lang="ko", replacements=self.repls), "Meta에서 만든 메타데이터와 메타버스"
        )
        self.assertEqual(rules.find_violations("메타데이터와 메타버스", replacements=self.repls, lang="ko"), [])

        # Longest-first glossary matching & Hangul left-boundary protection.
        self.assertEqual(
            rules.apply_rules("미니데브콘프에서 K8s를 쓰고 트러스트한다.", lang="ko", replacements=self.repls),
            "MiniDebConf에서 Kubernetes를 쓰고 트러스트한다.",
        )
        self.assertEqual(
            rules.apply_rules("3 개를 2026 년 50 % 달성, 어 그 그 결과.", lang="ko", replacements=self.repls),
            "3개를 2026년 50% 달성, 그 결과.",
        )
        self.assertEqual(
            rules.apply_rules("I, I, I think that that you you had had it.", lang="en"),
            "I think that that you you had had it.",
        )

    def test_remap_audio_path(self) -> None:
        src = "/home/elicer/yeoggwan-dev/data/f4a-conf-2025-dataset/남정현/clips/0001.wav"
        self.assertEqual(
            rules.remap_audio_path(src, None),
            "data/f4a-conf-2025-dataset/남정현/clips/0001.wav",
        )
        self.assertEqual(
            rules.remap_audio_path(src, "/workspace/yeoggwan-dev"),
            "/workspace/yeoggwan-dev/data/f4a-conf-2025-dataset/남정현/clips/0001.wav",
        )

    def test_real_dataset_idempotent_zero_violations(self) -> None:
        count = 0
        for mf in sorted(DATASET_DIR.glob("*/manifest.jsonl")):
            for line in mf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                count += 1
                if row.get("exclude"):
                    continue
                lang = row.get("language") or "ko"
                once = rules.apply_rules(row["text"], lang=lang, replacements=self.repls)
                twice = rules.apply_rules(once, lang=lang, replacements=self.repls)
                self.assertEqual(twice, once)
                self.assertEqual(rules.find_violations(once, replacements=self.repls, lang=lang), [])
        self.assertEqual(count, REAL_CLIPS)


class TestAudit(unittest.TestCase):
    def test_synthetic_flags_and_validation(self) -> None:
        flags, _, _ = audit.audit_clip("반복 반복 반복 반복 테스트", 3.0, "ko", idx=10, total=20)
        self.assertIn("repeat_ngram", flags)

        flags, _, _ = audit.audit_clip("한국어가 섞인 English clip", 4.0, "en", idx=10, total=20)
        self.assertIn("script_mismatch", flags)

        flags, _, _ = audit.audit_clip("This is purely an English sentence inside Korean.", 5.0, "ko", idx=10, total=20)
        self.assertIn("script_mismatch", flags)

        flags, _, _ = audit.audit_clip("큰 박수로 환영 부탁드립니다.", 4.0, "ko", idx=0, total=20)
        self.assertIn("mc_candidate", flags)

        flags, _, _ = audit.audit_clip("느린 문장...", 26.0, "ko", idx=10, total=20, is_duplicate=True)
        for expected in ("bad_duration", "low_cps", "abnormal_punct", "duplicate_text"):
            self.assertIn(expected, flags)

        with tempfile.TemporaryDirectory() as td:
            sp_dir = Path(td) / "spk1"
            sp_dir.mkdir()
            (sp_dir / "manifest.jsonl").write_text(
                '{"audio":"a.wav","text":"hi","duration":null,"speaker":"spk1"}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                audit.audit_dataset(Path(td))

            (sp_dir / "manifest.jsonl").write_text(
                '{"audio":"a.wav","text":"hi","duration":true,"speaker":"spk1"}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                audit.audit_dataset(Path(td))

            res = subprocess.run(
                [sys.executable, str(REPO_ROOT / "audit.py"), td],
                env=_clean_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("error:", res.stderr)

    def test_real_dataset_audit_and_nfd_filter(self) -> None:
        report = audit.audit_dataset(DATASET_DIR)
        self.assertEqual(report["summary"]["speakers"], REAL_SPEAKERS)
        self.assertEqual(report["summary"]["clips"], REAL_CLIPS)
        self.assertGreater(report["summary"]["flagged_clips"], 0)

        nfd_nam = unicodedata.normalize("NFD", "남정현")
        filtered = audit.audit_dataset(DATASET_DIR, speakers=audit.parse_speakers([nfd_nam]))
        self.assertEqual(filtered["summary"]["speakers"], 1)
        self.assertEqual(filtered["speakers"][0]["speaker"], "남정현")


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_pipeline_real_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            audit_json = tmp / "audit.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = audit.main(["--dataset-dir", str(DATASET_DIR), "--json", str(audit_json), "--top", "0"])
            self.assertEqual(rc, 0)
            self.assertIn(f"Total: {REAL_SPEAKERS} speakers, {REAL_CLIPS} clips", buf.getvalue())
            audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
            self.assertEqual(audit_data["summary"]["clips"], REAL_CLIPS)

            combined_csv = tmp / "review.csv"
            per_spk_csvs = tmp / "csvs"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = review_csv.main(
                    [
                        "export",
                        "--dataset-dir",
                        str(DATASET_DIR),
                        "--audit-json",
                        str(audit_json),
                        "-o",
                        str(combined_csv),
                        "--out-dir",
                        str(per_spk_csvs),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn(f"Exported {REAL_CLIPS} clips ({REAL_SPEAKERS} speakers)", buf.getvalue())
            self.assertIn("remaining_violations=0", buf.getvalue())
            self.assertTrue(combined_csv.read_bytes().startswith(b"\xef\xbb\xbf"))
            self.assertEqual(len(list(per_spk_csvs.glob("*.csv"))), REAL_SPEAKERS)

            with combined_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(tuple(reader.fieldnames or ()), review_csv.CSV_COLUMNS)
                rows = list(reader)
            self.assertEqual(len(rows), REAL_CLIPS)

            # Confirm every audit-flagged clip retains its audit flags in the CSV.
            audit_flags = {(c["speaker"], c["clip_id"]): set(c["flags"]) for c in audit_data["clips"]}
            matched = 0
            for row in rows:
                key = (row["speaker"], row["clip_id"])
                if key in audit_flags:
                    csv_flags = set(row["flags"].split(";")) if row["flags"] else set()
                    self.assertTrue(audit_flags[key].issubset(csv_flags))
                    matched += 1
            self.assertEqual(matched, len(audit_flags))

            # Clips already excluded in the web review app come through as exclude=1.
            pre_excluded = sum(1 for r in rows if r["exclude"])
            free = [i for i, r in enumerate(rows) if not r["exclude"]]

            # Simulate team review: exclude 5 rows with all truthy forms, manually edit 2 rows.
            for idx, marker in zip(free, ("1", "y", "YES", "True", "x")):
                rows[idx]["exclude"] = marker
            rows[free[10]]["corrected_text"] = "Kubernetes와 PyTorch 10 GB 테스트!"
            rows[free[11]]["corrected_text"] = "FOSS for All 발표입니다."

            edited_csv = tmp / "edited.csv"
            with edited_csv.open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=review_csv.CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

            reviewed_dir = tmp / "reviewed_dataset"
            merged_manifest = tmp / "merged.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = review_csv.main(
                    [
                        "import",
                        str(edited_csv),
                        "--out-dir",
                        str(reviewed_dir),
                        "-o",
                        str(merged_manifest),
                        "--normalize",
                    ]
                )
            self.assertEqual(rc, 0)
            kept = REAL_CLIPS - 5 - pre_excluded
            self.assertIn(
                f"kept={kept}, excluded={5 + pre_excluded}, empty_dropped=0, edited=2, warnings=0", buf.getvalue()
            )
            merged_rows = [json.loads(line) for line in merged_manifest.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(merged_rows), kept)
            merged_texts = {r["text"] for r in merged_rows}
            self.assertIn("Kubernetes와 PyTorch 10GB 테스트.", merged_texts)
            self.assertIn("FOSS for All 발표입니다.", merged_texts)

            # Export to SenseVoice from both per-speaker dir and merged manifest with NFD val speaker.
            sv_dir = tmp / "sensevoice_dir"
            sv_merged = tmp / "sensevoice_merged"
            nfd_nam = unicodedata.normalize("NFD", "남정현")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = export_sensevoice.main(
                    [
                        "--dataset-dir",
                        str(reviewed_dir),
                        "-o",
                        str(sv_dir),
                        "--val-speakers",
                        nfd_nam,
                        "Ian_Wagner",
                        "--audio-root",
                        "/workspace/yeoggwan-dev",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn(f"total: {kept} clips", buf.getvalue())
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = export_sensevoice.main(
                    [
                        str(merged_manifest),
                        "-o",
                        str(sv_merged),
                        "--val-speakers",
                        "남정현,Ian_Wagner",
                        "--audio-root",
                        "/workspace/yeoggwan-dev",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(
                (sv_dir / "train.jsonl").read_text(encoding="utf-8"),
                (sv_merged / "train.jsonl").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                (sv_dir / "val.jsonl").read_text(encoding="utf-8"),
                (sv_merged / "val.jsonl").read_text(encoding="utf-8"),
            )

            expected_fields = {
                "key",
                "text_language",
                "emo_target",
                "event_target",
                "with_or_wo_itn",
                "target",
                "source",
                "target_len",
                "source_len",
            }
            split_speakers: dict[str, set[str]] = {"train": set(), "val": set()}
            total_exported = 0
            for split in ("train", "val"):
                j_lines = (sv_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                scp_lines = (sv_dir / f"{split}_wav.scp").read_text(encoding="utf-8").splitlines()
                txt_lines = (sv_dir / f"{split}_text.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(j_lines), len(scp_lines))
                self.assertEqual(len(j_lines), len(txt_lines))
                total_exported += len(j_lines)
                for jl, sl, tl in zip(j_lines, scp_lines, txt_lines):
                    entry = json.loads(jl)
                    self.assertEqual(set(entry.keys()), expected_fields)
                    self.assertIn(entry["text_language"], ("<|ko|>", "<|en|>"))
                    self.assertEqual(entry["emo_target"], "<|NEUTRAL|>")
                    self.assertEqual(entry["event_target"], "<|Speech|>")
                    self.assertEqual(entry["with_or_wo_itn"], "<|withitn|>")
                    self.assertEqual(entry["target_len"], len(entry["target"]))
                    self.assertGreaterEqual(entry["source_len"], 1)
                    self.assertTrue(
                        entry["source"].startswith("/workspace/yeoggwan-dev/data/f4a-conf-2025-dataset/"),
                        entry["source"],
                    )
                    self.assertEqual(sl, f"{entry['key']} {entry['source']}")
                    self.assertEqual(tl, f"{entry['key']} {entry['target']}")
                    split_speakers[split].add(entry["key"].split("__", 1)[0])

            self.assertEqual(total_exported, kept)
            self.assertTrue(split_speakers["train"].isdisjoint(split_speakers["val"]))
            self.assertEqual(split_speakers["val"], {"남정현", "Ian_Wagner"})
            self.assertEqual(len(split_speakers["train"]), REAL_SPEAKERS - 2)

            # Fail-fast checks on review_csv and export_sensevoice.
            bad_csv = tmp / "bad.csv"
            bad_csv.write_text("speaker,audio\n남정현,a.wav\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                review_csv.import_csv([bad_csv], output=tmp / "bad_out.jsonl")

            with self.assertRaises(ValueError):
                export_sensevoice.export_sensevoice([reviewed_dir], tmp / "bad1", val_speakers=["NoSuchSpeaker"])
            with self.assertRaises(ValueError):
                export_sensevoice.export_sensevoice(
                    [reviewed_dir],
                    tmp / "bad_all_val",
                    val_speakers=sorted(split_speakers["train"] | split_speakers["val"]),
                )
            with self.assertRaises(FileNotFoundError):
                export_sensevoice.export_sensevoice(
                    [reviewed_dir], tmp / "bad2", val_speakers=["남정현"], check_audio=True
                )

    def test_export_flagged_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ds = tmp / "dataset"
            sp_dir = ds / "tester"
            sp_dir.mkdir(parents=True)
            manifest_rows = [
                # Clean clip: no flags at all.
                {"audio": "/home/elicer/yeoggwan-dev/data/tester/clips/0001.wav", "text": "정상 문장입니다.", "duration": 2.0, "speaker": "tester"},
                # Plain auto_changed + glossary_applied only: must be excluded by --flagged-only.
                {"audio": "/home/elicer/yeoggwan-dev/data/tester/clips/0002.wav", "text": "데비안 10 GB 테스트!", "duration": 3.0, "speaker": "tester"},
                # Audit-flagged clip that also has glossary replacement: must be kept with all flags.
                {"audio": "/home/elicer/yeoggwan-dev/data/tester/clips/0003.wav", "text": "포스포올 반복 반복 반복 테스트", "duration": 3.0, "speaker": "tester"},
                # Remaining violation (empty_text after normalization) without audit flag: must be kept.
                {"audio": "/home/elicer/yeoggwan-dev/data/tester/clips/0004.wav", "text": "   ", "duration": 2.0, "speaker": "tester"},
            ]
            (sp_dir / "manifest.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n",
                encoding="utf-8",
            )
            audit_json = tmp / "synth_audit.json"
            audit_json.write_text(
                json.dumps(
                    {
                        "clips": [
                            {
                                "speaker": "tester",
                                "clip_id": "0003",
                                "audio": manifest_rows[2]["audio"],
                                "flags": ["repeat_ngram"],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            out_csv = tmp / "synth_flagged.csv"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = review_csv.main(
                    [
                        "export",
                        "--dataset-dir",
                        str(ds),
                        "--audit-json",
                        str(audit_json),
                        "-o",
                        str(out_csv),
                        "--flagged-only",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.read_bytes().startswith(b"\xef\xbb\xbf"))
            with out_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([r["clip_id"] for r in rows], ["0003", "0004"])
            self.assertEqual(
                set(rows[0]["flags"].split(";")),
                {"repeat_ngram", "auto_changed", "glossary_applied"},
            )
            self.assertEqual(rows[0]["auto_text"], "FOSS for All 반복 테스트")
            self.assertIn("empty_text", rows[1]["flags"].split(";"))

            # Without --audit-json, only remaining-violation rows are exported.
            out_no_audit = tmp / "synth_no_audit.csv"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = review_csv.main(
                    ["export", "--dataset-dir", str(ds), "-o", str(out_no_audit), "--flagged-only"]
                )
            self.assertEqual(rc, 0)
            with out_no_audit.open("r", encoding="utf-8-sig", newline="") as fh:
                no_audit_rows = list(csv.DictReader(fh))
            self.assertEqual([r["clip_id"] for r in no_audit_rows], ["0004"])

            # Verify --flagged-only on the real 15-speaker manifests matches audit.json 1:1.
            real_audit = tmp / "real_audit.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(
                    audit.main(["--dataset-dir", str(DATASET_DIR), "--json", str(real_audit), "--top", "0"]),
                    0,
                )
            real_flagged_csv = tmp / "real_flagged.csv"
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(
                    review_csv.main(
                        [
                            "export",
                            "--dataset-dir",
                            str(DATASET_DIR),
                            "--audit-json",
                            str(real_audit),
                            "-o",
                            str(real_flagged_csv),
                            "--flagged-only",
                        ]
                    ),
                    0,
                )
            audit_clips = json.loads(real_audit.read_text(encoding="utf-8"))["clips"]
            with real_flagged_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                flagged_rows = list(csv.DictReader(fh))
            self.assertEqual(len(flagged_rows), len(audit_clips))
            for r in flagged_rows:
                rflags = set(r["flags"].split(";")) - {"auto_changed", "glossary_applied"}
                self.assertTrue(rflags, f"Unexpected plain-auto row in --flagged-only output: {r['clip_id']}")


class TestSplitSilence(unittest.TestCase):
    def test_parse_and_plan_clips(self) -> None:
        log = "silence_start: -0.01\nsilence_end: 0.5 | d\nsilence_start: 2.0\nsilence_end: 2.2\nsilence_start: 59.0\n"
        self.assertEqual(split_silence.parse_silencedetect(log, 60.0), [(0.0, 0.5), (2.0, 2.2), (59.0, 60.0)])
        # Speech 0.5-2.0 (short, merged across the 0.2 s pause), then 2.2-59.0 (too long, cut at fine pauses).
        coarse = [(0.0, 0.5), (2.0, 2.2), (59.0, 60.0)]
        fine = [(15.0, 15.2), (30.0, 30.2), (45.0, 45.2)]
        clips = split_silence.plan_clips(coarse, fine, 60.0)
        self.assertEqual(clips[0], (0.35, 15.15))  # 0.5-15.0 merged, padded
        for s, e in clips:
            self.assertGreaterEqual(e - s, split_silence.MIN_DUR)
            self.assertLessEqual(e - s, split_silence.MAX_DUR + 2 * split_silence.PAD + 1e-9)
        self.assertAlmostEqual(clips[-1][1], 59.15)
        # No fine pause: hard cut in the middle keeps every clip under MAX_DUR.
        self.assertEqual(split_silence.split_long((0.0, 30.0), []), [(0.0, 15.0), (15.0, 30.0)])


class TestEvalSenseVoice(unittest.TestCase):
    def test_ignore_words_and_rescore(self) -> None:
        ig = frozenset({"이제", "뭐"})
        # Only whole words are dropped; "이제부터" stays.
        self.assertEqual(eval_sensevoice.normalize_text("그래서 이제, 뭐 이제부터 해요.", ig), "그래서 이제부터 해요")
        self.assertEqual(eval_sensevoice.cer("그래서 해요", "<|ko|>그래서 이제 해요"), 2 / 5)
        self.assertEqual(eval_sensevoice.char_errors("그래서 해요", "그래서 이제 해요", ig), (0, 5))
        with tempfile.TemporaryDirectory() as td:
            pred = Path(td) / "pred.jsonl"
            rec = eval_sensevoice.score_record(
                {"key": "남정현__0001", "text_language": "<|ko|>", "target": "그래서 해요", "source": "a.wav"},
                "<|ko|>그래서 이제 해요",
            )
            pred.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            plain, _ = eval_sensevoice.rescore_predictions(pred)
            ignored, _ = eval_sensevoice.rescore_predictions(pred, ig)
        self.assertEqual(plain["overall"]["char_edits"], 2)
        self.assertEqual(ignored["overall"]["char_edits"], 0)
        self.assertEqual(ignored["by_speaker"]["남정현"]["clips"], 1)

    def test_postprocess_glossary_train_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gl = Path(td) / "glossary.csv"
            gl.write_text("선호표기,비선호표기,비고,예외\nLinux,리눅스,,\nAzure,애저,,\n", encoding="utf-8")
            train = Path(td) / "train.jsonl"
            train.write_text(json.dumps({"target": "Linux 커널"}, ensure_ascii=False) + "\n", encoding="utf-8")
            full = eval_sensevoice.load_postprocess(gl)
            fair = eval_sensevoice.load_postprocess(gl, train)
        self.assertEqual(full, {"리눅스": "Linux", "애저": "Azure"})
        self.assertEqual(fair, {"리눅스": "Linux"})  # Azure never appears in train
        row = {"key": "남정현__0001", "text_language": "<|ko|>", "target": "Linux와 Azure", "source": "a.wav"}
        rec = eval_sensevoice.score_record(row, "<|ko|>리눅스와 애저", postprocess=fair)
        self.assertEqual(rec["hyp"], "Linux와 애저")
        self.assertEqual(rec["hyp_raw"], "<|ko|>리눅스와 애저")
        self.assertNotIn("hyp_raw", eval_sensevoice.score_record(row, "x"))

    def test_metrics_and_aggregation(self) -> None:
        raw = "<|ko|><|NEUTRAL|><|Speech|><|withitn|>" + unicodedata.normalize("NFD", "안녕하세요!")
        self.assertEqual(eval_sensevoice.normalize_text(raw), "안녕하세요")
        self.assertEqual(eval_sensevoice.cer("Hello, world!", "<|en|>hello world"), 0.0)
        self.assertEqual(eval_sensevoice.wer("Hello, world!", "<|en|>hello world"), 0.0)
        self.assertAlmostEqual(eval_sensevoice.wer("one two three", "one four three"), 1 / 3)
        self.assertEqual(eval_sensevoice.cer("", ""), 0.0)
        self.assertEqual(eval_sensevoice.cer("", "abc"), 1.0)

        rows = [
            {"key": "남정현__0001", "text_language": "<|ko|>", "target": "가나다라", "source": "a.wav"},
            {"key": "Ian_Wagner__0002", "text_language": "<|en|>", "target": "hello world", "source": "b.wav"},
        ]
        base_recs = [
            eval_sensevoice.score_record(rows[0], "<|ko|>가나다마"),
            eval_sensevoice.score_record(rows[1], "<|en|>hello there"),
        ]
        ft_recs = [
            eval_sensevoice.score_record(rows[0], "<|ko|>가나다라"),
            eval_sensevoice.score_record(rows[1], "<|en|>hello world"),
        ]
        base_sum = {"model": "base", **eval_sensevoice.aggregate_metrics(base_recs)}
        ft_sum = {"model": "ft", **eval_sensevoice.aggregate_metrics(ft_recs)}

        self.assertNotIn("wer", ft_sum["by_language"]["ko"])
        self.assertIn("wer", ft_sum["by_language"]["en"])
        self.assertEqual(ft_sum["overall"]["cer"], 0.0)
        self.assertEqual(ft_sum["by_language"]["en"]["wer"], 0.0)

        diff = eval_sensevoice.compare_summaries(base_sum, ft_sum)
        self.assertLess(diff["overall"]["cer"]["delta"], 0.0)
        self.assertLess(diff["by_language"]["en"]["wer"]["delta"], 0.0)
        report = eval_sensevoice.format_report(ft_sum, comparison=diff)
        self.assertIn("Comparison vs baseline", report)

    def test_cli_with_mocked_funasr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_site = tmp / "site"
            (fake_site / "funasr").mkdir(parents=True)
            (fake_site / "funasr" / "__init__.py").write_text(
                "class AutoModel:\n"
                "    def __init__(self, model, **kw): self.model = model\n"
                "    def generate(self, input, language, **kw):\n"
                "        if self.model == 'base':\n"
                "            return [{'text': f'<|{language}|>wrong'}]\n"
                "        if input.endswith('0001.wav'):\n"
                "            return [{'text': '<|ko|><|NEUTRAL|><|Speech|><|withitn|>테스트 문장.'}]\n"
                "        return [{'text': '<|en|><|NEUTRAL|><|Speech|><|withitn|>hello world'}]\n",
                encoding="utf-8",
            )
            wav1 = tmp / "0001.wav"
            wav2 = tmp / "0002.wav"
            wav1.write_bytes(b"RIFF0000WAVE")
            wav2.write_bytes(b"RIFF0000WAVE")
            val_jsonl = tmp / "val.jsonl"
            entries = [
                {"key": "남정현__0001", "text_language": "<|ko|>", "target": "테스트 문장.", "source": str(wav1)},
                {"key": "Ian_Wagner__0002", "text_language": "<|en|>", "target": "hello world", "source": str(wav2)},
            ]
            val_jsonl.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")

            env = _clean_env({"PYTHONPATH": str(fake_site)})
            base_json = tmp / "base.json"
            ft_json = tmp / "ft.json"
            pred_jsonl = tmp / "pred.jsonl"

            r1 = subprocess.run(
                [sys.executable, str(REPO_ROOT / "eval_sensevoice.py"), str(val_jsonl), "--model", "base", "--device", "cpu", "--out-json", str(base_json)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)

            r2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "eval_sensevoice.py"),
                    str(val_jsonl),
                    "--model",
                    "ft",
                    "--device",
                    "cpu",
                    "--out-json",
                    str(ft_json),
                    "--predictions-jsonl",
                    str(pred_jsonl),
                    "--compare",
                    str(base_json),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            ft_summary = json.loads(ft_json.read_text(encoding="utf-8"))
            self.assertEqual(ft_summary["overall"]["cer"], 0.0)
            self.assertLess(ft_summary["comparison"]["overall"]["cer"]["delta"], 0.0)
            self.assertEqual(len(pred_jsonl.read_text(encoding="utf-8").splitlines()), 2)

            # Missing audio fail-fast.
            missing_val = tmp / "missing_val.jsonl"
            missing_val.write_text(
                json.dumps({"key": "k", "text_language": "<|ko|>", "target": "hi", "source": str(tmp / "nope.wav")}) + "\n",
                encoding="utf-8",
            )
            r3 = subprocess.run(
                [sys.executable, str(REPO_ROOT / "eval_sensevoice.py"), str(missing_val)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r3.returncode, 1)
            self.assertIn("Missing 1 audio file", r3.stderr)


if __name__ == "__main__":
    unittest.main()
