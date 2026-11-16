"""Offline tests for app.summarize: no client is ever created here."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock

from app import config
from app import summarize as s
from app.templates import find_template, load_template, scan_templates

FIXTURES = Path(__file__).parent / "fixtures"
TRANSCRIPT = FIXTURES / "2026-11-14_1000" / "transcript.md"


def clean_env(**extra):
    """Process environment without any real AWS_* or BEDROCK_* values."""
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("AWS_", "BEDROCK_"))}
    base.update(extra)
    return mock.patch.dict(os.environ, base, clear=True)


class TemplateExtensionTests(unittest.TestCase):
    def test_shipped_templates_have_body_and_scan_flag(self):
        general, gaia = scan_templates(config.TEMPLATES_DIR)
        self.assertTrue(general.body.startswith("Write meeting notes"))
        self.assertNotIn("---", general.body.splitlines()[0])
        self.assertFalse(general.competitor_scan)
        self.assertTrue(gaia.competitor_scan)
        self.assertEqual(gaia.slug, "cohesity-gaia-discovery")

    def test_find_template(self):
        self.assertEqual(find_template("general meeting", config.TEMPLATES_DIR).slug,
                         "general-meeting")
        self.assertEqual(find_template("cohesity-gaia-discovery", config.TEMPLATES_DIR).name,
                         "Cohesity Gaia Discovery")
        self.assertIsNone(find_template("nope", config.TEMPLATES_DIR))

    def test_invalid_template_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.md"
            bad.write_text("---\nname: Bad\n")
            t = load_template(bad)
            self.assertFalse(t.valid)
            with self.assertRaises(s.SummaryError) as cm:
                s.summarize_meeting(TRANSCRIPT, bad, client_factory=self.fail)
            self.assertIn("invalid", cm.exception.menu_text)

    def test_empty_body_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            empty = Path(d) / "empty.md"
            empty.write_text("---\nname: Empty\n---\n\n")
            with self.assertRaises(s.SummaryError):
                s.summarize_meeting(TRANSCRIPT, empty, client_factory=self.fail)


class PromptTests(unittest.TestCase):
    def test_meta_from_header(self):
        meta = s.parse_meeting_meta(TRANSCRIPT.read_text(), TRANSCRIPT)
        self.assertEqual(meta, s.MeetingMeta("Meeting 2026-11-14 10:00", "2026-11-14",
                                             "10:00", "7:42", "2026-11-14_1000"))

    def test_meta_long_meeting_and_fallback(self):
        meta = s.parse_meeting_meta("# Meeting 2026-11-15 14:00 (1:02:10)\n", Path("x/t.md"))
        self.assertEqual(meta.duration, "1:02:10")
        meta = s.parse_meeting_meta("no header\n", Path("x/t.md"))
        self.assertEqual(meta.date, "unknown")

    def test_user_message_order(self):
        meta = s.parse_meeting_meta(TRANSCRIPT.read_text(), TRANSCRIPT)
        msg = s.build_user_message(meta, TRANSCRIPT.read_text(), "## Body\nDo it.", "Extra.")
        i_meta, i_tr, i_ins = (msg.index(t) for t in
                               ("<meeting_metadata>", "<transcript>", "<instructions>"))
        self.assertLess(i_meta, i_tr)
        self.assertLess(i_tr, i_ins)
        self.assertIn("Duration: 7:42\n", msg)
        self.assertIn("Folder: 2026-11-14_1000\n", msg)
        self.assertIn("**[00:02:40] Me:**", msg)
        self.assertTrue(msg.endswith("## Body\nDo it.\n\nExtra.\n</instructions>"))
        self.assertNotIn("{", msg.split("<instructions>")[1])

    def test_system_prompt_is_appendix_a(self):
        plan = (config.PROJECT_ROOT / "PLAN.md").read_text(encoding="utf-8")
        self.assertIn("> " + s.SYSTEM_PROMPT, plan)


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.env = Path(self._tmp.name) / "bedrock.env"

    def tearDown(self):
        self._tmp.cleanup()

    def test_missing_variables(self):
        self.env.write_text("AWS_PROFILE=dev\n")
        with clean_env():
            with self.assertRaises(s.SummaryError) as cm:
                s.load_settings(self.env)
        self.assertIn("BEDROCK_MODEL_ID and AWS_REGION", cm.exception.menu_text)

    def test_file_applied_over_environ_and_reread(self):
        self.env.write_text("BEDROCK_MODEL_ID=test-model-id\nexport AWS_REGION=test-region-1\n")
        os.chmod(self.env, 0o600)
        with clean_env(BEDROCK_MODEL_ID="from-shell"):
            st = s.load_settings(self.env)
            self.assertEqual((st.model_id, st.region, st.profile),
                             ("test-model-id", "test-region-1", None))
            self.env.write_text("BEDROCK_MODEL_ID=test-model-id-2\nAWS_REGION=test-region-1\n"
                                "AWS_PROFILE=test-profile\n")
            st = s.load_settings(self.env)
            self.assertEqual((st.model_id, st.profile), ("test-model-id-2", "test-profile"))
            status = s.credential_status()
        self.assertEqual(status["AWS_PROFILE"], "set")
        self.assertEqual(status["AWS_ACCESS_KEY_ID"], "unset")


class CompetitorTests(unittest.TestCase):
    def test_load_list(self):
        names = s.load_competitors(FIXTURES / "competitors_test.txt")
        self.assertEqual(names, ["Acme Search", "Globex Vault", "initech"])
        self.assertEqual(s.load_competitors(FIXTURES / "missing.txt"), [])
        self.assertEqual(s.load_competitors(config.TEMPLATES_DIR / "_competitors.txt"), [])

    def test_scan_case_and_word_boundary(self):
        names = ["Acme Search", "Initech", "C++Vault"]
        self.assertEqual(s.scan_competitors("they use ACME  search today", names),
                         ["Acme Search"])
        self.assertEqual(s.scan_competitors("Initechnology and acmesearch", names), [])
        self.assertEqual(s.scan_competitors("(initech)", names), ["Initech"])
        self.assertEqual(s.scan_competitors("moved off C++Vault.", names), ["C++Vault"])
        self.assertEqual(s.scan_competitors("anything", []), [])


class OutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.general, self.gaia = scan_templates(config.TEMPLATES_DIR)
        self.meta = s.MeetingMeta("Meeting 2026-11-14 10:00", "2026-11-14", "10:00", "7:42",
                                  "2026-11-14_1000")

    def tearDown(self):
        self._tmp.cleanup()

    def render(self, template, stop="end_turn", hits=()):
        usage = s.Usage(10, 20, 30, 1)
        return s.render_summary("## Summary\nText.", meta=self.meta, template=template,
                                model_id="test-model-id", generated=datetime(2026, 11, 14, 11, 5),
                                usage=usage, stop_reason=stop, competitor_hits=hits)

    def test_header(self):
        text = self.render(self.general)
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Meeting 2026-11-14 10:00")
        self.assertEqual(lines[2], "> Template: General Meeting (`general-meeting.md`) · "
                         "Model: `test-model-id` · Generated: 2026-11-14 11:05 · "
                         "Meeting: 2026-11-14 10:00, duration 7:42")
        self.assertEqual(lines[3], "<!-- tokens: input=10 output=20 total=30 calls=1; "
                         "stopReason=end_turn -->")
        self.assertNotIn("Warning", text)
        self.assertTrue(text.endswith("## Summary\nText.\n"))

    def test_stop_reason_warning_and_banner(self):
        text = self.render(self.gaia, stop="max_tokens", hits=["Acme Search"])
        self.assertTrue(text.startswith("> **WARNING: competitor names found"))
        self.assertIn("`max_tokens`", text)

    def test_naming_rules(self):
        self.assertEqual(s.output_path_for(self.dir, self.general).name, "summary.md")
        s.write_atomic(self.dir / "summary.md", self.render(self.general))
        self.assertEqual(s.header_template_file(self.dir / "summary.md"), "general-meeting.md")
        self.assertEqual(s.output_path_for(self.dir, self.general).name, "summary.md")
        self.assertEqual(s.output_path_for(self.dir, self.gaia).name,
                         "summary-cohesity-gaia-discovery.md")
        # banner above the header still detected
        s.write_atomic(self.dir / "summary.md", self.render(self.gaia, hits=["X"]))
        self.assertEqual(s.output_path_for(self.dir, self.gaia).name, "summary.md")
        # a hand-written summary.md is never overwritten
        (self.dir / "summary.md").write_text("my own notes\n")
        self.assertEqual(s.output_path_for(self.dir, self.general).name,
                         "summary-general-meeting.md")

    def test_write_atomic_leaves_no_temp(self):
        s.write_atomic(self.dir / "sub" / "summary.md", "x")
        self.assertEqual([p.name for p in (self.dir / "sub").iterdir()], ["summary.md"])


class DryRunTests(unittest.TestCase):
    def test_dry_run_prints_prompt_and_status_only(self):
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / "bedrock.env"
            env.write_text("BEDROCK_MODEL_ID=test-model-id\nAWS_REGION=test-region-1\n"
                           "AWS_ACCESS_KEY_ID=FAKEKEYVALUE\nAWS_SECRET_ACCESS_KEY=FAKESECRET\n")
            os.chmod(env, 0o600)
            buf = io.StringIO()
            with clean_env(), mock.patch.object(s, "default_client_factory",
                                                side_effect=AssertionError("no client")):
                with redirect_stdout(buf):
                    rc = s.main([str(TRANSCRIPT), "--template", "Cohesity Gaia Discovery",
                                 "--dry-run", "--env-file", str(env)])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn(s.SYSTEM_PROMPT, out)
        self.assertIn("<instructions>\nContext:", out)
        self.assertIn("BEDROCK_MODEL_ID: test-model-id", out)
        self.assertIn("AWS_ACCESS_KEY_ID: set", out)
        self.assertIn("AWS_SESSION_TOKEN: unset", out)
        self.assertIn("estimated input tokens (chars/4):", out)
        self.assertNotIn("FAKEKEYVALUE", out)
        self.assertNotIn("FAKESECRET", out)

    def test_list_templates(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(s.main(["--list-templates"]), 0)
        self.assertIn("General Meeting  [general-meeting.md]", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
