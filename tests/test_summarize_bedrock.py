"""The Bedrock path with botocore.stub.Stubber: real client objects, no network.

Fake placeholders only ("test-model-id", "test-region-1", "testing" keys).
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import botocore.session
from botocore.stub import ANY, Stubber

from app import config
from app import summarize as s

FIXTURES = Path(__file__).parent / "fixtures"
TRANSCRIPT = FIXTURES / "2026-11-14_1000" / "transcript.md"
GENERAL = config.TEMPLATES_DIR / "general-meeting.md"
GAIA = config.TEMPLATES_DIR / "cohesity-gaia-discovery.md"


def reply(text="## Summary\nAll good.", stop="end_turn", extra_blocks=()):
    return {
        "output": {"message": {"role": "assistant",
                               "content": [*extra_blocks, {"text": text}]}},
        "stopReason": stop,
        "usage": {"inputTokens": 100, "outputTokens": 50, "totalTokens": 150},
        "metrics": {"latencyMs": 5},
    }


def expected_params(effort=True):
    p = {
        "modelId": "test-model-id",
        "system": [{"text": s.SYSTEM_PROMPT}],
        "messages": ANY,
        "inferenceConfig": {"maxTokens": 16000},
    }
    if effort:
        p["additionalModelRequestFields"] = {"output_config": {"effort": "medium"}}
    return p


class BedrockStubTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.out = tmp / "out"
        self.env = tmp / "bedrock.env"
        self.env.write_text("BEDROCK_MODEL_ID=test-model-id\nAWS_REGION=test-region-1\n")
        os.chmod(self.env, 0o600)
        self.competitors = FIXTURES / "competitors_test.txt"
        base = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "BEDROCK_"))}
        self._env_patch = mock.patch.dict(os.environ, base, clear=True)
        self._env_patch.start()
        self.client = botocore.session.Session().create_client(
            "bedrock-runtime", region_name="test-region-1",
            aws_access_key_id="testing", aws_secret_access_key="testing")
        self.stub = Stubber(self.client)
        self.stub.activate()
        self.factory_calls = []
        self.transcript_before = TRANSCRIPT.read_bytes()

    def tearDown(self):
        self.stub.deactivate()
        self._env_patch.stop()
        self._tmp.cleanup()
        self.assertEqual(TRANSCRIPT.read_bytes(), self.transcript_before)

    def factory(self, region, cfg):
        self.factory_calls.append((region, cfg))
        return self.client

    def run_summary(self, template=GENERAL):
        return s.summarize_meeting(TRANSCRIPT, template, self.out, self.factory,
                                   env_path=self.env, competitors_path=self.competitors)

    def error(self, code, message, status=400):
        self.stub.add_client_error("converse", service_error_code=code,
                                   service_message=message, http_status_code=status)

    # --- success -------------------------------------------------------------

    def test_success_writes_summary(self):
        self.stub.add_response("converse", reply(extra_blocks=[
            {"reasoningContent": {"reasoningText": {"text": "hidden"}}}]), expected_params())
        result = self.run_summary()
        self.stub.assert_no_pending_responses()
        self.assertEqual(result.path, self.out / "summary.md")
        self.assertEqual(result.stop_reason, "end_turn")
        self.assertEqual((result.usage.input_tokens, result.usage.output_tokens), (100, 50))
        self.assertEqual(result.warnings, [])
        text = result.path.read_text()
        self.assertIn("Model: `test-model-id`", text)
        self.assertIn("stopReason=end_turn", text)
        self.assertNotIn("hidden", text)
        region, cfg = self.factory_calls[0]
        self.assertEqual(region, "test-region-1")
        self.assertEqual((cfg.connect_timeout, cfg.read_timeout), (10, 900))
        self.assertEqual(cfg.retries, {"total_max_attempts": 3, "mode": "standard"})

    def test_request_shape(self):
        captured = {}

        class Fake:
            def converse(self, **kw):
                captured.update(kw)
                return reply()

        s.summarize_meeting(TRANSCRIPT, GENERAL, self.out, lambda r, c: Fake(),
                            env_path=self.env)
        self.assertNotIn("temperature", captured["inferenceConfig"])
        self.assertNotIn("topP", captured["inferenceConfig"])
        user = captured["messages"][0]["content"][0]["text"]
        self.assertTrue(user.startswith("<meeting_metadata>\nTitle: Meeting 2026-11-14 10:00"))
        self.assertIn("<instructions>\nWrite meeting notes", user)

    def test_rerun_same_template_overwrites_other_template_new_file(self):
        self.stub.add_response("converse", reply("first"), expected_params())
        self.stub.add_response("converse", reply("second"), expected_params())
        self.stub.add_response("converse", reply("## Summary\nGaia notes"), expected_params())
        self.assertEqual(self.run_summary().path.name, "summary.md")
        self.assertEqual(self.run_summary().path.name, "summary.md")
        self.assertIn("second", (self.out / "summary.md").read_text())
        self.assertEqual(self.run_summary(GAIA).path.name, "summary-cohesity-gaia-discovery.md")
        self.assertIn("second", (self.out / "summary.md").read_text())

    def test_max_tokens_warns(self):
        self.stub.add_response("converse", reply(stop="max_tokens"), expected_params())
        result = self.run_summary()
        self.assertEqual(result.stop_reason, "max_tokens")
        self.assertTrue(any("max_tokens" in w for w in result.warnings))
        self.assertIn("> **Warning:** the model stopped with `max_tokens`",
                      result.path.read_text())

    def test_output_config_rejected_retries_without_it(self):
        self.error("ValidationException",
                   "The model returned the following errors: output_config: Extra inputs are "
                   "not permitted")
        self.stub.add_response("converse", reply(), expected_params(effort=False))
        result = self.run_summary()
        self.stub.assert_no_pending_responses()
        self.assertEqual(result.usage.calls, 1)

    # --- error mapping -------------------------------------------------------

    def assert_menu(self, code, message, needle, status=400):
        self.error(code, message, status)
        with self.assertRaises(s.SummaryError) as cm:
            self.run_summary()
        self.assertIn(needle, cm.exception.menu_text)
        self.assertLessEqual(len(cm.exception.menu_text), 90)
        self.assertFalse(self.out.exists())
        return cm.exception

    def test_expired_token(self):
        self.assert_menu("ExpiredTokenException",
                         "The security token included in the request is expired",
                         "expired", 403)

    def test_access_denied(self):
        self.assert_menu("AccessDeniedException",
                         "You don't have access to the model with the specified model ID.",
                         "No Bedrock access", 403)

    def test_on_demand_throughput(self):
        exc = self.assert_menu(
            "ValidationException",
            "Invocation of model ID test-model-id with on-demand throughput isn't supported. "
            "Retry your request with the ID or ARN of an inference profile that contains "
            "this model.", "inference profile ID")
        self.assertIn("ValidationException", exc.detail)

    def test_throttling(self):
        self.assert_menu("ThrottlingException", "Too many requests", "busy", 429)

    def test_other_validation_error_not_retried(self):
        self.assert_menu("ValidationException", "messages: bad", "rejected")
        self.stub.assert_no_pending_responses()

    def test_missing_variables_before_any_client(self):
        self.env.write_text("AWS_PROFILE=test-profile\n")
        with self.assertRaises(s.SummaryError) as cm:
            self.run_summary()
        self.assertIn("Missing BEDROCK_MODEL_ID", cm.exception.menu_text)
        self.assertEqual(self.factory_calls, [])

    def test_non_client_errors_map(self):
        from botocore.exceptions import (NoCredentialsError, ProfileNotFound,
                                         ReadTimeoutError)
        cases = [
            (NoCredentialsError(), "No AWS credentials"),
            (ProfileNotFound(profile="x"), "AWS_PROFILE"),
            (ReadTimeoutError(endpoint_url="https://example.invalid"), "timed out"),
        ]
        for exc, needle in cases:
            with self.subTest(exc=type(exc).__name__):
                def factory(region, cfg, exc=exc):
                    class Fake:
                        def converse(self, **kw):
                            raise exc
                    return Fake()
                with self.assertRaises(s.SummaryError) as cm:
                    s.summarize_meeting(TRANSCRIPT, GENERAL, self.out, factory,
                                        env_path=self.env)
                self.assertIn(needle, cm.exception.menu_text)

    # --- competitor scan -----------------------------------------------------

    def test_competitor_retry_clears_hit(self):
        self.stub.add_response("converse", reply("They use Acme Search today."),
                               expected_params())
        self.stub.add_response("converse", reply("They use their current solution today."),
                               expected_params())
        result = self.run_summary(GAIA)
        self.stub.assert_no_pending_responses()
        self.assertEqual(result.competitor_hits, [])
        self.assertEqual(result.usage.calls, 2)
        self.assertEqual(result.usage.output_tokens, 100)
        text = result.path.read_text()
        self.assertNotIn("WARNING", text)
        self.assertNotIn("Acme", text)

    def test_competitor_still_present_gets_banner(self):
        self.stub.add_response("converse", reply("Acme Search and Globex Vault."),
                               expected_params())
        self.stub.add_response("converse", reply("Still mentions INITECH."), expected_params())
        result = self.run_summary(GAIA)
        self.assertEqual(result.competitor_hits, ["initech"])
        self.assertTrue(any("still present" in w for w in result.warnings))
        first = result.path.read_text().splitlines()[0]
        self.assertTrue(first.startswith("> **WARNING: competitor names found"))

    def test_retry_note_sent_on_second_call(self):
        sent = []

        class Fake:
            def converse(self, **kw):
                sent.append(kw["messages"][0]["content"][0]["text"])
                return reply("Acme Search" if len(sent) == 1 else "clean")

        s.summarize_meeting(TRANSCRIPT, GAIA, self.out, lambda r, c: Fake(),
                            env_path=self.env, competitors_path=self.competitors)
        self.assertNotIn(s.COMPETITOR_RETRY_NOTE, sent[0])
        self.assertIn(s.COMPETITOR_RETRY_NOTE, sent[1])

    def test_general_template_and_empty_list_skip_scan(self):
        self.stub.add_response("converse", reply("Acme Search mentioned."), expected_params())
        self.assertEqual(self.run_summary(GENERAL).competitor_hits, [])
        empty = Path(self._tmp.name) / "empty.txt"
        empty.write_text("# nothing yet\n")
        self.stub.add_response("converse", reply("Acme Search mentioned."), expected_params())
        result = s.summarize_meeting(TRANSCRIPT, GAIA, self.out, self.factory,
                                     env_path=self.env, competitors_path=empty)
        self.assertEqual(result.usage.calls, 1)
        self.stub.assert_no_pending_responses()


if __name__ == "__main__":
    unittest.main()
