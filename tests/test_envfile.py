import os
import tempfile
import unittest
from pathlib import Path

from app.envfile import apply_env, check_permissions, load_env_file, parse_env


class ParseTests(unittest.TestCase):
    def test_formats(self):
        text = "\n".join([
            "# a comment",
            "",
            "PLAIN=value",
            "export EXPORTED=yes",
            'DQ="quoted # not a comment"',
            "SQ='single \\n literal'",
            'ESC="a\\"b\\\\c"',
            "TRAIL=value   # trailing comment",
            "HASHVAL=abc#def",
            "  SPACED  =  padded  ",
            "EMPTY=",
            "EQUALS=a=b=c",
        ])
        v = parse_env(text)
        self.assertEqual(v["PLAIN"], "value")
        self.assertEqual(v["EXPORTED"], "yes")
        self.assertEqual(v["DQ"], "quoted # not a comment")
        self.assertEqual(v["SQ"], "single \\n literal")
        self.assertEqual(v["ESC"], 'a"b\\c')
        self.assertEqual(v["TRAIL"], "value")
        self.assertEqual(v["HASHVAL"], "abc#def")
        self.assertEqual(v["SPACED"], "padded")
        self.assertEqual(v["EMPTY"], "")
        self.assertEqual(v["EQUALS"], "a=b=c")

    def test_bad_lines_skipped_without_values_in_log(self):
        with self.assertLogs("app.envfile", "WARNING") as cm:
            v = parse_env("no equals here\n1BAD=x\nOPEN=\"unclosed secretvalue\nOK=1")
        self.assertEqual(v, {"OK": "1"})
        self.assertNotIn("secretvalue", "\n".join(cm.output))

    def test_later_assignment_wins(self):
        self.assertEqual(parse_env("A=1\nA=2")["A"], "2")


class FileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "bedrock.env"

    def tearDown(self):
        self._tmp.cleanup()

    def test_missing_file_is_empty(self):
        self.assertEqual(load_env_file(self.path), {})

    def test_loose_permissions_warn_but_load(self):
        self.path.write_text("A=1\n")
        os.chmod(self.path, 0o644)
        self.assertIsNotNone(check_permissions(self.path))
        with self.assertLogs("app.envfile", "WARNING") as cm:
            self.assertEqual(load_env_file(self.path), {"A": "1"})
        self.assertIn("chmod 600", "\n".join(cm.output))

    def test_600_is_quiet(self):
        self.path.write_text("A=1\n")
        os.chmod(self.path, 0o600)
        self.assertIsNone(check_permissions(self.path))

    def test_apply_overrides_and_empty_unsets(self):
        env = {"A": "old", "B": "keep", "C": "drop"}
        apply_env({"A": "new", "C": ""}, env)
        self.assertEqual(env, {"A": "new", "B": "keep"})


if __name__ == "__main__":
    unittest.main()
