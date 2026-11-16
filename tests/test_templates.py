import tempfile
import unittest
from pathlib import Path

from app import config
from app.templates import humanise, parse_front_matter, scan_templates


class FrontMatterTests(unittest.TestCase):
    def test_parses_flat_fields(self):
        fields, body = parse_front_matter(
            "---\nname: General Meeting\norder: 10\ndescription: 'x: y'\n---\nBody\n"
        )
        self.assertEqual(fields["name"], "General Meeting")
        self.assertEqual(fields["order"], "10")
        self.assertEqual(fields["description"], "x: y")
        self.assertEqual(body.strip(), "Body")

    def test_no_front_matter(self):
        fields, body = parse_front_matter("Just text\n---\n")
        self.assertEqual(fields, {})
        self.assertEqual(body, "Just text\n---\n")

    def test_unclosed_raises(self):
        with self.assertRaises(ValueError):
            parse_front_matter("---\nname: x\nbody")

    def test_humanise(self):
        self.assertEqual(humanise("cohesity-gaia-discovery"), "Cohesity Gaia Discovery")
        self.assertEqual(humanise("one_on_one"), "One On One")
        self.assertEqual(humanise("QBR-review"), "QBR Review")


class ScanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name, text):
        (self.dir / name).write_text(text, encoding="utf-8")

    def test_scan_names_order_and_ignores(self):
        self.write("b-second.md", "---\nname: Bravo\norder: 20\n---\nx")
        self.write("a-first.md", "---\nname: Alpha\norder: 10\n---\nx")
        self.write("plain-file.md", "no front matter")
        self.write("_hidden.md", "---\nname: Hidden\n---\n")
        self.write(".dot.md", "x")
        self.write("notes.txt", "x")
        self.write("_competitors.txt", "x")
        names = [t.name for t in scan_templates(self.dir)]
        self.assertEqual(names, ["Alpha", "Bravo", "Plain File"])

    def test_empty_name_falls_back(self):
        self.write("weekly-sync.md", "---\nname:\n---\nx")
        [t] = scan_templates(self.dir)
        self.assertEqual(t.name, "Weekly Sync")

    def test_broken_file_is_invalid_not_raised(self):
        self.write("broken.md", "---\nname: Broken\nno closing")
        (self.dir / "binary.md").write_bytes(b"\xff\xfe\x00bad")
        templates = scan_templates(self.dir)
        self.assertEqual(len(templates), 2)
        self.assertTrue(all(not t.valid for t in templates))

    def test_missing_dir(self):
        self.assertEqual(scan_templates(self.dir / "nope"), [])

    def test_shipped_templates(self):
        names = [t.name for t in scan_templates(config.TEMPLATES_DIR)]
        self.assertEqual(names, ["General Meeting", "Cohesity Gaia Discovery"])


if __name__ == "__main__":
    unittest.main()
