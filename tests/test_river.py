import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app import create_app


class RiverTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "river.json"
        self.now = 1_800_000_000
        self.model = Mock(return_value="A quiet stream.")
        self.commit = Mock()
        self.client = self.worker()

    def worker(self):
        return create_app(self.path, self.model, self.commit, lambda: self.now).test_client()

    def test_page_read_and_preflight_do_not_generate(self):
        origin = {"Origin": "https://ronthekiehn.github.io"}
        self.assertIn(b"https://ronkiehn.dev", self.client.get("/").data)
        response = self.client.options("/advance", headers=origin)
        self.assertEqual(response.headers["Access-Control-Allow-Origin"], origin["Origin"])
        self.assertEqual(self.client.get("/text", headers=origin).json["sequence"], 0)
        self.assertEqual(self.client.post("/advance", json={}, headers={
            "Origin": "https://other.test"
        }).status_code, 403)
        self.model.assert_not_called()
        self.commit.assert_not_called()

    def test_pending_words_and_sequence_survive_worker_replacement(self):
        self.assertEqual(self.client.post("/contribute", json={"word": "pebble"}).status_code, 200)
        self.assertEqual(self.client.post("/contribute", json={"word": "new"}).status_code, 429)
        self.model.assert_not_called()
        self.client = self.worker()
        first = self.client.post("/advance", json={}).json
        self.assertEqual(first["sequence"], 1)
        self.assertIn("[[pebble]]", first["new_text"])
        self.assertEqual(self.commit.call_count, 3)
        self.client = self.worker()
        self.assertEqual(self.client.get("/text").json, first)
        self.assertEqual(self.client.post("/advance", json={}).json, first)
        self.now += 6
        self.assertEqual(self.client.post("/advance", json={}).json["sequence"], 2)
        self.assertIn("pebble", self.model.call_args.args[0])
        self.assertNotIn("[[", self.model.call_args.args[0])

    def test_failed_attempt_counts_and_keeps_word(self):
        self.client.post("/contribute", json={"word": "bank"})
        self.model.side_effect = RuntimeError("test failure")
        with patch("app.DAILY_LIMIT", 1):
            self.assertEqual(self.client.post("/advance", json={}).status_code, 503)
            self.now += 6
            self.assertEqual(self.worker().post("/advance", json={}).status_code, 429)
        self.model.side_effect = None
        self.model.return_value = ""
        self.assertIn("[[bank]]", self.worker().post("/advance", json={}).json["new_text"])

    def test_malformed_words_and_oversize_body(self):
        for value in (None, 42, "", "two words", "[[tag]]", "x" * 16):
            self.assertEqual(self.client.post("/contribute", json={"word": value}).status_code, 400)
        self.assertEqual(self.client.post("/contribute", json={"word": "x" * 3000}).status_code, 413)
        self.model.assert_not_called()
