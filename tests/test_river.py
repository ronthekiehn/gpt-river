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

    def test_full_batch_survives(self):
        self.model.return_value = "water " * 13 + "downstream."
        batch = self.client.post("/advance", json={}).json
        self.assertEqual(batch["new_text"], " " + self.model.return_value)
        self.assertTrue(self.client.get("/text").json["text"].endswith(batch["new_text"]))

    def test_page_read_does_not_generate(self):
        self.assertIn(b"https://ronkiehn.dev", self.client.get("/").data)
        self.assertEqual(self.client.get("/text").json["sequence"], 0)
        self.model.assert_not_called()
        self.commit.assert_not_called()

    def test_contribution_cors(self):
        for origin, allowed in (
            ("https://gptriver.ronkiehn.dev", True),
            ("https://ronthekiehn.github.io", True),
            ("https://other.test", False),
            ("https://gptriver.ronkiehn.dev.other.test", False),
            ("null", False),
        ):
            with self.subTest(origin=origin):
                headers = {"Origin": origin}
                before = self.commit.call_count
                preflight = self.client.options("/contribute", headers={
                    **headers,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                })
                self.assertEqual(self.commit.call_count, before)
                post = self.client.post("/contribute", json={"word": "pebble"}, headers=headers)
                for response in (preflight, post):
                    self.assertEqual(response.status_code, 200 if allowed else 403)
                    self.assertEqual(response.headers.get("Access-Control-Allow-Origin"),
                                     origin if allowed else None)
                    self.assertIn("Origin", response.vary)
                if allowed:
                    self.assertIn("POST", preflight.headers["Access-Control-Allow-Methods"])
                    self.assertEqual(preflight.headers["Access-Control-Allow-Headers"], "Content-Type")
                    self.assertTrue(post.json["success"])
                    self.now += 4
                self.assertEqual(self.commit.call_count, before + int(allowed))
        self.model.assert_not_called()

    def test_same_origin_still_works_without_cors(self):
        response = self.client.post("/contribute", json={"word": "pebble"},
                                    headers={"Origin": "http://localhost"})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)
        self.model.assert_not_called()

    def test_read_only_snapshot_refreshes_and_never_generates(self):
        refresh = Mock()
        reader = create_app(self.path, read_only=True, reload_state=refresh).test_client()
        origin = {"Origin": "https://gptriver.ronkiehn.dev"}
        empty = reader.get("/text", headers=origin)
        self.assertEqual(empty.json["sequence"], 0)
        self.assertEqual(empty.headers["Access-Control-Allow-Origin"], origin["Origin"])
        self.assertEqual(reader.post("/advance", json={}).status_code, 404)
        self.assertEqual(reader.post("/contribute", json={"word": "test"}).status_code, 404)
        self.assertEqual(reader.get("/text", headers={"Origin": "https://other.test"}).status_code, 403)
        new = self.client.post("/advance", json={}).json
        self.assertEqual(reader.get("/text", headers=origin).json, new)
        self.assertEqual(refresh.call_count, 2)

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
