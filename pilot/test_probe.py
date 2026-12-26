import base64
import contextlib
import io
import json
import math
import unittest
from unittest.mock import patch
from urllib.error import URLError

from audit import margin
import probe


class ProbeTests(unittest.TestCase):
    def test_quiz(self):
        for probs in ((.45, .5, .05), (.45, .05, .5)):
            self.assertAlmostEqual(margin(*map(math.log, probs)), math.log(9/11))

    def test_toy_control_and_swap(self):
        with contextlib.redirect_stdout(io.StringIO()):
            data = probe.run("toy")
        self.assertAlmostEqual(data["adjusted"], math.log(36))
        self.assertEqual(data["color_drop"]["control"], 0)
        self.assertEqual(data["color_drop"]["target"], data["color_drop"]["swap"])
        self.assertCountEqual(probe.SCENE, probe.CASES["swap"])

    @patch("probe.request.urlopen")
    def test_ollama_output_is_only_text(self, mock):
        mock.side_effect = [io.BytesIO(b'{"message":{"content":"yes."}}') for _ in range(4)]
        with contextlib.redirect_stdout(io.StringIO()):
            report = probe.run("ollama")
        self.assertNotIn("adjusted", report)
        self.assertEqual(mock.call_count, 4)
        for call, (name, scene) in zip(mock.call_args_list, probe.CASES.items()):
            req = call.args[0]
            self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/chat")
            message = json.loads(req.data)["messages"][0]
            self.assertEqual(message["content"], probe.PROMPT)
            self.assertEqual(base64.b64decode(message["images"][0]), probe.png(scene))
            row = report["cases"][name]
            self.assertNotIn("margin", row)
            self.assertEqual(row["raw_answer"], "yes.")

    @patch("probe.request.urlopen", side_effect=URLError("offline"))
    def test_missing_server(self, mock):
        with self.assertRaisesRegex(SystemExit, "11434"):
            probe.ollama(b"")
