import json
import os
import tempfile
import unittest
from unittest.mock import patch

import digest_state


class DigestStateTests(unittest.TestCase):
    def test_missing_state_starts_empty_and_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            path=os.path.join(directory,"llm_state.json")
            state=digest_state.load_state(path)
            self.assertEqual(state,{"version":1,"entries":{}})
            state["entries"]["abc"]={
                "canonical_link":"https://example.com/a","fingerprint":"f",
                "input":{"title":"A"},"decision":{},"story":{"title":"A"},
                "status":"pending_delivery","created_at":"2026-12-30T00:00:00+00:00",
                "updated_at":"2026-12-30T00:00:00+00:00",
            }
            digest_state.save_state(path,state)
            self.assertEqual(digest_state.load_state(path),state)

    def test_corrupt_or_unsupported_state_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path=os.path.join(directory,"state.json")
            with open(path,"w",encoding="utf-8") as f:f.write("{broken")
            with self.assertRaises(RuntimeError):digest_state.load_state(path)
            with open(path,"w",encoding="utf-8") as f:json.dump({"version":2,"entries":{}},f)
            with self.assertRaises(RuntimeError):digest_state.load_state(path)

    def test_atomic_replace_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path=os.path.join(directory,"state.json")
            with open(path,"w",encoding="utf-8") as f:f.write('{"old":true}')
            with patch.object(digest_state.os,"replace",side_effect=OSError("simulated replace failure")):
                with self.assertRaises(OSError):
                    digest_state.atomic_write_json(path,{"new":True})
            with open(path,"r",encoding="utf-8") as f:self.assertEqual(json.load(f),{"old":True})
            self.assertEqual([name for name in os.listdir(directory) if name.endswith(".tmp")],[])


if __name__ == "__main__":
    unittest.main()
