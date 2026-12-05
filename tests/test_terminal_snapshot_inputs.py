"""Snapshot replay accepts measured prefixes only from the matching trace."""

import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis/pilot"))
from terminal_replay import attach_snapshots, attach_adaptive_snapshots


class SnapshotInputTests(unittest.TestCase):
    def setUp(self):
        self.source = {"trace_sha256": "a" * 64}
        self.data = {"mode": "values", "calls": [{
            "verifier": False, "source_event_id": 28, "prefix_id": "prefix",
            "trajectory": "a", "task_id": "task:root", "path": [json.dumps({"command": "echo x"})],
            "state_mutating": True, "value": "x", "snapshot": None,
        }]}
        self.bundle = {
            "trace": dict(self.source), "tasks": {},
            "attempts": {"a": [{"event": 28, "trajectory": "a", "task_id": "task",
                                 "path": ["prefix"], "command": "echo x"}]},
            "profiles": {"28": {"snapshot_bytes": 100, "snapshot_create_us": 5,
                                 "snapshot_restore_us": 7, "continuation_verified": True}},
        }

    def attach(self, bundle):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "measurements.json"
            path.write_text(json.dumps(bundle))
            attach_snapshots(self.data, self.source, path)

    def test_matching_measurement_enables_snapshots_and_retains_costs(self):
        self.attach(self.bundle)
        self.assertEqual(self.data["mode"], "snapshots")
        self.assertEqual(self.data["calls"][0]["snapshot"]["snapshot_bytes"], 100)
        self.assertEqual(self.source["snapshot_offers"], 1)

    def test_wrong_trace_and_wrong_prefix_are_rejected(self):
        wrong = copy.deepcopy(self.bundle)
        wrong["trace"]["trace_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "different source trace"):
            self.attach(wrong)
        wrong = copy.deepcopy(self.bundle)
        wrong["attempts"]["a"][0]["path"] = ["other-prefix"]
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.attach(wrong)

    def test_unchecked_restore_is_rejected(self):
        self.bundle["profiles"]["28"]["continuation_verified"] = False
        with self.assertRaisesRegex(ValueError, "No verified"):
            self.attach(self.bundle)

    def test_adaptive_profiles_are_candidates_not_fixed_donor_positions(self):
        self.source["limitations"] = []
        extra = copy.deepcopy(self.data["calls"][0])
        extra.update(task_id="unmeasured:root", source_event_id=99)
        failed = copy.deepcopy(extra)
        failed.update(value=None, source_event_id=100)
        self.data["calls"] += [extra, failed]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(json.dumps({"image_metadata":{
                "task":{"Size":200}, "unmeasured":{"Size":400}}}))
            path = root / "calibration.json"
            path.write_text(json.dumps(self.bundle))
            attach_adaptive_snapshots(self.data, self.source, root, path, 2., 3.)
        self.assertEqual(self.data["snapshot_policy"]["cost_multiplier"], 2.)
        self.assertEqual(self.data["calls"][0]["snapshot"]["snapshot_bytes"], 254)
        self.assertEqual(self.data["calls"][1]["snapshot"]["snapshot_bytes"], 454)
        self.assertEqual(self.data["calls"][1]["snapshot"]["snapshot_create_us"], 30)
        self.assertIsNone(self.data["calls"][2]["snapshot"])
        self.assertEqual(self.source["snapshot_model_kind"], "adaptive_estimate")

    def test_adaptive_calibration_rejects_wrong_trace(self):
        self.bundle["trace"]["trace_sha256"] = "b" * 64
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "calibration.json"
            path.write_text(json.dumps(self.bundle))
            with self.assertRaisesRegex(ValueError, "different source trace"):
                attach_adaptive_snapshots(self.data, self.source, Path(temporary), path)


if __name__ == "__main__":
    unittest.main()
