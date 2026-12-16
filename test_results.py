from pathlib import Path
import csv
import unittest

import numpy as np


class PublishedResultsTest(unittest.TestCase):
    def test_geometry143(self):
        folder = Path(__file__).resolve().parent / "results" / "geometry143"

        def read(name):
            with (folder / name).open(encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f))

        frames = read("per_frame.csv")
        manifest = read("manifest.csv")
        self.assertEqual(len(frames), 143)
        self.assertEqual(len({r["id"] for r in frames}), 143)
        self.assertEqual([r["id"] for r in frames], [r["sample_id"] for r in manifest])
        self.assertTrue(all(r["split"] == "test" for r in manifest))
        groups = {}
        for r in frames:
            groups.setdefault(r["scene"], []).append(r)
        scenes = read("scenes.csv")
        self.assertEqual(len(groups), 41)
        self.assertEqual({r["scene"] for r in scenes}, set(groups))

        def average(rows, key):
            return np.mean([float(r[key]) for r in rows if r[key]])

        for scene in scenes:
            for key in scene.keys() - {"scene"}:
                self.assertAlmostEqual(float(scene[key]), average(groups[scene["scene"]], key))

        dev = [r for r in frames if r["group"] == "dev"]
        extra = [r for r in frames if r["group"] == "new"]
        subsets = {"dev59": dev, "new84": extra, "all143": frames,
                   "near47": [r for r in extra if float(r["far"]) == 0],
                   "far37": [r for r in extra if float(r["far"]) > 0]}
        self.assertEqual(len([r for r in frames if r["old"] and r["new"]]), 142)
        for summary in read("summary.csv"):
            rows = subsets[summary["subset"]]
            eligible = [r for r in rows if r["old"] and r["new"]]
            self.assertEqual(len(rows), float(summary["frames"]))
            self.assertEqual(len(eligible), float(summary["normals"]))
            for key in scenes[0].keys() - {"scene"}:
                self.assertAlmostEqual(average(rows, key), float(summary[key]))
            for field, records, suffix in [("wins", eligible, ""), ("depth_wins", rows, "_rmse")]:
                wins = sum(float(r["old"+suffix]) > float(r["new"+suffix]) for r in records)
                self.assertEqual(wins, float(summary[field]))
            gains = {}
            for r in eligible:
                gains.setdefault(r["scene"], []).append(float(r["old"]) - float(r["new"]))
            self.assertEqual(sum(sum(g) > 0 for g in gains.values()), float(summary["scene_wins"]))
