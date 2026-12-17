import argparse
import csv
from pathlib import Path
import unittest
import numpy as np

from normal_options import parse_modes
from orientation import SceneOrientation


class NormalReleaseTests(unittest.TestCase):
    def test_default_and_old_modes(self):
        for flag, expected in [(None, (True, True, True)),
                               ("--legacy", (False, False, False)),
                               ("--enhanced", (True, False, False)),
                               ("--direct-normals", (True, True, False)),
                               ("--multiscale-normals", (True, True, True)),
                               ("--baseline", (True, False, False))]:
            parser = argparse.ArgumentParser()
            parser.add_argument("--baseline", action="store_true")
            a = parse_modes(parser, [flag] if flag else [])
            self.assertEqual((a.enhanced, a.direct_normals, a.multiscale_normals), expected)

    def test_scores_and_reference_split(self):
        folder = Path(__file__).resolve().parent / "results"
        data = folder / "normals143"
        manifest = folder / "geometry143/manifest.csv"
        refs = SceneOrientation(data / "calibration.csv", manifest)
        self.assertEqual(len(refs.refs), 41)
        self.assertTrue(all(len(v) == 8 for v in refs.refs.values()))
        self.assertEqual(set(refs.refs), {(s, c) for s, c, _ in refs.targets})

        def read(path):
            with path.open(encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f))

        rows = read(data / "scores.csv")
        self.assertEqual([r["id"] for r in rows], [r["sample_id"] for r in read(manifest)])
        self.assertEqual(len(rows), 143)
        valid = [r for r in rows if int(r["count"]) > 0]
        self.assertEqual(len(valid), 142)
        for entry in read(data / "summary.csv"):
            method = entry["method"]
            values = np.array([float(r[method]) for r in valid])
            self.assertAlmostEqual(np.mean(values), float(entry["mean"]), places=5)
            self.assertAlmostEqual(np.max(values), float(entry["worst"]), places=5)
            for t in (30, 90):
                self.assertEqual(int(entry[f"over{t}"]), int((values > t).sum()))
        for scene in read(data / "scenes.csv"):
            for method in ("blend", "cal_blend"):
                subset = [float(r[method]) for r in valid if r["scene"] == scene["scene"]]
                self.assertAlmostEqual(np.mean(subset), float(scene[method]), places=5)
