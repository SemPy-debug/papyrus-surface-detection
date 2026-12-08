"""Geometry and ignore-policy checks for the official Linux scorer."""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from scrollsurf.evaluate import METRIC_DIR, evaluate, score_or_resume, score_volume


def score_fixtures():
    truth = np.zeros((40, 40, 40), dtype=np.uint8)
    # Keep the modified structures in one topology tile and away from image boundaries.
    truth[5, 3:17, 3:17] = 1
    truth[12, 3:17, 3:17] = 1
    gap = truth.copy()
    gap[5, 8:11, 3:17] = 0
    bridge = truth.copy()
    bridge[6:12, 8, 8] = 1
    gt_ignore = truth.copy()
    gt_ignore[25:28, 25:28, 25:28] = 2
    pred_ignore = truth.copy()
    pred_ignore[25:28, 25:28, 25:28] = 1
    return {
        "identical": score_volume(truth, truth),
        "gap": score_volume(gap, truth),
        "bridge": score_volume(bridge, truth),
        "ignored": score_volume(pred_ignore, gt_ignore),
    }


@unittest.skipUnless(importlib.util.find_spec("topometrics"), "requires the dedicated Linux v15 scorer")
class TestOfficialScorer(unittest.TestCase):
    def test_only_topology_is_tiled(self):
        from topometrics import leaderboard

        truth = np.zeros((21, 23, 25), dtype=np.uint8)
        truth[2, 3:18, 4:20] = 1
        with (
            mock.patch.object(leaderboard.TopoScore, "compute", wraps=leaderboard.TopoScore.compute) as topo,
            mock.patch.object(leaderboard.sd, "compute_surface_distances",
                              wraps=leaderboard.sd.compute_surface_distances) as surface,
            mock.patch.object(leaderboard, "compute_voi_metrics", wraps=leaderboard.compute_voi_metrics) as voi,
        ):
            result = score_volume(truth, truth)
        self.assertEqual(result["composite"], 1.0)
        tile_shapes = [call.kwargs["predictions"].shape for call in topo.call_args_list]
        self.assertCountEqual(tile_shapes, [(z, y, x) for z in (10, 11) for y in (11, 12) for x in (12, 13)])
        surface.assert_called_once()
        self.assertEqual(surface.call_args.args[0].shape, truth.shape)
        voi.assert_called_once()
        self.assertEqual(voi.call_args.kwargs["predictions"].shape, truth.shape)

    def test_geometry_and_ignore(self):
        metrics = score_fixtures()
        perfect = metrics["identical"]
        self.assertAlmostEqual(perfect["composite"], 1.0)
        self.assertEqual(metrics["ignored"], perfect)
        for case in ("gap", "bridge"):
            self.assertLess(metrics[case]["composite"], perfect["composite"])
            self.assertLess(metrics[case]["voi_score"], perfect["voi_score"])
            self.assertLess(metrics[case]["toposcore"], perfect["toposcore"])

    def test_invalid_inputs(self):
        truth = np.zeros((5, 5, 5), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "shape"):
            score_volume(truth[:, 1:], truth)
        with self.assertRaisesRegex(ValueError, "dtype"):
            score_volume(truth.astype(np.int32), truth)
        with self.assertRaisesRegex(ValueError, "binary"):
            score_volume(truth + 2, truth)
        with self.assertRaisesRegex(ValueError, "0 for background"):
            score_volume(truth, truth + 3)

    def test_resumes_only_identical_case_and_settings(self):
        from PIL import Image

        def write_mask(path, z):
            mask = np.zeros((12, 12, 12), dtype=np.uint8)
            mask[z, 2:8, 2:8] = 1
            pages = [Image.fromarray(image) for image in mask]
            pages[0].save(path, save_all=True, append_images=pages[1:])

        with tempfile.TemporaryDirectory(dir=METRIC_DIR / "tmp") as temporary:
            work = Path(temporary)
            gt, pr = work / "label.tif", work / "pred.tif"
            write_mask(gt, 3)
            write_mask(pr, 3)
            first = score_or_resume(gt, pr, {"version": 15}, work / "scores")
            with mock.patch("scrollsurf.evaluate.score_volume", side_effect=AssertionError("unexpected rescore")):
                cached = score_or_resume(gt, pr, {"version": 15}, work / "scores")
            self.assertTrue(cached["cache_hit"])
            self.assertEqual(cached["receipt_key"], first["receipt_key"])
            fresh = score_or_resume(gt, pr, {"version": 15}, work / "scores", force=True)
            self.assertFalse(fresh["cache_hit"])
            self.assertEqual(fresh["receipt_key"], first["receipt_key"])
            receipt = work / "scores" / f"{first['receipt_key']}.json"
            damaged = json.loads(receipt.read_text(encoding="utf-8"))
            damaged["scores"]["composite"] = 0.0
            receipt.write_text(json.dumps(damaged), encoding="utf-8")
            repaired = score_or_resume(gt, pr, {"version": 15}, work / "scores")
            self.assertFalse(repaired["cache_hit"])
            self.assertAlmostEqual(repaired["composite"], 1.0)
            write_mask(pr, 4)
            changed = score_or_resume(gt, pr, {"version": 15}, work / "scores")
            self.assertNotEqual(changed["receipt_key"], first["receipt_key"])
            write_mask(gt, 4)
            label_changed = score_or_resume(gt, pr, {"version": 15}, work / "scores")
            self.assertNotEqual(label_changed["receipt_key"], changed["receipt_key"])
            config_changed = score_or_resume(gt, pr, {"version": 15, "test": True}, work / "scores")
            self.assertNotEqual(config_changed["receipt_key"], label_changed["receipt_key"])

    def test_batch_failure_preserves_summary_and_resumes(self):
        from PIL import Image
        with tempfile.TemporaryDirectory(dir=METRIC_DIR / "tmp") as temporary:
            work = Path(temporary)
            predictions = work / "pred"
            predictions.mkdir()
            volume = work / "label.tif"
            images = [Image.fromarray(np.eye(10, dtype=np.uint8)) for _ in range(10)]
            images[0].save(volume, save_all=True, append_images=images[1:])
            (predictions / "first.tif").write_bytes(volume.read_bytes())
            manifest = work / "manifest.csv"
            manifest.write_text("id,scroll_id,split,image,label\nfirst,a,val,label.tif,label.tif\n"
                                "second,b,val,label.tif,label.tif\n", encoding="utf-8")
            output = work / "summary.json"
            output.write_text('{"previous_summary": true}', encoding="utf-8")
            args = Namespace(manifest=manifest, predictions=predictions, output=output, split="val", no_cache=False)
            def isolated(label, prediction, settings, _cache, force):
                return score_or_resume(label, prediction, settings, work / "case-cache", force)
            with mock.patch("scrollsurf.evaluate.score_or_resume", side_effect=isolated):
                with self.assertRaises(FileNotFoundError):
                    evaluate(args)
                self.assertEqual(json.loads(output.read_text()), {"previous_summary": True})
                self.assertEqual(len(list((work / "case-cache").glob("*.json"))), 1)
                # The second case is a different prediction, so only the first is reusable.
                images[0] = Image.fromarray(np.zeros((10, 10), dtype=np.uint8))
                images[0].save(predictions / "second.tif", save_all=True, append_images=images[1:])
                evaluate(args)
                result = json.loads(output.read_text())
                self.assertEqual([case["cache_hit"] for case in result["per_volume"]], [True, False])
                self.assertEqual(result["number_of_volumes"], 2)


if __name__ == "__main__":
    unittest.main()
