"""Offline checks for the data contract and independently callable stages."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from stimulus_brain import decode, simulate
from stimulus_brain._decoder import cortical_map
from stimulus_brain._encoder import TRIBE_REPO, VIDEO_REPO, TribeEncoder
from stimulus_brain._responses import PROTOCOL, load_stimuli


class EncoderTests(unittest.TestCase):
    def test_indexed_cuda_device_uses_upstream_device_type(self):
        selected_device = SimpleNamespace(type="cuda", index=1)
        torch = SimpleNamespace(
            device=Mock(return_value=selected_device),
            cuda=SimpleNamespace(is_available=lambda: True),
        )
        data = SimpleNamespace(
            video_feature=SimpleNamespace(
                image=SimpleNamespace(token_aggregation="mean"), frequency=2.0, clip_duration=4.0,
            ),
            neuro=SimpleNamespace(offset=5.0, projection=SimpleNamespace(mesh="fsaverage5")),
            TR=1.0,
        )
        from_pretrained = Mock(return_value=SimpleNamespace(data=data))
        upstream = SimpleNamespace(TribeModel=SimpleNamespace(from_pretrained=from_pretrained))
        with (patch.dict(sys.modules, {"torch": torch, "tribev2": upstream}),
              patch("stimulus_brain._encoder._check_install"),
              patch("stimulus_brain._encoder._model_assets", return_value={TRIBE_REPO: "brain", VIDEO_REPO: "video"})):
            encoder = TribeEncoder("cuda:1", cpu_threads=2, hub_cache=None, feature_cache=None)

        torch.device.assert_called_once_with("cuda:1")
        self.assertIs(encoder.device, selected_device)
        arguments = from_pretrained.call_args.kwargs
        self.assertEqual(arguments["device"], "cuda:1")
        self.assertEqual(arguments["config_update"]["data.video_feature.image.device"], "cuda")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        self.root = Path(temporary)
        self.manifest = self.root / "stimuli.csv"
        self.responses = self.root / "responses"
        self.a = self.root / "a.png"
        self.b = self.root / "b.png"
        self.a.write_bytes(b"a")
        self.b.write_bytes(b"b")

    def stimuli(self, rows):
        self.manifest.write_text("stimulus_id,modality,media_path,start_seconds,stop_seconds\n" + rows,
                                 encoding="utf-8")

    def test_manifest_errors_identify_rows(self):
        cases = (
            ("wrong,image,absent.png,,\n", "row 2.*wrong.*does not exist"),
            ("a,image,a.png,,\na,image,b.png,,\n", "row 3.*duplicate"),
            ("a,video,a.png,,\n", "row 2.*unsupported modality"),
            ("a,image,a.png,0,1\n", "row 2.*intervals require timed media"),
        )
        for rows, message in cases:
            with self.subTest(rows=rows):
                self.stimuli(rows)
                with self.assertRaisesRegex(ValueError, message):
                    load_stimuli(self.manifest)

    def test_resume_reuses_valid_arrays_and_repairs_corruption(self):
        self.stimuli("id/a,image,a.png,,\nb,image,b.png,,\n")
        identity = {"protocol": PROTOCOL, "device": "cpu"}
        signal = np.zeros((3, 20484), dtype=np.float32)
        with (patch("stimulus_brain._responses.encoder_identity", return_value=identity),
              patch("stimulus_brain._responses.prepare_image", return_value={}),
              patch("stimulus_brain._responses.TribeEncoder") as encoder):
            encoder.return_value.predict.side_effect = [(signal, np.arange(3)), ValueError("failed")]
            with self.assertRaisesRegex(ValueError, "row 3.*failed"):
                simulate(self.manifest, output_dir=self.responses)
            saved = self.responses / "responses.json"
            partial = json.loads(saved.read_text())
            self.assertEqual(list(partial["responses"]), ["id/a"])
            self.assertEqual(partial["status"], "running")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                decode(saved, output_dir=self.root / "terms")

            encoder.return_value.predict.side_effect = None
            encoder.return_value.predict.return_value = (signal, np.arange(3))
            self.assertEqual(simulate(self.manifest, output_dir=self.responses), saved)
            self.assertEqual(encoder.return_value.predict.call_count, 3)

            (self.responses / partial["responses"]["id/a"]["file"]).write_bytes(b"damaged")
            simulate(self.manifest, output_dir=self.responses)
            self.assertEqual(encoder.return_value.predict.call_count, 4)
            self.a.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "identity differs"):
                simulate(self.manifest, output_dir=self.responses)

    def test_decode_checks_declared_geometry_and_timing(self):
        self.stimuli("a,image,a.png,,\n")
        signal = np.zeros((3, 20484), dtype=np.float32)
        with (patch("stimulus_brain._responses.encoder_identity", return_value={"protocol": PROTOCOL, "device": "cpu"}),
              patch("stimulus_brain._responses.prepare_image", return_value={}),
              patch("stimulus_brain._responses.TribeEncoder") as encoder):
            encoder.return_value.predict.return_value = (signal, np.arange(3))
            saved = simulate(self.manifest, output_dir=self.responses)
        run = json.loads(saved.read_text())
        run["surface"]["hemisphere_order"] = ["R", "L"]
        saved.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "Incompatible response surface"):
            decode(saved, output_dir=self.root / "terms")
        run["surface"]["hemisphere_order"] = ["L", "R"]
        run["encoding"]["protocol"]["inference_timestamp_shift_seconds"] = 5
        saved.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "timing metadata"):
            decode(saved, output_dir=self.root / "terms")

    def test_map_excludes_medial_wall_and_applies_window_once(self):
        signal = np.array([[0, 100, 2, 4], [9, 9, 9, 9], [8, 8, 8, 8]])
        mask = np.array([True, False, True, True])
        times = np.arange(3.0)
        np.testing.assert_allclose(cortical_map(signal, times, mask), [0, 0, np.sqrt(1.5)])
        with self.assertRaisesRegex(ValueError, r"\[0, 1\)"):
            cortical_map(signal, times + 5, mask)

    def test_rankings_follow_signals_without_media_or_answer_key(self):
        self.stimuli("a,image,a.png,,\nb,image,b.png,,\n")
        signal = np.zeros((3, 20484), dtype=np.float32)
        with (patch("stimulus_brain._responses.encoder_identity", return_value={"protocol": PROTOCOL, "device": "cpu"}),
              patch("stimulus_brain._responses.prepare_image", return_value={}),
              patch("stimulus_brain._responses.TribeEncoder") as encoder):
            encoder.return_value.predict.side_effect = [(signal, np.arange(3)), (signal + 1, np.arange(3))]
            saved = simulate(self.manifest, output_dir=self.responses)
        for path in (self.a, self.b, self.manifest):
            path.unlink()
        with (patch("stimulus_brain._decoder.GCLDATerms") as decoder,
              patch("stimulus_brain._decoder.decoder_assets", return_value={})):
            scorer = decoder.return_value
            scorer.vocabulary = np.array(["one", "zero"])
            scorer.scores.side_effect = lambda signal, _: np.array([signal[0, 0], 1 - signal[0, 0]])
            try:
                result = decode(saved, output_dir=self.root / "terms", top_k=1)
            except ValueError as exc:
                if "Install stimulus-brain[decode]" in str(exc):
                    self.skipTest("decoder extra is required")
                raise
            with result.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([(row["stimulus_id"], row["term"]) for row in rows],
                             [("a", "zero"), ("b", "one")])
            self.assertEqual(decode(saved, output_dir=self.root / "terms", top_k=1), result)
            self.assertEqual(scorer.scores.call_count, 2)


if __name__ == "__main__":
    unittest.main()
