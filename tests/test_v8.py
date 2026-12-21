"""Offline V8 checks. Run with python -m unittest discover -s tests -v."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy.io import savemat
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from download_data import DATASETS, ensure_data
from forward_model import forward_from_crop_and_shift
from run_platform import main as launch
from v8_common import RunRecord, check_archive, load_input, require_fresh, sha256


class V8Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.npz = self.tmp / "tiny.npz"
        self.crop = np.array([[0, 0], [1, 1]])
        self.arrays = dict(
            measured_intensity=np.ones((2, 2, 2)),
            scan_positions=self.crop.astype(float),
            crop_positions=self.crop,
            probe_pos_shifts=np.zeros((2, 2)),
            metadata_json=json.dumps(
                dict(
                    recommended_object_shape=[3, 3],
                    fitRBF_px=1.0,
                    scan_step_object_pixels=1.0,
                    pos_scan_rand_std_px=0.0,
                    dx_angstrom_per_object_pixel=0.3,
                )
            ).encode(),
        )
        self.config = ROOT / DATASETS["B"].config
        np.savez(self.npz, **self.arrays)

    def plan(self, *extra, config=None):
        with redirect_stdout(io.StringIO()) as stream:
            launch(["reconstruct", "--config", str(config or self.config), "--show-settings", *extra])
        return json.loads(stream.getvalue())

    def test_presets(self):
        for key, preset in DATASETS.items():
            with self.subTest(dataset=key):
                plan = self.plan(config=ROOT / preset.config)
                sample = key == "SAMPLE"
                self.assertEqual(plan["device"], "cpu" if sample else "cuda")
                self.assertEqual(plan["method"], "adam")
                self.assertEqual(plan["python"], sys.executable)
                self.assertEqual(Path(plan["input"]), ROOT / "data" / preset.filename)
                self.assertTrue(Path(plan["output"]).is_absolute())
                values = plan["parameters"]
                self.assertEqual(values["epochs"], 10 if sample else 200)
                self.assertEqual(values["batch_size"], 25 if sample else 100)
                self.assertEqual(values["modes"], 1 if key in ("A", "D") else 2)
                self.assertEqual(values["seed"], 0)

    def test_precedence(self):
        obj = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        obj["reconstruction"]["batch_size"] = 64
        path = self.tmp / "settings.yaml"
        path.write_text(yaml.safe_dump(obj), encoding="utf-8")
        self.assertEqual(self.plan(config=path)["parameters"]["batch_size"], 64)
        plan = self.plan("--batch-size", "32", "--epochs", "7", "--device", "cpu",
                         "--seed", "3", "--output-dir", str(self.tmp / "my run"), config=path)
        self.assertEqual([plan["parameters"][k] for k in ("batch_size", "epochs", "seed")], [32, 7, 3])
        self.assertEqual(plan["device"], "cpu")
        self.assertEqual(Path(plan["output"]), (self.tmp / "my run").resolve())
        self.assertEqual(Path(plan["input"]).parent, self.tmp.resolve() / "data")

    def test_bad_flags(self):
        for bad in (("--seed", "-1"), ("--epochs", "0"), ("--modes", "0"),
                    ("--batch-size", "0"), ("--modes", "2", "--probe-mode-init-power", "0")):
            with self.subTest(args=bad), self.assertRaises(ValueError):
                self.plan(*bad)

    def test_arrays_and_coordinates(self):
        self.assertEqual(load_input(self.npz)[0].shape, (2, 2, 2))
        for field, value in (
            ("crop_positions", self.crop.astype(float)),
            ("crop_positions", np.array([[0, 0], [1, 2]])),
            ("scan_positions", self.crop + 0.2),
            ("measured_intensity", np.full((2, 2, 2), np.nan)),
        ):
            np.savez(self.npz, **{**self.arrays, field: value})
            with self.subTest(field=field), self.assertRaises((ValueError, FloatingPointError)):
                load_input(self.npz)

    def test_protection(self):
        self.npz.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "Git LFS pointer"):
            check_archive(self.npz)
        with self.assertRaises(FileExistsError):
            require_fresh(self.tmp)
        self.assertTrue(self.npz.exists())

    def test_local_data_protection(self):
        with patch("download_data.ROOT", self.tmp), patch("download_data.urlopen") as network:
            with self.assertRaises(FileNotFoundError):
                ensure_data("A")
            file = self.tmp / "data" / DATASETS["A"].filename
            file.parent.mkdir()
            file.write_bytes(b"existing file")
            with self.assertRaises(ValueError):
                ensure_data("A", download=True)
            self.assertEqual(file.read_bytes(), b"existing file")
            network.assert_not_called()

    def test_reject_bad_config(self):
        path = self.tmp / "invalid.yaml"
        for key, field, value in (
            ("reconstruction", "iterations", True),
            ("reconstruction", "batch_size", 1.25),
            ("output", "checkpoint_every", 0),
            ("constraints", "probe_mask_k", {"enabled": True}),
        ):
            obj = yaml.safe_load(self.config.read_text(encoding="utf-8"))
            obj[key][field] = value
            path.write_text(yaml.safe_dump(obj), encoding="utf-8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.plan(config=path)

    def test_incomplete_run(self):
        root = self.tmp / "incomplete"
        with self.assertRaisesRegex(RuntimeError, "Incomplete output"):
            with RunRecord(root, self.npz, {}, self.arrays["measured_intensity"], {}, "cpu"):
                pass
        self.assertEqual(json.loads((root / "run_info.json").read_text(encoding="utf-8"))["status"], "failed")
        with self.assertRaises(FileExistsError):
            require_fresh(root)

    def test_forward_model(self):
        # Check (y,x) indexing on an asymmetric object and incoherent mode addition.
        obj = torch.arange(35).reshape(5, 7).to(torch.complex64)
        probe = torch.ones((2, 4, 4), dtype=torch.complex64)
        probe[1] *= 2j
        measured = forward_from_crop_and_shift(
            obj, probe, torch.tensor([[1, 3]]), torch.zeros((1, 2)), eps=0.0, validate_bounds=True
        )
        expected = 5 * torch.fft.fftshift(torch.fft.fft2(obj[1:5, 3:7], norm="ortho")).abs().square()
        torch.testing.assert_close(measured[0], expected)

    def test_prepare(self):
        yy, xx = np.mgrid[:16, :16]
        frames = np.tile(((yy - 8)**2 + (xx - 8)**2 < 16).astype("<f4"), (2, 3, 1, 1))
        savemat(self.tmp / "scan.mat", {"patterns": frames})
        np.pad(frames, ((0, 0), (0, 0), (0, 2), (0, 0))).tofile(self.tmp / "scan.raw")
        for ext in ("mat", "raw"):
            data = dict(
                source_path=f"scan.{ext}", prepared_npz_path=f"{ext}.npz", inspection_output_dir=ext,
                intensity_key="patterns", intensity_layout="scan_y,scan_x,det_y,det_x",
                raw_frame_shape=[18, 16], detector_shape=[16, 16],
                pos_N_scan_slow=2, pos_N_scan_fast=3, pos_scan_step_size_angstrom=0.85,
                probe_kv=80.0, probe_conv_angle_mrad=24.9,
            )
            config = self.tmp / "prepare.yaml"
            config.write_text(yaml.safe_dump({"project": {"seed": 0}, "data": data}), encoding="utf-8")
            with self.subTest(ext=ext), redirect_stdout(io.StringIO()):
                launch(["prepare", "--config", str(config)])
                arrays = load_input(self.tmp / f"{ext}.npz")
                np.testing.assert_array_equal(arrays[0], frames.reshape(6, 16, 16))

    def test_reconstruction(self):
        sample = ensure_data("SAMPLE")
        cfg = ROOT / DATASETS["SAMPLE"].config
        out = self.tmp / "two passes"
        args = ["reconstruct", "--config", str(cfg), "--epochs", "2", "--output-dir", str(out)]
        with redirect_stdout(io.StringIO()):
            launch(args)
            with self.assertRaises(FileExistsError):
                launch(args)
        info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["status"], "complete")
        self.assertEqual(info["input_sha256"], sha256(sample))
        self.assertEqual(info["patterns"], 100)
        self.assertEqual((out / "config_snapshot.yaml").read_bytes(), cfg.read_bytes())
        with (out / "history.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertTrue(np.isfinite([float(row["data_loss"]) for row in rows]).all())
        obj = np.load(out / "final/object_complex.npy", allow_pickle=False)
        probe = np.load(out / "final/probe.npy", allow_pickle=False)
        self.assertEqual(obj.shape, (292, 281))
        self.assertEqual(probe.shape, (2, 124, 124))
        self.assertTrue(np.isfinite(obj).all() and np.isfinite(probe).all())
        with np.load(sample, allow_pickle=False) as src:
            np.testing.assert_allclose(np.load(out / "final/positions.npy"), src["scan_positions"], atol=1e-4)
        with h5py.File(out / "checkpoints/model_iter0002.hdf5") as h5:
            np.testing.assert_array_equal(h5["optimizable_tensors/probe"][:], probe)
        self.assertTrue((out / "checkpoints/checkpoint_iter0002.pt").is_file())
        self.assertTrue((out / "final/final_reconstruction_summary.png").is_file())


if __name__ == "__main__":
    unittest.main()
