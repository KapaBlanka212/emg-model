import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from scipy.io import savemat

from emg.compare import compare_run, predict_labels, score_rows
from emg.experiment import create_run, open_run, train_model
from emg.model import build_model
from emg.model.catboost import feature_matrix
from emg.onnx_export import export_selected
from emg.tuning import tune_run
from emg.utils.artifacts import read_json
from emg.utils.dataset import (
    DEFAULT_REPETITIONS,
    SplitProtocol,
    load_prepared,
    repetition_index,
)
from emg.utils.prepare import prepare


def synthetic_ninapro(raw, database="DB2"):
    root = raw / database
    root.mkdir(parents=True)
    rng = np.random.default_rng(42)
    y = np.tile(np.repeat([0, 1, 2], 400), 6)
    repetitions = np.repeat(np.arange(1, 7), 1200)
    time = np.arange(len(y))[:, None] / 2000
    for subject in range(1, 5):
        signal = np.sin(2 * np.pi * (40 + 20 * y[:, None]) * time) + rng.normal(0, 0.1, (len(y), 8))
        savemat(root / f"S{subject}_E1_A1.mat", {"emg": signal, "restimulus": y, "rerepetition": repetitions})


class PipelineTest(unittest.TestCase):
    @unittest.skipUnless(all(find_spec(name) for name in ("litert_torch", "litert_quantizer", "ai_edge_litert")),
                         "Установите requirements-edge.txt для проверки LiteRT.")
    def test_litert_export_both_transformers_and_emgnet(self):
        from emg.edge_export import evaluate_litert, export_variants

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_ninapro(root / "raw")
            prepare(root / "raw", root / "prepared", "DB2")
            data = load_prepared(root / "prepared", "DB2", protocol=SplitProtocol.HELD_OUT_SUBJECT, target=1)
            run = SimpleNamespace(data=data)
            test = data.dataset("personal_test")
            for architecture in ("temgnet4", "transformer", "emgnet"):
                with self.subTest(architecture=architecture):
                    model = build_model(architecture, data.info, width=8)
                    artifacts = dict(export_variants(model, run, root / architecture, calibration_count=3))
                    self.assertEqual(set(artifacts), {"litert_fp32", "litert_int8"})
                    for path in artifacts.values():
                        report = evaluate_litert(path, test, len(data.info["classes"]))
                        self.assertEqual(report["subject"], 1)
                        self.assertTrue(0 <= report["macro_f1"] <= 1 and report["p95_ms"] > 0)

    def test_held_out_subject_in_both_databases(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for database in ("DB2", "DB3"):
                with self.subTest(database=database):
                    synthetic_ninapro(root / "raw", database)
                    prepared = root / database
                    manifest = prepare(root / "raw", prepared, database)
                    protocol = SplitProtocol.HELD_OUT_SUBJECT
                    data = load_prepared(prepared, database, protocol=protocol, target=1)
                    for split, reps in DEFAULT_REPETITIONS.items():
                        source = data.index[data.index.split.eq(split)]
                        personal = data.index[data.index.split.eq(f"personal_{split}")]
                        self.assertEqual(set(source.subject), {2, 3, 4})
                        self.assertEqual(set(personal.subject), {1})
                        self.assertEqual(sorted(source.repetition.unique()), sorted(reps))
                        self.assertEqual(sorted(personal.repetition.unique()), sorted(reps))
                    with self.assertRaisesRegex(ValueError, "S99"):
                        load_prepared(prepared, database, protocol=protocol, target=99)
                    missing = [row for row in manifest["records"]
                               if row["subject"] != 1 or row["repetition"] != 5]
                    with self.assertRaisesRegex(ValueError, r"S1.*\[5\]"):
                        repetition_index({"records": missing}, DEFAULT_REPETITIONS, target=1)

                    config = {"epochs": 1, "workers": 0, "batch_size": 16, "models": [
                        {"name": "temg", "architecture": "temgnet4", "width": 8},
                    ]}
                    run = create_run(data, root / "runs", config, device="cpu")
                    train_model(run, "temg")
                    run = open_run(run.path, device="cpu")
                    self.assertEqual(run.data.target, 1)
                    self.assertIs(run.data.protocol, protocol)
                    pd.testing.assert_frame_equal(run.data.index, data.index)
                    compare_run(run)
                    baseline = compare_run(run, personal=True)
                    self.assertEqual(set(pd.read_csv(run.path / "comparison_by_subject.csv").subject), {2, 3, 4})
                    self.assertEqual(set(pd.read_csv(run.path / "comparison_held_out_by_subject.csv").subject), {1})
                    scored_windows = []

                    def capture_score(variant, test, *args):
                        scored_windows.append((test.starts, test.file_ids, test.subjects))
                        return score_rows(variant, test, *args)

                    with patch("emg.tuning.score_rows", new=capture_score):
                        tuning, table = tune_run(run, "temg", subject=1, epochs=1)
                    expected = run.data.dataset("personal_test")
                    self.assertEqual(len(scored_windows), 3)
                    for starts, file_ids, subjects in scored_windows:
                        np.testing.assert_array_equal(starts, expected.starts)
                        np.testing.assert_array_equal(file_ids, expected.file_ids)
                        np.testing.assert_array_equal(subjects, expected.subjects)
                    self.assertEqual(read_json(tuning / "tuning.json")["repetitions"], {
                        f"personal_{split}": reps for split, reps in DEFAULT_REPETITIONS.items()
                    })
                    frozen = table.loc[("frozen", "argmax"), "macro_f1"]
                    self.assertEqual(frozen, baseline.loc[("temg", "argmax"), "macro_f1"])
                    for variant in ("head", "encoder_and_head"):
                        row = table.loc[(variant, "argmax")]
                        self.assertAlmostEqual(row.delta_vs_fp32, row.macro_f1 - frozen)

    def test_train_compare_tune_and_serve(self):
        from fastapi.testclient import TestClient

        from api.app import app

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            synthetic_ninapro(root / "raw")
            prepare(root / "raw", root / "prepared", "DB2")
            data = load_prepared(root / "prepared", "DB2")
            unseen = load_prepared(root / "prepared", "DB2", protocol=SplitProtocol.SUBJECTS, target=4)
            self.assertEqual(set(unseen.dataset("personal_test").subjects), {4})
            self.assertNotIn(4, unseen.dataset("train").subjects)
            self.assertEqual(set(data.index.query("split == 'test'").repetition), {2, 5})
            config = {"epochs": 1, "patience": 1, "batch_size": 16, "workers": 0, "catboost_iterations": 2, "models": [
                {"name": "temg", "architecture": "temgnet4", "width": 8},
                {"name": "cnn", "architecture": "emgnet", "width": 8},
                {"name": "cat", "architecture": "catboost"},
                {"name": "patch", "architecture": "transformer", "width": 8},
            ]}
            run = create_run(data, root / "runs", config, device="cpu")
            for name in run.models:
                train_model(run, name)
            run = open_run(run.path, device="cpu")
            np.testing.assert_array_equal(run.data.mean, data.mean)
            run.data = run.data.with_local_cache(root / "cache")
            self.assertTrue(run.data.root.is_relative_to(root / "cache"))
            self.assertEqual(feature_matrix(run.loader(data.dataset("val")), run.device).shape, (12, 96))
            self.assertEqual(set(compare_run(run).index.get_level_values(0)), set(run.models))
            tuning, table = tune_run(run, "temg", subject=1, epochs=1, adaptation="head")
            self.assertEqual(set(table.index.get_level_values("variant")), {"frozen", "head", "encoder_and_head"})
            self.assertEqual(read_json(tuning / "selection.json")["variant"], "head")
            path = export_selected(run, tuning, decision="rest_limit")
            row = data.index.iloc[0]
            x = np.load(data.root / row.file)[row.start:row.start + 400]
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            expected_runtime = ort.InferenceSession(path.read_bytes(), options, providers=["CPUExecutionProvider"])
            expected_scores = expected_runtime.run(["logits"], {"samples": x[None]})[0]
            with patch.dict(os.environ, {"MODEL_PATH": str(path)}), TestClient(app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                info = client.get("/v1/model").json()
                self.assertEqual(info["target_subject"], 1)
                schema = client.get("/openapi.json").json()
                predict = schema["paths"]["/v1/predict"]["post"]
                self.assertEqual(predict["requestBody"]["content"]["application/json"]["schema"]["$ref"],
                                 "#/components/schemas/PredictionRequest")
                self.assertEqual(predict["responses"]["200"]["content"]["application/json"]["schema"]["$ref"],
                                 "#/components/schemas/PredictionResponse")
                samples = x.tolist()
                response = client.post("/v1/predict", json={"samples": samples})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["class_id"], predict_labels(expected_scores, info["rest_margin"])[0])
                for invalid in ({"samples": []}, {"samples": [[0.1]]}, {"samples": samples, "extra": 1},
                                {"samples": [["0"]]}, {"samples": [[1e39, *samples[0][1:]], *samples[1:]]}):
                    with self.subTest(invalid=repr(invalid)[:80]):
                        self.assertEqual(client.post("/v1/predict", json=invalid).status_code, 422)
                scrape = client.get("/metrics").text
                self.assertIn('emg_predict_requests_total{status="200"}', scrape)
                self.assertIn('emg_predict_requests_total{status="422"}', scrape)
