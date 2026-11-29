"""Train, personalize, compress and evaluate DB2/DB3 under one experiment."""

import argparse
import os
import subprocess
from hashlib import file_digest
from pathlib import Path

import pandas as pd

from emg.compare import compare_run
from emg.edge_export import evaluate_litert, export_variants
from emg.experiment import create_run, load_model, save_network, train_model
from emg.metrics import subject_scores
from emg.model.compression import train_compressed
from emg.train import infer
from emg.tuning import tune_run
from emg.utils.artifacts import read_json, write_json
from emg.utils.dataset import SplitProtocol, load_prepared

MODELS = ("temgnet4", "transformer", "emgnet", "catboost")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def code_revision():
    try:
        options = {"cwd": Path(__file__).resolve().parent, "text": True, "stderr": subprocess.DEVNULL}
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], **options).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], **options).strip())
        return {"git_commit": commit, "git_dirty": str(dirty).lower()}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}


def _log_scores(tracker, prefix, table):
    columns = ["macro_f1", *(["delta_vs_fp32"] if "delta_vs_fp32" in table else [])]
    tracker.log_metrics({f"{prefix}/{variant}/{decision}/{metric}": row[metric]
                         for (variant, decision), row in table.iterrows() for metric in columns})


def run_pipeline(args, tracker):
    errors = []
    revision = code_revision()
    for database in args.databases:
        root = args.data_dir / database
        data = load_prepared(root / "prepared", database, protocol=SplitProtocol.HELD_OUT_SUBJECT, target=args.subject)
        config = {"epochs": args.epochs, "workers": args.workers, "catboost_iterations": args.catboost_iterations,
                  "models": [{"name": name, "architecture": name, "width": args.width} for name in args.models]}
        run = create_run(data, root / "runs", config, device=args.device)
        if args.cache_dir:
            run.data = run.data.with_local_cache(args.cache_dir)
        with tracker.start_run(run_name=run.path.name, tags={"database": database, **revision}) as active:
            tracker.log_params({"database": database, "protocol": data.protocol.value, "target": data.target,
                                "seed": run.config["seed"], "width": args.width, "base_epochs": args.epochs,
                                "personal_epochs": args.personal_epochs,
                                "compression_epochs": args.compression_epochs, "pruning_fraction": args.pruning_fraction,
                                "distillation_temperature": 2.0, "distillation_weight": 0.5,
                                "models": ",".join(args.models), "split_sha256": sha256(run.path / "window_splits.parquet")})
            tracker.log_artifact(str(run.path / "run.json"))
            write_json(run.path / "tracking.json", {"run_id": active.info.run_id})
            for name in run.models:
                model_dir = train_model(run, name)
                history = pd.read_csv(model_dir / "history.csv")
                if {"epoch", "val_subject_macro_f1"} <= set(history):
                    for row in history.itertuples():
                        tracker.log_metric(f"train/{name}/val_macro_f1", row.val_subject_macro_f1, step=int(row.epoch))
                tracker.log_artifact(str(model_dir / "history.csv"), f"train/{name}")
            for personal, scope, filename in ((False, "source", "comparison"), (True, "held_out", "comparison_held_out")):
                _log_scores(tracker, scope, compare_run(run, personal=personal))
                for suffix in ("", "_by_subject", "_by_class"):
                    tracker.log_artifact(str(run.path / f"{filename}{suffix}.csv"))
            test = run.data.dataset("personal_test")
            results, failures = [], []
            for name in run.models:
                if name == "catboost":
                    continue
                directory, table = tune_run(run, name, subject=data.target, epochs=args.personal_epochs)
                _log_scores(tracker, f"personal/{name}", table)
                for report in ("tuning_comparison.csv", "tuning_by_class.csv", "tuning.json", "selection.json"):
                    tracker.log_artifact(str(directory / report), f"personal/{name}")
                variant = read_json(directory / "selection.json")["variant"]
                selected, spec = load_model(run, directory / "models" / variant)
                selected_f1 = table.loc[(variant, "argmax"), "macro_f1"]
                for method in ("selected_fp32", *(() if args.skip_compression else ("pruned", "distilled"))):
                    output = directory / "edge" / method
                    try:
                        if method == "selected_fp32":
                            model = selected
                        else:
                            model, history, detail = train_compressed(
                                run, name, selected, spec, method, args.compression_epochs, args.pruning_fraction,
                            )
                            save_network(output, model, {**spec, **detail, "variant": method})
                            history.to_csv(output / "history.csv", index=False)
                            tracker.log_artifact(str(output / "history.csv"), f"edge/{name}/{method}")
                        logits = infer(model, run.loader(test), run.device)
                        scores = subject_scores(test, logits.argmax(1), run.n_classes).iloc[0].to_dict()
                        params = sum(p.numel() for p in model.parameters())
                        results.append(dict(model=name, method=method, runtime="pytorch", params=params,
                                            delta_vs_selected=scores["macro_f1"] - selected_f1, **scores))
                        tracker.log_metric(f"edge/{name}/{method}/pytorch/macro_f1", scores["macro_f1"])
                        if args.skip_edge:
                            continue
                        info = run.data.info
                        contract = output / "input.json"
                        write_json(contract, {"sample_shape": [1, info["window"], info["channels"]],
                                              "classes": info["classes"], "sample_rate_hz": info["fs"],
                                              "filter": info["filter"], "normalization": "embedded",
                                              "output": "logits", "decision": "argmax"})
                        tracker.log_artifact(str(contract), f"edge/{name}/{method}")
                        for precision, path in export_variants(model, run, output):
                            result = evaluate_litert(path, test, run.n_classes)
                            result["delta_vs_selected"] = result["macro_f1"] - selected_f1
                            result["delta_vs_pytorch"] = result["macro_f1"] - scores["macro_f1"]
                            results.append(dict(model=name, method=method, artifact=precision,
                                                sha256=sha256(path), params=params, **result))
                            tracker.log_metrics({f"edge/{name}/{method}/{precision}/{key}": result[key]
                                                 for key in ("macro_f1", "delta_vs_selected", "delta_vs_pytorch",
                                                             "p50_ms", "p95_ms", "bytes", "int8_tensors")})
                            tracker.log_artifact(str(path), f"edge/{name}/{method}")
                    except Exception as error:
                        failures.append({"model": name, "method": method, "error": f"{type(error).__name__}: {error}"})
                        print(f"{database}/{name}/{method}: {error}", flush=True)
            pd.DataFrame(results).to_csv(run.path / "edge_comparison.csv", index=False)
            tracker.log_artifact(str(run.path / "edge_comparison.csv"))
            write_json(run.path / "edge_failures.json", failures)
            tracker.log_artifact(str(run.path / "edge_failures.json"))
            if failures:
                errors.extend(failures)
                tracker.set_tag("edge_incomplete", "true")
            else:
                completed = {"path": str(run.path)}
                write_json(root / "latest_run.json", completed)
                write_json(root / "latest_held_out_run.json", completed)
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--databases", nargs="+", choices=("DB2", "DB3"), default=("DB2", "DB3"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--device")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--personal-epochs", type=int, default=6)
    parser.add_argument("--compression-epochs", type=int, default=6)
    parser.add_argument("--catboost-iterations", type=int, default=400)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pruning-fraction", type=float, default=0.25)
    parser.add_argument("--skip-compression", action="store_true")
    parser.add_argument("--skip-edge", action="store_true")
    args = parser.parse_args()
    divisor = 8 if "temgnet4" in args.models else 4
    if not 0 < args.pruning_fraction < 1 or args.width < 8 or args.width % divisor:
        parser.error(f"Нужна доля pruning в (0, 1) и ширина от 8, кратная {divisor}.")
    if not any(name != "catboost" for name in args.models):
        parser.error("Для персонализации и экспорта нужна хотя бы одна нейросеть.")
    args.data_dir = args.data_dir.resolve()
    import mlflow

    tracking_endpoint = os.environ.get("MLFLOW_TRACKING_URI")
    tracker_uri = tracking_endpoint or f"sqlite:///{(args.data_dir / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracker_uri)
    experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME", "emg-held-out")
    if not tracking_endpoint and mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(args.data_dir / "mlflow-artifacts").as_uri())
    mlflow.set_experiment(experiment)
    return run_pipeline(args, mlflow)


if __name__ == "__main__":
    raise SystemExit(main())
