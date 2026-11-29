"""Run the official TFLite benchmark on an ARM deployment target."""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from emg.utils.artifacts import atomic_path


def benchmark_command(args):
    flags = [f"--graph={args.model}", f"--num_threads={args.threads}",
             "--num_runs=200", "--warmup_runs=25", f"--enable_op_profiling={str(args.profile).lower()}"]
    if args.backend == "xnnpack":
        flags.append("--use_xnnpack=true")
    else:
        flags.append("--use_xnnpack=false")
    if args.backend == "armnn":
        flags.extend([f"--external_delegate_path={args.delegate}", "--external_delegate_options=backends:CpuAcc"])
    if args.backend == "nnapi":
        flags.extend(["--use_nnapi=true", "--disable_nnapi_cpu=true"])
    command = [args.benchmark, *flags]
    if args.adb:
        return [args.adb, "shell", shlex.join(command)]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("xnnpack", "nnapi", "armnn"), required=True)
    parser.add_argument("--benchmark", required=True, help="Path to the benchmark_model binary on the target.")
    parser.add_argument("--model", required=True, help="Path to the .tflite file on the target.")
    parser.add_argument("--delegate", help="Path to libarmnnDelegate.so for the armnn backend.")
    parser.add_argument("--adb", help="Use this adb executable to run the benchmark on Android.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mlflow-run-id", help="Attach the benchmark log to this MLflow run.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.backend == "nnapi" and not args.adb:
        parser.error("--backend nnapi requires --adb.")
    if args.backend == "armnn" and not args.delegate:
        parser.error("--backend armnn requires --delegate.")
    if args.mlflow_run_id and not os.environ.get("MLFLOW_TRACKING_URI"):
        parser.error("--mlflow-run-id requires MLFLOW_TRACKING_URI.")

    command = benchmark_command(args)
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", check=False)
    with atomic_path(args.output) as draft:
        draft.write_text(f"{shlex.join(command)}\nExit code: {result.returncode}\n\n{result.stdout}", encoding="utf-8")
    print(result.stdout, end="")
    if args.mlflow_run_id:
        from mlflow.tracking import MlflowClient

        MlflowClient().log_artifact(args.mlflow_run_id, str(args.output), artifact_path=f"hardware/{args.backend}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
