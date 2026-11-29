import copy
import platform
from itertools import islice
from time import perf_counter

import numpy as np
import torch

from emg.metrics import subject_scores
from emg.model.compression import unfused_attention
from emg.model.temgnet import TEMGNet4
from emg.onnx_export import ServingWindow
from emg.utils.artifacts import atomic_path


def _input_window(dataset, index):
    return np.array(dataset.raw_window(index)[None], dtype=np.float32, copy=True)


def _calibration_indices(labels, count):
    by_label = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    ordered = (int(indices[offset]) for offset in range(max(map(len, by_label)))
               for indices in by_label if offset < len(indices))
    return list(islice(ordered, count))


def _tflite_runtime(path):
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path), num_threads=1)
    interpreter.allocate_tensors()
    return interpreter


def _quantized_tensor_count(interpreter):
    return sum(tensor["dtype"] == np.int8 and tensor["quantization_parameters"]["scales"].size > 0
               for tensor in interpreter.get_tensor_details())


def export_variants(model, run, path, calibration_count=128):
    import litert_torch
    from litert_quantizer import calibrator, qtyping, quantizer, recipe

    calibration = run.data.dataset("personal_val")
    reference = ServingWindow(copy.deepcopy(model).cpu().eval(), run.data.mean, run.data.std).eval()
    sample = torch.from_numpy(_input_window(calibration, 0))
    fp32 = path / "fp32.tflite"
    with atomic_path(fp32) as draft, unfused_attention():
        litert_torch.convert(reference, (sample,)).export(str(draft))
    interpreter = _tflite_runtime(fp32)
    signatures = interpreter.get_signature_list()
    signature, = signatures
    input_name, = signatures[signature]["inputs"]
    runtime = interpreter.get_signature_runner(signature)
    actual, = runtime(**{input_name: sample.numpy()}).values()
    with torch.inference_mode(), unfused_attention():
        np.testing.assert_allclose(actual, reference(sample).numpy(), atol=1e-4, rtol=1e-4)
    yield "litert_fp32", fp32

    qt = quantizer.Quantizer(str(fp32))
    qt.load_quantization_recipe(recipe.static_wi8_ai8())
    if isinstance(model, TEMGNet4):
        # LiteRT Quantizer 0.11 produces incompatible scale ranks for the CLS concatenation.
        qt.update_quantization_recipe(
            regex=".*", operation_name=qtyping.TFLOperationName.CONCATENATION,
            algorithm_key=quantizer.AlgorithmName.NO_QUANTIZE,
        )
    samples = [{input_name: _input_window(calibration, i)}
               for i in _calibration_indices(calibration.labels, calibration_count)]
    statistics = qt.calibrate({signature: samples}, mode=calibrator.CalibrationMode.CALIBRATION_PROFILER_BASED)
    target = path / "int8.tflite"
    with atomic_path(target) as draft:
        qt.quantize(calibration_result=statistics).export_model(str(draft))
        if not _quantized_tensor_count(_tflite_runtime(draft)):
            raise RuntimeError("LiteRT не создал ни одного INT8-тензора.")
    yield "litert_int8", target


def _convert_tensor(value, tensor, *, dequantize=False):
    if not np.issubdtype(tensor["dtype"], np.integer):
        return value
    scale, zero = tensor["quantization"]
    if scale <= 0:
        raise ValueError("У тензора LiteRT отсутствует коэффициент квантования.")
    if dequantize:
        return (value.astype(np.float32) - zero) * scale
    bounds = np.iinfo(tensor["dtype"])
    return np.clip(np.rint(value / scale + zero), bounds.min, bounds.max).astype(tensor["dtype"])


def evaluate_litert(path, test, n_classes):
    interpreter = _tflite_runtime(path)
    input_tensor, = interpreter.get_input_details()
    output_tensor, = interpreter.get_output_details()
    interpreter.set_tensor(input_tensor["index"], _convert_tensor(_input_window(test, 0), input_tensor))
    for _ in range(10):
        interpreter.invoke()
    scores, latencies = [], []
    for i in range(len(test)):
        sample = _convert_tensor(_input_window(test, i), input_tensor)
        interpreter.set_tensor(input_tensor["index"], sample)
        start = perf_counter()
        interpreter.invoke()
        latencies.append(1000 * (perf_counter() - start))
        output = interpreter.get_tensor(output_tensor["index"])
        scores.append(_convert_tensor(output, output_tensor, dequantize=True))
    scores = np.concatenate(scores)
    if not np.isfinite(scores).all():
        raise RuntimeError("LiteRT вернул неконечные логиты.")
    p50, p95 = np.percentile(latencies, [50, 95])
    values = subject_scores(test, scores.argmax(1), n_classes).iloc[0].to_dict()
    return {**values, "p50_ms": float(p50), "p95_ms": float(p95), "int8_tensors": _quantized_tensor_count(interpreter),
            "bytes": path.stat().st_size, "machine": platform.machine(), "runtime": "litert_cpu"}
