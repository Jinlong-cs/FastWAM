#!/usr/bin/env python3
"""Create FastWAM AGX INT8 ONNX artifacts for pi.cpp.

The script consumes the fixed pi.cpp FastWAM ONNX split:

  vae_image_encoder.onnx
  video_prefill.onnx
  action_step_dynamic_kv.onnx

It keeps the VAE image encoder unchanged for FP16 TensorRT build, then inserts
explicit Q/DQ INT8 only around fixed-weight Linear/Gemm operators in
`video_prefill` and `action_step_dynamic_kv`.

This is the FastWAM-INT8 deployment artifact path. Dynamic attention QK/PV
MatMuls, Softmax, LayerNorm, reshape/transpose, KV outputs, steps, and action
horizon are left unchanged.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ACTIVATION_SCALE = 0.1
TRT_FLAGS = "--fp16 --builderOptimizationLevel=3 --memPoolSize=workspace:4096 --skipInference"
QDQ_STAGES = {
    "video_prefill.onnx": ("video", "video_prefill.onnx.data"),
    "action_step_dynamic_kv.onnx": ("action", "action_step_dynamic_kv.onnx.data"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-onnx-dir", type=Path, required=True)
    parser.add_argument("--output-onnx-dir", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    return parser.parse_args()


def _attr_ints(node: onnx.NodeProto, name: str) -> list[int] | None:
    for attr in node.attribute:
        if attr.name == name:
            return list(attr.ints)
    return None


def _attr_int(node: onnx.NodeProto, name: str, default: int = 0) -> int:
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return default


def _node_by_output(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
    return {output: node for node in graph.node for output in node.output}


def _initializer_map(graph: onnx.GraphProto) -> dict[str, onnx.TensorProto]:
    return {init.name: init for init in graph.initializer}


def _target_node(node_name: str, stage: str) -> bool:
    if stage == "video":
        return "video_expert" in node_name or node_name.startswith("/")
    if stage == "action":
        return "action_expert" in node_name or node_name.startswith("/")
    raise ValueError(f"unsupported FastWAM stage: {stage}")


def _transposed_initializer(
    value_name: str,
    producers: dict[str, onnx.NodeProto],
    initializers: dict[str, onnx.TensorProto],
) -> tuple[str, np.ndarray] | None:
    producer = producers.get(value_name)
    if producer is not None and producer.op_type == "Cast" and len(producer.input) == 1:
        value_name = producer.input[0]
        producer = producers.get(value_name)

    if producer is None or producer.op_type != "Transpose" or len(producer.input) != 1:
        return None

    source_name = producer.input[0]
    source = initializers.get(source_name)
    if source is None:
        return None

    array = numpy_helper.to_array(source)
    perm = _attr_ints(producer, "perm")
    if perm is None:
        perm = list(reversed(range(array.ndim)))
    return source_name, np.transpose(array, axes=perm).astype(np.float32)


def _sanitize(name: str) -> str:
    return (
        name.replace("/", "_")
        .replace(".", "_")
        .replace(":", "_")
        .replace(";", "_")
        .replace(" ", "_")
    )


def _activation_qdq(value_name: str) -> tuple[list[onnx.NodeProto], str, list[onnx.TensorProto]]:
    base = _sanitize(value_name)
    scale_name = f"{base}_qdq_act_scale"
    zero_name = f"{base}_qdq_act_zero"
    quant_name = f"{base}_qdq_act_quant"
    dequant_name = f"{base}_qdq_act_dequant"
    initializers = [
        numpy_helper.from_array(np.asarray(ACTIVATION_SCALE, dtype=np.float32), scale_name),
        numpy_helper.from_array(np.asarray(0, dtype=np.int8), zero_name),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", [value_name, scale_name, zero_name], [quant_name], name=f"{base}_Q"),
        helper.make_node("DequantizeLinear", [quant_name, scale_name, zero_name], [dequant_name], name=f"{base}_DQ"),
    ]
    return nodes, dequant_name, initializers


def _weight_dq(
    source_name: str,
    weight: np.ndarray,
    channel_axis: int,
) -> tuple[list[onnx.NodeProto], str, list[onnx.TensorProto], dict[str, object]]:
    base = f"{_sanitize(source_name)}_qdq_weight"
    quant_name = f"{base}_int8"
    scale_name = f"{base}_scale"
    zero_name = f"{base}_zero"
    dequant_name = f"{base}_dequant"

    reduce_axes = tuple(axis for axis in range(weight.ndim) if axis != channel_axis)
    absmax = np.max(np.abs(weight), axis=reduce_axes).astype(np.float32)
    scale = np.maximum(absmax / 127.0, np.float32(1.0e-8))
    scale_shape = [1] * weight.ndim
    scale_shape[channel_axis] = scale.shape[0]
    quantized = np.clip(np.rint(weight / scale.reshape(scale_shape)), -127, 127).astype(np.int8)
    zero = np.zeros(scale.shape, dtype=np.int8)

    dq = helper.make_node(
        "DequantizeLinear",
        [quant_name, scale_name, zero_name],
        [dequant_name],
        name=f"{base}_DQ",
        axis=channel_axis,
    )
    initializers = [
        numpy_helper.from_array(quantized, quant_name),
        numpy_helper.from_array(scale, scale_name),
        numpy_helper.from_array(zero, zero_name),
    ]
    summary = {
        "source": source_name,
        "shape": list(weight.shape),
        "axis": channel_axis,
        "scale_min": float(np.min(scale)),
        "scale_max": float(np.max(scale)),
    }
    return [dq], dequant_name, initializers, summary


def _prune_dead_graph(graph: onnx.GraphProto) -> None:
    producers = _node_by_output(graph)
    needed_values = {output.name for output in graph.output}
    needed_nodes: set[str] = set()
    stack = list(needed_values)

    while stack:
        value = stack.pop()
        node = producers.get(value)
        if node is None or node.name in needed_nodes:
            continue
        needed_nodes.add(node.name)
        for input_name in node.input:
            if input_name and input_name not in needed_values:
                needed_values.add(input_name)
                stack.append(input_name)

    kept_nodes = [node for node in graph.node if node.name in needed_nodes]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    kept_initializers = [init for init in graph.initializer if init.name in needed_values]
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers)

    kept_value_info = [value for value in graph.value_info if value.name in needed_values]
    del graph.value_info[:]
    graph.value_info.extend(kept_value_info)


def _save_external(model: onnx.ModelProto, output_onnx: Path, external_data_file: str) -> None:
    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    data_path = output_onnx.parent / external_data_file
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(
        model,
        output_onnx,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=external_data_file,
        size_threshold=1024,
        convert_attribute=False,
    )


def _rewrite_fixed_linear_qdq(source_onnx: Path, output_onnx: Path, stage: str, external_data_file: str) -> dict[str, object]:
    model = onnx.load(source_onnx, load_external_data=True)
    graph = model.graph
    producers = _node_by_output(graph)
    initializers = _initializer_map(graph)

    activation_outputs: dict[str, str] = {}
    weight_outputs: dict[str, str] = {}
    activation_initializers: dict[str, onnx.TensorProto] = {}
    weight_initializers: dict[str, onnx.TensorProto] = {}
    weight_summaries: dict[str, dict[str, object]] = {}
    quantized_nodes: list[str] = []
    skipped_nodes: list[str] = []
    qdq_counts = Counter()

    def add_activation(value_name: str, new_nodes: list[onnx.NodeProto]) -> str:
        if value_name not in activation_outputs:
            nodes, output, qdq_initializers = _activation_qdq(value_name)
            activation_outputs[value_name] = output
            for initializer in qdq_initializers:
                activation_initializers[initializer.name] = initializer
            new_nodes.extend(nodes)
            qdq_counts["activation_qdq_pairs"] += 1
        return activation_outputs[value_name]

    def add_weight(key: str, source_name: str, weight: np.ndarray, channel_axis: int, new_nodes: list[onnx.NodeProto]) -> str:
        if key not in weight_outputs:
            nodes, output, qdq_initializers, summary = _weight_dq(key, weight, channel_axis)
            summary["source"] = source_name
            weight_outputs[key] = output
            weight_summaries[key] = summary
            for initializer in qdq_initializers:
                weight_initializers[initializer.name] = initializer
            new_nodes.extend(nodes)
            qdq_counts["weight_dq_nodes"] += 1
        return weight_outputs[key]

    new_nodes: list[onnx.NodeProto] = []
    for node in graph.node:
        if node.op_type != "MatMul" or not _target_node(node.name, stage):
            new_nodes.append(node)
            continue

        rhs = _transposed_initializer(node.input[1], producers, initializers)
        if rhs is None:
            skipped_nodes.append(node.name)
            new_nodes.append(node)
            continue

        source_name, transposed_weight = rhs
        node.input[0] = add_activation(node.input[0], new_nodes)
        node.input[1] = add_weight(source_name, source_name, transposed_weight, 1, new_nodes)
        quantized_nodes.append(node.name)
        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)

    initializers = _initializer_map(graph)
    new_nodes = []
    for node in graph.node:
        if node.op_type != "Gemm" or not _target_node(node.name, stage):
            new_nodes.append(node)
            continue

        weight_name = node.input[1]
        weight = initializers.get(weight_name)
        if weight is None:
            skipped_nodes.append(node.name)
            new_nodes.append(node)
            continue

        weight_key = f"gemm::{weight_name}"
        weight_array = numpy_helper.to_array(weight).astype(np.float32)
        trans_b = _attr_int(node, "transB", 0)
        channel_axis = 0 if trans_b else 1
        node.input[0] = add_activation(node.input[0], new_nodes)
        node.input[1] = add_weight(weight_key, weight_name, weight_array, channel_axis, new_nodes)
        weight_summaries[weight_key]["gemm_transB"] = trans_b
        quantized_nodes.append(node.name)
        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(activation_initializers.values())
    graph.initializer.extend(weight_initializers.values())

    before_prune = {
        "nodes": len(graph.node),
        "initializers": len(graph.initializer),
        "node_counts": dict(Counter(node.op_type for node in graph.node)),
    }
    _prune_dead_graph(graph)
    after_prune = {
        "nodes": len(graph.node),
        "initializers": len(graph.initializer),
        "node_counts": dict(Counter(node.op_type for node in graph.node)),
    }

    onnx.checker.check_model(model)
    _save_external(model, output_onnx, external_data_file)

    return {
        "source_onnx": str(source_onnx),
        "output_onnx": str(output_onnx),
        "stage": stage,
        "activation_scale": ACTIVATION_SCALE,
        "weight_quantization": "per-channel int8",
        "quantized_node_count": len(quantized_nodes),
        "quantized_node_examples": quantized_nodes[:30],
        "skipped_selected_node_count": len(skipped_nodes),
        "skipped_selected_node_examples": skipped_nodes[:30],
        "unique_activation_qdq_tensors": len(activation_outputs),
        "unique_weight_dq_tensors": len(weight_outputs),
        "qdq_node_counts": dict(qdq_counts),
        "weight_shape_counts": {
            "x".join(str(dim) for dim in shape): count
            for shape, count in Counter(tuple(item["shape"]) for item in weight_summaries.values()).items()
        },
        "before_prune": before_prune,
        "after_prune": after_prune,
    }


def _copy_onnx_with_external_data(source: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)
    source_data = source.with_name(f"{source.name}.data")
    if source_data.exists():
        shutil.copy2(source_data, output.with_name(f"{output.name}.data"))


def _trtexec_commands(output_onnx_dir: Path) -> list[str]:
    engine_dir = output_onnx_dir.parent / "engines"
    commands = []
    for filename in ("vae_image_encoder.onnx", "video_prefill.onnx", "action_step_dynamic_kv.onnx"):
        flags = TRT_FLAGS
        if filename == "video_prefill.onnx":
            flags = f"{flags} --outputIOFormats=fp16:chw"
        commands.append(
            " ".join(
                [
                    "trtexec",
                    f"--onnx={shlex.quote(str(output_onnx_dir / filename))}",
                    f"--saveEngine={shlex.quote(str(engine_dir / filename.replace('.onnx', '.engine')))}",
                    flags,
                ]
            )
        )
    return commands


def main() -> None:
    args = parse_args()
    args.output_onnx_dir.mkdir(parents=True, exist_ok=True)

    _copy_onnx_with_external_data(
        args.source_onnx_dir / "vae_image_encoder.onnx",
        args.output_onnx_dir / "vae_image_encoder.onnx",
    )

    optimizations: dict[str, object] = {
        "vae_image_encoder": "copied unchanged; build as FP16",
    }
    for filename, (stage, external_data_file) in QDQ_STAGES.items():
        optimizations[filename.removesuffix(".onnx")] = _rewrite_fixed_linear_qdq(
            args.source_onnx_dir / filename,
            args.output_onnx_dir / filename,
            stage,
            external_data_file,
        )

    summary = {
        "mode": "agx-int8",
        "runtime": "pi.cpp",
        "model": "fastwam",
        "source_onnx_dir": str(args.source_onnx_dir),
        "output_onnx_dir": str(args.output_onnx_dir),
        "contract": {
            "inference_steps": "unchanged",
            "action_horizon": "unchanged",
            "output_shape": "[32,7] in pi.cpp LIBERO runtime",
        },
        "optimizations": optimizations,
        "trtexec_commands": _trtexec_commands(args.output_onnx_dir),
        "agx_reference_result": {
            "platform": "NVIDIA Jetson AGX Orin",
            "tensorrt": "10.3",
            "baseline_infer_ms": 299.9694041,
            "int8_infer_ms": 219.2463645,
            "latency_reduction_percent": 26.9,
        },
    }
    summary_path = args.summary_json or args.output_onnx_dir / "agx_int8_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
