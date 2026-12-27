"""Optional Core ML execution of Nemotron-H shared experts on Apple Neural Engine.

Core ML owns scheduling: its compute plan is a prediction, not proof of device execution.
The routed, quantized experts and all other layers remain on their existing backends.
"""
from __future__ import annotations

import platform
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def check_ane_requirements() -> None:
    if platform.system() != "Darwin" or platform.machine().lower() != "arm64":
        raise RuntimeError("ANE requires an Apple Silicon Mac running macOS 14.4 or later.")
    if not torch.backends.mps.is_available() or not torch.backends.mps.is_macos_or_newer(14, 4):
        raise RuntimeError("ANE requires macOS 14.4 or later and an available Apple GPU.")
    try:
        import coremltools  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("ANE requires coremltools; install it with pip install 'edama-studio[ane]'.") from exc


def _compile_shared_expert(up: nn.Linear, down: nn.Linear, package: Path):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    # A 1x1 convolution is mathematically the same as a linear projection. On Apple
    # Silicon it also allows Core ML to schedule this layout on the Neural Engine.
    up_weight = up.weight.detach().to(device="cpu", dtype=torch.float16).numpy()[:, :, None, None]
    down_weight = down.weight.detach().to(device="cpu", dtype=torch.float16).numpy()[:, :, None, None]
    if not np.isfinite(up_weight).all() or not np.isfinite(down_weight).all():
        raise ValueError("shared expert weights cannot be represented in FP16")
    up_bias = None if up.bias is None else up.bias.detach().to(device="cpu", dtype=torch.float16).numpy()
    down_bias = None if down.bias is None else down.bias.detach().to(device="cpu", dtype=torch.float16).numpy()
    if (up_bias is not None and not np.isfinite(up_bias).all()) or (down_bias is not None and not np.isfinite(down_bias).all()):
        raise ValueError("shared expert biases cannot be represented in FP16")

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, up.in_features, 1, 1), dtype=types.fp16)],
                opset_version=ct.target.macOS14)
    def program(x):
        hidden = mb.conv(x=x, weight=up_weight, bias=up_bias, pad_type="valid")
        hidden = mb.relu(x=hidden)
        return mb.conv(x=mb.mul(x=hidden, y=hidden), weight=down_weight, bias=down_bias, pad_type="valid", name="output")

    # Load the package separately so the live model does not retain MIL's
    # in-memory copy of all weights for every shared expert.
    ct.convert(program, minimum_deployment_target=ct.target.macOS14,
               compute_units=ct.ComputeUnit.CPU_AND_NE, package_dir=str(package), skip_model_load=True)
    model = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_AND_NE)
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        model.get_compiled_model_path(), compute_units=ct.ComputeUnit.CPU_AND_NE
    )
    devices = []
    for op in plan.model_structure.program.functions["main"].block.operations:
        if op.operator_name.endswith(".conv"):
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            devices.append(type(usage.preferred_compute_device).__name__ if usage else "unknown")
    if len(devices) != 2 or any(device != "MLNeuralEngineComputeDevice" for device in devices):
        raise RuntimeError(f"Core ML did not prefer ANE for both shared expert projections: {devices}")
    output_name = model.get_spec().description.output[0].name
    return model, output_name


class _SharedExpert:
    def __init__(self, module: nn.Module, model: Any, output_name: str, backend: "AneBackend") -> None:
        self.module, self.model, self.output_name, self.backend = module, model, output_name, backend
        self.original = module.forward
        self.had_override = "forward" in module.__dict__
        self.up, self.down = module.up_proj, module.down_proj
        self.activation = module.act_fn
        self.parameters = tuple(self.up.parameters()) + tuple(self.down.parameters())
        self.versions = tuple(p._version for p in self.parameters)
        self.pointers = tuple(p.data_ptr() for p in self.parameters)
        self.disabled = False

    def compatible(self) -> bool:
        if (self.disabled or self.module.up_proj is not self.up or self.module.down_proj is not self.down
                or self.module.act_fn is not self.activation):
            return False
        params = tuple(self.up.parameters()) + tuple(self.down.parameters())
        return (len(params) == len(self.parameters)
                and all(p is old and p._version == version and p.data_ptr() == pointer
                        for p, old, version, pointer in zip(params, self.parameters, self.versions, self.pointers))
                and not any(p._forward_hooks or p._forward_pre_hooks or "forward" in p.__dict__
                            for p in (self.up, self.down, self.activation)))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # Prefill, autograd and changed/adapter-wrapped projections must keep the
        # original PyTorch path. LoRA may replace the projection modules in place.
        if (not self.compatible() or torch.is_grad_enabled() or hidden.numel() != hidden.shape[-1]
                or hidden.shape[-1] != self.up.in_features
                or not hidden.is_floating_point()):
            self.backend.fallback_calls += 1
            return self.original(hidden)
        try:
            x = hidden.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            # ReLU² is homogeneous. Scaling small inputs improves ANE output
            # precision, then we undo the scale in FP32 after the prediction.
            max_abs = float(np.max(np.abs(x)))
            scale = 1.0
            if self.up.bias is None and self.down.bias is None and 0 < max_abs < 8:
                scale = float(2 ** min(6, max(0, math.floor(math.log2(8.0 / max_abs)))))
            if 0 < max_abs < 1e-5:
                self.backend.fallback_calls += 1
                return self.original(hidden)
            scaled = (x * scale).astype(np.float16).reshape(1, self.up.in_features, 1, 1)
            result = self.model.predict({"x": scaled})[self.output_name]
            if not np.isfinite(result).all():
                raise ValueError("non-finite result from Core ML shared expert")
            self.backend.predictions += 1
            result = result.astype(np.float32) / (scale * scale)
            return torch.from_numpy(result).reshape(hidden.shape).to(device=hidden.device, dtype=hidden.dtype)
        except Exception as exc:
            self.disabled = True
            self.backend.failed_layers += 1
            self.backend.last_error = str(exc)
            self.backend.fallback_calls += 1
            return self.original(hidden)


class AneBackend:
    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="edama-ane-")
        self.layers: list[_SharedExpert] = []
        self.predictions = 0
        self.fallback_calls = 0
        self.failed_layers = 0
        self.last_error: str | None = None

    def install(self, model: nn.Module) -> None:
        for index, (name, mod) in enumerate(list(model.named_modules())):
            if not name.endswith(".mixer.shared_experts"):
                continue
            up, down, act = getattr(mod, "up_proj", None), getattr(mod, "down_proj", None), getattr(mod, "act_fn", None)
            if type(up) is not nn.Linear or type(down) is not nn.Linear or type(act).__name__ != "ReLUSquaredActivation":
                continue
            if down.in_features != up.out_features or down.out_features != up.in_features:
                continue
            try:
                compiled, output = _compile_shared_expert(up, down, Path(self._tmp.name) / f"layer-{index}.mlpackage")
            except Exception as exc:
                self.failed_layers += 1
                self.last_error = f"{name}: {exc}"
                continue
            layer = _SharedExpert(mod, compiled, output, self)
            mod.forward = layer.forward
            self.layers.append(layer)
            print(f"[ane] prepared shared expert {name} ({len(self.layers)} layers)", flush=True)
        if not self.layers:
            raise RuntimeError(self.last_error or "No compatible shared expert layers were found.")

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "planned_ane_layers": len(self.layers),
            "active_layers": sum(not layer.disabled for layer in self.layers),
            "compatible_layers": sum(layer.compatible() for layer in self.layers),
            "predictions": self.predictions,
            "fallback_calls": self.fallback_calls,
            "failed_layers": self.failed_layers,
            "last_error": self.last_error,
            "scope": "shared_experts_decode",
            "compute_plan": "ANE preferred for both projections; Core ML schedules execution",
        }

    def close(self) -> None:
        for layer in self.layers:
            if layer.had_override:
                layer.module.forward = layer.original
            else:
                layer.module.__dict__.pop("forward", None)
            layer.model = None
        self.layers.clear()
        self._tmp.cleanup()
