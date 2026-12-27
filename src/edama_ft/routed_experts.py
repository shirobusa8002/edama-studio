"""Batched execution of quantized MoE experts, shared by the ternary, INT4 and W4A8 layers."""

from __future__ import annotations

import contextlib
import math
import mmap
import os
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def pinned_empty(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Allocate page-locked host memory of exactly the requested size.

    PyTorch rounds pinned blocks up to a power of two, which would lock 575 MiB of RAM for a ternary layer of 343 MiB.
    Registering ordinary memory is also several times faster than its allocator under WSL2.
    """
    torch.cuda.init()
    cudart, wait_for_copies = torch.cuda.cudart(), torch.cuda.synchronize

    class Block(mmap.mmap):
        address = 0

        def __del__(self) -> None:  # runs when the last tensor on this memory is gone, before it is unmapped
            if self.address:
                wait_for_copies()
                cudart.cudaHostUnregister(self.address)

    private = {"flags": mmap.MAP_PRIVATE} if hasattr(mmap, "MAP_PRIVATE") else {}
    block = Block(-1, math.prod(shape) * dtype.itemsize, **private)
    out = torch.frombuffer(block, dtype=dtype)
    out.zero_()  # touches the pages from several threads, which is faster than letting the driver do it
    if int(cudart.cudaHostRegister(out.data_ptr(), out.nbytes, 0)) != 0:
        with contextlib.suppress(RuntimeError):
            torch.zeros(1, device="cuda").add_(1)  # the next GPU call reports, and thereby clears, the failed one
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    block.address = out.data_ptr()
    return out.view(shape)


def _take_rows(buffer: torch.Tensor, rows: Sequence[int] | torch.Tensor, device: torch.device) -> torch.Tensor:
    if buffer.device == device or buffer.requires_grad:
        index = rows if isinstance(rows, torch.Tensor) else torch.tensor(rows, dtype=torch.long)
        return buffer.index_select(0, index.to(buffer.device)).to(device)
    # Rows of a pinned buffer go to the GPU by DMA; gathering them on the host first would lose the pinning.
    ids = rows.tolist() if isinstance(rows, torch.Tensor) else rows
    out = torch.empty((len(ids), *buffer.shape[1:]), dtype=buffer.dtype, device=device)
    for slot, row in enumerate(ids):
        out[slot].copy_(buffer[row], non_blocking=True)
    return out


class _ExpertMLPFn(torch.autograd.Function):
    """Loads and dequantizes the experts again in backward, so autograd never keeps BF16 expert matrices alive."""

    @staticmethod
    def forward(ctx, experts, rows, x, up_scales, down_scales):
        ctx.experts, ctx.rows = experts, rows
        ctx.save_for_backward(x, up_scales, down_scales)
        return experts.run_experts(rows, x, up_scales, down_scales)

    @staticmethod
    def backward(ctx, grad_out):
        experts, rows = ctx.experts, ctx.rows
        x, up_scales, down_scales = ctx.saved_tensors
        up_codes, _, down_codes, _ = experts.matrices()
        need_x, need_up, need_down = ctx.needs_input_grad[2:5]
        grad_y = grad_out.to(dtype=x.dtype)

        codes = _take_rows(down_codes, rows, x.device)
        grad_h = torch.bmm(grad_y, experts.dequantize(codes, down_scales, x.device, x.dtype))
        w_up = experts.dequantize(_take_rows(up_codes, rows, x.device), up_scales, x.device, x.dtype)
        u = torch.bmm(x, w_up.transpose(1, 2)).requires_grad_(True)
        with torch.enable_grad():
            h = experts.act_fn(u)
            (grad_u,) = torch.autograd.grad(h, u, grad_h)
        del grad_h

        grad_down = _scale_grad(experts, codes, down_scales, grad_y, h.detach()) if need_down else None
        del codes, h
        grad_up = None
        if need_up:
            grad_up = _scale_grad(experts, _take_rows(up_codes, rows, x.device), up_scales, grad_u, x)
        grad_x = torch.bmm(grad_u.to(dtype=w_up.dtype), w_up) if need_x else None
        return None, None, grad_x, grad_up, grad_down


def _scale_grad(experts, codes, scales, grad_out: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    ones = torch.ones_like(scales, dtype=torch.float32)
    signs = experts.dequantize(codes, ones, codes.device, torch.float32)
    grad_w = torch.bmm(grad_out.float().transpose(1, 2), inputs.float())
    return (grad_w * signs).reshape(*scales.shape, -1).sum(dim=-1).to(dtype=scales.dtype)


class QuantizedExperts(nn.Module):
    """Runs routed experts whose weights stay quantized.

    Subclasses set `num_experts`, `input_dim`, `act_fn` and `expert_chunk_size`, and implement `matrices` and
    `dequantize`.
    """

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (up codes, up scales, down codes, down scales), each with one row per expert."""
        raise NotImplementedError

    @staticmethod
    def dequantize(codes: torch.Tensor, scales: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        raise NotImplementedError

    def quantize_activation(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.matrices())

    def run_experts(self, rows, x: torch.Tensor, up_scales: torch.Tensor, down_scales: torch.Tensor) -> torch.Tensor:
        """Apply expert `rows[i]` to `x[i]`, which has shape (tokens, input_dim)."""
        up_codes, _, down_codes, _ = self.matrices()
        weight = self.dequantize(_take_rows(up_codes, rows, x.device), up_scales, x.device, x.dtype)
        h = self.act_fn(torch.bmm(self.quantize_activation(x), weight.transpose(1, 2)))
        del weight
        weight = self.dequantize(_take_rows(down_codes, rows, x.device), down_scales, x.device, x.dtype)
        return torch.bmm(self.quantize_activation(h), weight.transpose(1, 2))

    def _call_experts(self, rows, x: torch.Tensor) -> torch.Tensor:
        _, up_scales, _, down_scales = self.matrices()
        args = (rows, x, _take_rows(up_scales, rows, x.device), _take_rows(down_scales, rows, x.device))
        if torch.is_grad_enabled() and any(t.requires_grad for t in args[1:]):
            return _ExpertMLPFn.apply(self, *args)
        return self.run_experts(*args)

    def _cuda_moe_spec(self) -> tuple[str, bool, bool] | None:
        is_relu2 = bool(getattr(self, "_is_relu2", False))
        if not is_relu2:
            act = getattr(self, "act_fn", None)
            if not (act is F.silu or isinstance(act, nn.SiLU) or type(act).__name__ in ("SiLU", "SiLUActivation")):
                return None

        base_act_quant = type(self).quantize_activation is QuantizedExperts.quantize_activation
        w4a8_act_quant = (
            not base_act_quant
            and self.__class__.__name__ == "W4A8NemotronHExperts"
            and not getattr(self, "prefer_fp8_tc", False)
            and getattr(self, "group_size", 64) == 64
        )
        if not base_act_quant and not w4a8_act_quant:
            return None

        deq_name = getattr(self.dequantize, "__name__", "")
        up_codes, up_scales, down_codes, down_scales = self.matrices()
        if up_scales.requires_grad or down_scales.requires_grad:
            return None
        if base_act_quant and deq_name == "dequantize_ternary_q2":
            if up_scales.dtype == torch.float16 and down_scales.dtype == torch.float16:
                return ("ternary", is_relu2, False)
            return None
        if deq_name == "dequantize_int4_per_group":
            if (
                up_scales.dtype == torch.bfloat16
                and down_scales.dtype == torch.bfloat16
                and getattr(self, "group_size", 64) == 64
                and getattr(self, "g_up", 64) == 64
                and getattr(self, "g_down", 64) == 64
            ):
                return ("int4", is_relu2, w4a8_act_quant)
        return None

    def _try_cuda_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.training or torch.is_grad_enabled():
            return None
        if hidden_states.device.type != "cuda" or hidden_states.ndim != 2:
            return None
        if os.environ.get("EDAMA_GPU_MOE_BACKEND", "").strip().lower() not in ("cuda", "1", "true", "yes", "on"):
            return None

        dev = hidden_states.device
        up_codes, up_scales, down_codes, down_scales = self.matrices()
        if (
            up_codes.device != dev
            or up_scales.device != dev
            or down_codes.device != dev
            or down_scales.device != dev
            or top_k_index.device != dev
            or top_k_weights.device != dev
        ):
            return None

        spec = self._cuda_moe_spec()
        if spec is None:
            return None

        try:
            from edama_studio.cuda_moe import (
                cuda_moe_int4_forward,
                cuda_moe_ternary_forward,
                gpu_moe_max_tokens,
                load_native_cuda_moe,
            )
        except ImportError:
            return None

        max_tok = gpu_moe_max_tokens(getattr(self, "_edama_max_cuda_tokens", None))
        if not torch.cuda.is_current_stream_capturing() and int(hidden_states.shape[0]) > max_tok:
            return None

        kern = load_native_cuda_moe()
        if kern is None:
            return None
        kind, is_relu2, is_w4a8 = spec
        if kind == "ternary":
            return cuda_moe_ternary_forward(
                hidden_states, top_k_index, top_k_weights,
                up_codes, up_scales, down_codes, down_scales,
                is_relu2=is_relu2, kernel=kern,
            )
        return cuda_moe_int4_forward(
            hidden_states, top_k_index, top_k_weights,
            up_codes, up_scales, down_codes, down_scales,
            is_relu2=is_relu2, is_w4a8=is_w4a8, kernel=kern,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        tokens, top_k = top_k_index.shape
        if tokens == 0 or top_k == 0:
            return hidden_states * 0.0
        fused = self._try_cuda_forward(hidden_states, top_k_index, top_k_weights)
        if fused is not None:
            return fused
        valid = (top_k_index >= 0) & (top_k_index < self.num_experts)
        routes = torch.where(valid, top_k_index, 0).reshape(-1)
        weights = torch.where(valid, top_k_weights, 0.0).unsqueeze(-1)
        if tokens <= 2 or (hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()):
            x = hidden_states.unsqueeze(1).expand(-1, top_k, -1).reshape(-1, 1, self.input_dim)
            outputs = self._call_experts(routes, x)
        else:
            outputs = self._run_grouped(hidden_states, routes, top_k)
        # Every (token, expert) pair has its own row, so the sum does not depend on GPU scheduling.
        return (outputs.reshape(tokens, top_k, self.input_dim) * weights).sum(dim=1).to(dtype=hidden_states.dtype)

    def _run_grouped(self, hidden_states: torch.Tensor, routes: torch.Tensor, top_k: int) -> torch.Tensor:
        device, total = hidden_states.device, routes.numel()
        with torch.no_grad():
            order = F.pad(torch.argsort(routes, stable=True), (0, 1), value=total)
            counts = torch.bincount(routes, minlength=self.num_experts).cpu()
        starts = counts.cumsum(0) - counts
        # Experts with similar token counts share a chunk, which keeps the padding small.
        active = torch.argsort(counts, stable=True)[int((counts == 0).sum()) :]
        outputs = hidden_states.new_zeros((total + 1, self.input_dim))
        for rows in active.split(self.expert_chunk_size):
            column = torch.arange(int(counts[rows].max())).unsqueeze(0)
            grid = torch.where(column < counts[rows].unsqueeze(1), starts[rows].unsqueeze(1) + column, total)
            slots = order[grid.to(device)]
            x = hidden_states[slots.clamp(max=total - 1) // top_k]
            y = self._call_experts(rows.tolist(), x)
            # Padding lands in the extra last row, which is dropped.
            outputs.index_copy_(0, slots.reshape(-1), y.reshape(-1, self.input_dim).to(dtype=outputs.dtype))
        return outputs[:-1]
