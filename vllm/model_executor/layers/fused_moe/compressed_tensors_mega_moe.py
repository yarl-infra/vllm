# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct loading of compressed-tensors MXFP8 experts for DeepGEMM MegaMoE."""

import torch
from compressed_tensors.quantization import QuantizationArgs
from torch import nn

from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEWeightFormat,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)


def ct_expert_format(
    quant_config: CompressedTensorsConfig,
    prefix: str,
    num_experts: int,
    shared_expert_name: str | None,
) -> MegaMoEWeightFormat:
    """Resolve the single kernel format for all projections of a routed layer."""
    probe = nn.Linear(1, 1, bias=False, device="meta")
    first = quant_config.get_scheme_dict(probe, f"{prefix}.experts.0.gate_proj")
    for proj in ("gate_proj", "up_proj", "down_proj"):
        if shared_expert_name is not None:
            shared = f"{prefix}.{shared_expert_name}.{proj}"
            if quant_config.get_scheme_dict(probe, shared) is not None:
                raise ValueError(f"{shared}: CT MegaMoE expects BF16 shared experts")
        for idx in range(num_experts):
            name = f"{prefix}.experts.{idx}.{proj}"
            if quant_config.get_scheme_dict(probe, name) != first:
                raise ValueError(f"{name}: mixed CT schemes within one MegaMoE layer")
    if first is None:
        return MEGA_MOE_BF16
    weights = first.get("weights")
    inputs = first.get("input_activations")
    if not (
        isinstance(weights, QuantizationArgs)
        and quant_config._is_mxfp8(weights)
        and not weights.dynamic
        and isinstance(inputs, QuantizationArgs)
        and quant_config._is_mxfp8(inputs)
        and inputs.dynamic
        and first.get("output_activations") is None
    ):
        raise ValueError(f"{prefix}: expected MXFP8 weights and dynamic MXFP8 inputs")
    return MEGA_MOE_MXFP8


class CompressedTensorsMegaMoEExperts(DeepGemmMegaMoEExperts):
    """Write already quantized shards directly into the persistent kernel layout."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._received: set[tuple[int, str, bool]] = set()
        self._cold_start = True

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"{weight_name}: unexpected expert shard {shard_id}")
        scale = weight_name.endswith("weight_scale")
        spec = self.weight_format.routed
        n, k = self.intermediate_size, self.hidden_size
        if shard_id == "w2":
            n, k = k, n
        if scale:
            if spec.scale_group_k is None or loaded_weight.dtype not in (
                torch.uint8,
                torch.float8_e8m0fnu,
            ):
                raise ValueError(f"{weight_name}: expected UE8M0 scales")
            k //= spec.scale_group_k
        elif loaded_weight.dtype != spec.dtype:
            raise ValueError(
                f"{weight_name}: expected {spec.dtype}, got {loaded_weight.dtype}"
            )
        if loaded_weight.shape != (n, k):
            raise ValueError(
                f"{weight_name}: expected {(n, k)}, got {loaded_weight.shape}"
            )
        loaded = super().weight_loader(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success=True
        )
        if loaded and not loaded_weight.is_meta:
            for local_id in self._map_global_expert_id(expert_id):
                self._received.add((local_id, shard_id, scale))
        return loaded if return_success else None

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        # A dummy cold start has no shards. A reload can span many load_weights calls.
        received, self._received = self._received, set()
        cold_start, self._cold_start = self._cold_start, False
        if cold_start and not received:
            return
        fields = (False, True) if self.weight_format == MEGA_MOE_MXFP8 else (False,)
        if len(received) != self.num_local_experts * 3 * len(fields):
            missing = next(
                (i, shard, scale)
                for i in range(self.num_local_experts)
                for shard in ("w1", "w2", "w3")
                for scale in fields
                if (i, shard, scale) not in received
            )
            raise ValueError(f"{self.prefix}: missing (expert, shard, scale) {missing}")


CompressedTensorsMegaMoEExperts.weight_loader.supports_moe_loading = True  # ty: ignore[missing-attribute]
