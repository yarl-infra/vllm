# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative GDN replay against the serial delta-rule recurrence."""

import pytest
import torch
import torch.nn.functional as F

from vllm.third_party.flash_linear_attention.ops.gdn_replayssm_spec_decode import (
    commit_gdn_replayssm_spec,
    gdn_replayssm_spec_decode,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("max_spec_len", [2, 4, 6])
@pytest.mark.parametrize("strided_pages", [False, True])
def test_spec_replay_matches_recurrence_with_rejection(
    state_dtype, max_spec_len, strided_pages
):
    torch.manual_seed(7)
    device = "cuda"
    h, hv, k, v = 2, 4, 128, 128
    slots, batch, ring = 8, 3, 32
    max_cache_len = 16 + max_spec_len
    stride = 2 if strided_pages else 1
    state = (
        torch.randn(slots * stride, hv, v, k, device=device, dtype=state_dtype)[
            ::stride
        ]
        * 0.02
    )
    # Slicing after scaling preserves a padded physical page stride.
    if strided_pages:
        backing = torch.empty(
            slots * stride, hv, v, k, device=device, dtype=state_dtype
        )
        backing[::stride].copy_(state)
        state = backing[::stride]
    d = torch.zeros(slots * stride, hv, ring, v, device=device, dtype=torch.float16)[
        ::stride
    ]
    keys = torch.zeros(slots * stride, h, ring, k, device=device, dtype=torch.float16)[
        ::stride
    ]
    gates = torch.zeros(slots * stride, hv, ring, device=device)[::stride]
    ids = torch.tensor([3, 1, 6, 0], device=device, dtype=torch.int32)
    write_pos = torch.zeros(slots, device=device, dtype=torch.int32)
    cache_base = torch.zeros_like(write_pos)
    flush = torch.zeros(slots, device=device, dtype=torch.int8)
    a_log = torch.randn(hv, device=device) * 0.1
    bias = torch.randn(hv, device=device) - 1
    reference = {i: state[i].float().clone() for i in [3, 1, 6]}
    flushed = False
    wrapped = False
    for step in range(32):
        lengths = [1 + (step + j) % max_spec_len for j in range(batch)]
        starts = [0, lengths[0], sum(lengths[:2]), sum(lengths), sum(lengths)]
        total = sum(lengths)
        packed = torch.randn(
            total, 2 * h * k + hv * v, device=device, dtype=torch.bfloat16
        )
        a = torch.randn(total, hv, device=device, dtype=torch.bfloat16)
        b = torch.randn_like(a)
        output = torch.empty(total, hv, v, device=device, dtype=torch.bfloat16)
        gdn_replayssm_spec_decode(
            packed,
            a,
            b,
            a_log,
            bias,
            state,
            d,
            keys,
            gates,
            output,
            torch.tensor(starts, device=device, dtype=torch.int32),
            ids,
            write_pos,
            cache_base,
            flush,
            max_cache_len,
            max_spec_len,
            launch_mode="unified",
        )
        expected = []
        accepted = []
        for row, slot in enumerate([3, 1, 6]):
            acc = 1 + (step + row) % lengths[row]
            accepted.append(acc)
            recurrent = reference[slot]
            for t in range(lengths[row]):
                index = starts[row] + t
                q, key, value = packed[index].float().split([h * k, h * k, hv * v])
                q = q.view(h, k)
                key = key.view(h, k)
                value = value.view(hv, v)
                q = (
                    q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
                ).repeat_interleave(hv // h, 0)
                key = (
                    key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
                ).repeat_interleave(hv // h, 0)
                decay = torch.exp(-a_log.exp() * F.softplus(a[index].float() + bias))
                recurrent = recurrent * decay[:, None, None]
                delta = (value - torch.einsum("hvk,hk->hv", recurrent, key)) * b[
                    index
                ].float().sigmoid()[:, None]
                recurrent = recurrent + delta[:, :, None] * key[:, None, :]
                expected.append(torch.einsum("hvk,hk->hv", recurrent, q) * k**-0.5)
                if t + 1 == acc:
                    reference[slot] = recurrent.clone()
        torch.testing.assert_close(
            output.float(), torch.stack(expected), rtol=2e-2, atol=2e-3
        )
        flushed |= bool(flush.any())
        before = cache_base.clone()
        commit_gdn_replayssm_spec(
            write_pos,
            cache_base,
            flush,
            torch.tensor([*accepted, 0], device=device, dtype=torch.int32),
            ids,
            max_cache_len,
            max_spec_len,
            ring,
        )
        wrapped |= bool((cache_base < before).any())
    assert flushed and wrapped
