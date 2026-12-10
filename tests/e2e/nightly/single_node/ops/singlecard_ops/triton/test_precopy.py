# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.gdn_replay_layout import GDNReplayLayout
from vllm_ascend.ops.triton.mamba.precopy import (
    GDN_STATE_KIND_CHECKPOINT,
    GDN_STATE_KIND_NONE,
    GDN_STATE_KIND_REPLAY,
    precopy_mamba_align_fused_kernel,
)

NUM_LAYERS = 2
CONV_WIDTH = 4
CONV_DIM = 64
SSM_SHAPE = (4, 16, 16)
MAX_COLS = 8
NUM_REQUEST_SLOTS = 8


def _build_states(num_blocks, device, conv_dim_first):
    conv_shape = (num_blocks, CONV_DIM, CONV_WIDTH) if conv_dim_first else (num_blocks, CONV_WIDTH, CONV_DIM)
    convs = [torch.randn(conv_shape, dtype=torch.bfloat16, device=device) for _ in range(NUM_LAYERS)]
    ssms = [torch.randn((num_blocks, *SSM_SHAPE), dtype=torch.float32, device=device) for _ in range(NUM_LAYERS)]
    return convs, ssms


def _build_meta(convs, ssms, device, conv_dim_first, replays=None):
    base: list[int] = []
    block_stride: list[int] = []
    elem_size: list[int] = []
    inner_size: list[int] = []
    conv_width: list[int] = []
    row_count: list[int] = []
    row_stride: list[int] = []
    group: list[int] = []
    for layer, (conv, ssm) in enumerate(zip(convs, ssms)):
        base.extend((conv.data_ptr(), ssm.data_ptr()))
        block_stride.extend((conv.stride(0) * conv.element_size(), ssm.stride(0) * ssm.element_size()))
        elem_size.extend((conv.element_size(), ssm.element_size()))
        inner_size.extend((1 if conv_dim_first else conv.stride(1), ssm[0].numel()))
        conv_width.extend((CONV_WIDTH, 0))
        row_count.extend((CONV_DIM if conv_dim_first else 0, 0))
        row_stride.extend((conv.stride(1) * conv.element_size() if conv_dim_first else 0, 0))
        group.extend((0 if replays is None else layer,) * 2)
        if replays is not None:
            replay = replays[layer]
            base.append(replay.data_ptr())
            block_stride.append(replay.stride(0) * replay.element_size())
            elem_size.append(replay.element_size())
            inner_size.append(replay.shape[1])
            conv_width.append(0)
            row_count.append(0)
            row_stride.append(0)
            group.append(layer)
    tensor = lambda values, dtype: torch.tensor(values, dtype=dtype, device=device)
    return (
        tensor(base, torch.int64),
        tensor(block_stride, torch.int64),
        tensor(elem_size, torch.int32),
        tensor(inner_size, torch.int64),
        tensor(conv_width, torch.int32),
        tensor(group, torch.int32),
        tensor(row_count, torch.int32),
        tensor(row_stride, torch.int64),
    )


def _reference(convs, ssms, block_table, src_col, dst_col, bias, conv_dim_first, request_slots):
    conv_before, ssm_before = [state.cpu() for state in convs], [state.cpu() for state in ssms]
    conv_ref, ssm_ref = [state.clone() for state in conv_before], [state.clone() for state in ssm_before]
    for req_idx in request_slots:
        if req_idx < 0:
            continue
        src, dst, token_bias = int(src_col[req_idx]), int(dst_col[req_idx]), int(bias[req_idx])
        if src < 0 or src == dst:
            continue
        src_block, dst_block = int(block_table[req_idx, src]), int(block_table[req_idx, dst])
        temporal_block = int(block_table[req_idx, src + token_bias])
        for layer in range(NUM_LAYERS):
            if conv_dim_first:
                conv_ref[layer][dst_block, :, : CONV_WIDTH - token_bias] = conv_before[layer][src_block, :, token_bias:]
            else:
                conv_ref[layer][dst_block, : CONV_WIDTH - token_bias] = conv_before[layer][src_block, token_bias:]
            ssm_ref[layer][dst_block] = ssm_before[layer][temporal_block]
    return conv_ref, ssm_ref


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("conv_dim_first", [False, True])
@pytest.mark.parametrize(
    ("has_idx_mapping", "request_slots", "temporal_tiles"),
    [
        pytest.param(False, (0, 1, 2, 3), 4, id="v1-batch-order"),
        pytest.param(True, (0, 1, 2, 3), 1, id="identity-single-tile"),
        pytest.param(True, (0, 1, 2, 3), 4, id="identity-multi-tile"),
        pytest.param(True, (2, 0, 3, 1), 1, id="permuted"),
        pytest.param(True, (3, 7), 4, id="sparse-request-slots"),
        pytest.param(True, (5, -1, 2, -1), 4, id="filtered-padding"),
    ],
)
@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")
def test_precopy_matches_reference(conv_dim_first, has_idx_mapping, request_slots, temporal_tiles):
    device = torch.device("npu:0")
    torch.manual_seed(0)
    num_reqs = len(request_slots)
    num_blocks = NUM_REQUEST_SLOTS * MAX_COLS + 1
    # State and block-table rows belong to persistent request slots, while
    # the launch grid and idx_mapping describe only this step's active batch.
    block_table = torch.arange(1, num_blocks, dtype=torch.int32, device=device).reshape(NUM_REQUEST_SLOTS, MAX_COLS)
    src_col = torch.tensor([-1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32, device=device)
    dst_col = torch.tensor([0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    bias = torch.tensor([0, 0, 1, 2, 3, 1, 2, 3], dtype=torch.int32, device=device)
    convs, ssms = _build_states(num_blocks, device, conv_dim_first)
    conv_ref, ssm_ref = _reference(
        convs, ssms, block_table.cpu(), src_col.cpu(), dst_col.cpu(), bias.cpu(), conv_dim_first, request_slots
    )
    base, block_stride, elem_size, inner_size, conv_width, group, row_count, row_stride = _build_meta(
        convs, ssms, device, conv_dim_first
    )
    block_table_ptrs = torch.tensor([block_table.data_ptr()], dtype=torch.int64, device=device)
    idx_mapping = torch.tensor(request_slots, dtype=torch.int32, device=device)
    grid = (num_reqs, NUM_LAYERS * 2, temporal_tiles)
    precopy_mamba_align_fused_kernel[grid](
        dst_col,
        src_col,
        bias,
        block_table_ptrs,
        block_table.stride(0),
        base,
        block_stride,
        elem_size,
        inner_size,
        conv_width,
        group,
        row_count,
        row_stride,
        idx_mapping if has_idx_mapping else None,
        num_reqs,
        COPY_BLOCK_SIZE=128,
        CONV_STATE_DIM_FIRST=conv_dim_first,
        HAS_IDX_MAPPING=has_idx_mapping,
        TEMPORAL_TILES=temporal_tiles,
    )
    torch.accelerator.synchronize()
    for layer in range(NUM_LAYERS):
        # Compare every block, including inactive slots and the null block,
        # so writing another request's state cannot pass this check.
        torch.testing.assert_close(convs[layer].cpu(), conv_ref[layer], rtol=0, atol=0)
        torch.testing.assert_close(ssms[layer].cpu(), ssm_ref[layer], rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")
@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize(
    ("temporal_tiles", "conv_dim_first", "has_idx_mapping", "token_bias"),
    [(1, False, True, 0), (4, True, False, 2)],
    ids=["mapped-sd-zero-bias", "identity-ds-nonzero-bias"],
)
@pytest.mark.parametrize("dimensions", [(4, 2, 5, 3), (24, 8, 128, 128)], ids=["ragged", "qwen-tp2"])
def test_deferred_precopy_copies_only_pending_prefixes(
    dimensions, temporal_tiles, conv_dim_first, has_idx_mapping, token_bias, use_graph
):
    """Real fused copy: bit-exact headers, GQA, padding, groups, and graph reuse."""
    hv, hk, value_dim, key_dim = dimensions
    layout = GDNReplayLayout(hv, 7, value_dim, key_dim, hk)
    device = torch.device("npu:0")
    num_blocks = NUM_REQUEST_SLOTS * MAX_COLS + 1
    tables_cpu = [
        torch.arange(1, num_blocks, dtype=torch.int32).reshape(NUM_REQUEST_SLOTS, MAX_COLS),
        torch.arange(1, num_blocks, dtype=torch.int32).reshape(NUM_REQUEST_SLOTS, MAX_COLS).flip(1),
    ]
    for table in tables_cpu:
        table[5, 0] = table[5, 1]  # Different columns, same physical page.
        table[6, 1] = 0  # Replay must not consume the reserved null page.
    tables = [table.to(device) for table in tables_cpu]
    table_ptrs = torch.tensor([table.data_ptr() for table in tables], dtype=torch.int64, device=device)
    src_cpu = torch.tensor([1, 1, 1, -1, 1, 1, 1, 1], dtype=torch.int32)
    dst_cpu = torch.tensor([0, 0, 0, 0, 1, 0, 0, 0], dtype=torch.int32)
    src, dst = src_cpu.to(device), dst_cpu.to(device)
    bias = torch.full((NUM_REQUEST_SLOTS,), token_bias, dtype=torch.int32, device=device)
    mapping_cpu = torch.tensor([2, -1, 0, 6, 5, 4, 3, 1], dtype=torch.int32)
    mapping = mapping_cpu.to(device)
    num_reqs = mapping.numel()
    convs, ssms = _build_states(num_blocks, device, conv_dim_first=conv_dim_first)
    # Backing includes nonzero leading/trailing page padding and arbitrary
    # IEEE-754 bits (including NaNs/subnormals), copied and checked as integers.
    component_offset = 16
    raw = [
        torch.randint(-(2**31), 2**31 - 1, (num_blocks, layout.storage_elements + 64), dtype=torch.int32, device=device)
        for _ in range(NUM_LAYERS)
    ]
    replays = [
        page.view(torch.float32)[:, component_offset : component_offset + layout.storage_elements] for page in raw
    ]
    meta = _build_meta(convs, ssms, device, conv_dim_first=conv_dim_first, replays=replays)
    state_kinds = torch.tensor(
        [GDN_STATE_KIND_NONE, GDN_STATE_KIND_CHECKPOINT, GDN_STATE_KIND_REPLAY] * NUM_LAYERS,
        dtype=torch.int32,
        device=device,
    )
    geometry = (
        layout.flush_threshold,
        hv,
        hk,
        layout.record_width,
        key_dim,
        layout.records_offset_elements,
        layout.record_head_stride_elements,
        layout.keys_offset_elements,
        layout.key_head_stride_elements,
    )

    def launch():
        precopy_mamba_align_fused_kernel[(num_reqs, NUM_LAYERS * 3, temporal_tiles)](
            dst,
            src,
            bias,
            table_ptrs,
            tables[0].stride(0),
            *meta,
            mapping if has_idx_mapping else None,
            num_reqs,
            COPY_BLOCK_SIZE=128,
            CONV_STATE_DIM_FIRST=conv_dim_first,
            HAS_IDX_MAPPING=has_idx_mapping,
            TEMPORAL_TILES=temporal_tiles,
            gdn_state_kind_ptr=state_kinds,
            GDN_REPLAY_GEOMETRY=geometry,
        )

    # Establish valid source counts before JIT warmup/capture, which execute
    # the copy too. Subsequent cases overwrite source counts at stable addresses.
    for replay in replays:
        layout.unpack(replay)[0].zero_()
    launch()
    graph = None
    if use_graph:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            launch()
    for counts in ((0, 1, 6), (6, 0, 1)):
        before, expected = [], []
        conv_expected, ssm_expected = [], []
        # Change both pending data and request order without changing addresses
        # or any constexpr: graph replay must read this iteration's counts.
        mapping_cpu = mapping_cpu.flip(0)
        mapping.copy_(mapping_cpu)
        for layer, table in enumerate(tables_cpu):
            raw_cpu = raw[layer].cpu()
            for row in range(NUM_REQUEST_SLOTS):
                source = int(table[row, 1])
                if source > 0:
                    raw_cpu[source, component_offset] = counts[row % len(counts)]
            raw[layer].copy_(raw_cpu)
            before.append(raw_cpu)
            result = raw_cpu.clone()
            conv_result = convs[layer].cpu()
            ssm_result = ssms[layer].cpu()
            conv_before, ssm_before = conv_result.clone(), ssm_result.clone()
            for req in mapping_cpu.tolist() if has_idx_mapping else range(num_reqs):
                if req < 0 or src_cpu[req] < 0 or src_cpu[req] == dst_cpu[req]:
                    continue
                source, target = int(table[req, src_cpu[req]]), int(table[req, dst_cpu[req]])
                if conv_dim_first:
                    conv_result[target, :, : CONV_WIDTH - token_bias] = conv_before[source, :, token_bias:]
                else:
                    conv_result[target, : CONV_WIDTH - token_bias] = conv_before[source, token_bias:]
                ssm_result[target] = ssm_before[source]
                if source <= 0 or target <= 0 or source == target:
                    continue
                pending = int(raw_cpu[source, component_offset])
                result[target, component_offset] = pending
                for heads, region, stride, width in (
                    (hv, layout.records_offset_elements, layout.record_head_stride_elements, layout.record_width),
                    (hk, layout.keys_offset_elements, layout.key_head_stride_elements, key_dim),
                ):
                    for head in range(heads):
                        start = component_offset + region + head * stride
                        result[target, start : start + pending * width] = raw_cpu[
                            source, start : start + pending * width
                        ]
            expected.append(result)
            conv_expected.append(conv_result)
            ssm_expected.append(ssm_result)
        if graph is None:
            launch()
        else:
            graph.replay()
        torch.npu.synchronize()
        for layer in range(NUM_LAYERS):
            # Whole-allocation equality checks inactive candidates, each head's
            # padding, header padding, inactive requests, and null page together.
            torch.testing.assert_close(raw[layer].cpu(), expected[layer], rtol=0, atol=0)
            torch.testing.assert_close(convs[layer].cpu(), conv_expected[layer], rtol=0, atol=0)
            torch.testing.assert_close(ssms[layer].cpu(), ssm_expected[layer], rtol=0, atol=0)
            table = tables_cpu[layer]
            for req in (0, 1, 2):
                source = int(table[req, 1])
                torch.testing.assert_close(raw[layer][source].cpu(), before[layer][source], rtol=0, atol=0)
