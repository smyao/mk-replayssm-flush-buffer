# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split GQA replay keys and persistent flush against independent recurrence."""

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (  # noqa: E402
    check_accuracy,
    cpu_reference,
    model_inputs,
    npu_device,
)
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import (  # noqa: E402
    gather_gdn_pending_state,
    gdn_recoverssm_commit,
    materialize_gdn_pending_state,
)
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify  # noqa: E402

npu = pytest.fixture(npu_device, name="npu")


def split_storage(device, pages, hk, hv, capacity, key, value):
    """Use one padded allocation, with independent per-head strides."""
    record_head = (capacity * (value + 1) + 7) // 8 * 8
    key_head = (capacity * key + 7) // 8 * 8
    key_start = 8 + hv * record_head
    page_stride = key_start + hk * key_head + 8
    raw = torch.full((pages, page_stride), -91.0, device=device)
    records = raw.as_strided((pages, hv, capacity, value + 1), (page_stride, record_head, value + 1, 1), 8)
    keys = raw.as_strided((pages, hk, capacity, key), (page_stride, key_head, key, 1), key_start)
    pending = raw.view(torch.int32)[:, 0]
    pending.zero_()
    records.fill_(float("nan"))
    keys.fill_(float("nan"))
    return raw, records, keys, pending


def write_reference(records, keys, page, packed, count):
    value, key = records.shape[-1] - 1, keys.shape[-1]
    groups = records.shape[1] // keys.shape[1]
    records[page, :, :count, :value].copy_(packed[:, :count, :value])
    records[page, :, :count, value].copy_(packed[:, :count, value + key])
    keys[page, :, :count].copy_(packed[::groups, :count, value : value + key])


def address_table(states, records, keys):
    return torch.tensor(
        [[[t.data_ptr() for t in views], [t.stride(0) for t in views]] for views in (states, records, keys)],
        dtype=torch.int64,
        device=states[0].device,
    )


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("hk,hv,key,value", [(2, 6, 33, 47), (8, 24, 128, 128)])
@torch.inference_mode()
def test_split_keys_multiple_rounds(npu, record_property, graph_mode, hk, hv, key, value):
    """Retain accepted records, overwrite rejected tails, and recover 14 slots."""
    pages, capacity, query = 5, 14, 8
    state = torch.randn(pages, hv, value, key, device=npu) * 0.02
    raw, records, keys, pending = split_storage(npu, pages, hk, hv, capacity, key, value)
    pending[0] = 999
    indices = torch.tensor([1, 2, 0, 4], dtype=torch.int32, device=npu)
    starts = torch.tensor([0, 8, 16, 24, 24], dtype=torch.int32, device=npu)
    inputs = model_inputs(npu, 24, hk, hv, key, value)
    output = torch.empty_like(inputs[-1])
    golden = state.cpu().double()
    table = address_table([state], [records], [keys])
    zero = torch.zeros_like(indices)
    flush = torch.zeros_like(indices)
    active = torch.full_like(indices, -1)
    active_count = torch.zeros(1, dtype=torch.int32, device=npu)
    prior = 0

    def verify():
        gdn_recoverssm_verify(
            *inputs,
            checkpoint_state=state,
            replay_cache=records,
            replay_keys=keys,
            query_start_loc=starts,
            state_indices=indices,
            spec_query_len=query,
            replay_capacity=capacity,
            pending_lens=pending,
            out=output,
        )

    def commit():
        gdn_recoverssm_commit(
            state,
            records,
            table,
            indices,
            flush,
            indices,
            zero,
            zero,
            spec_query_len=query,
            replay_capacity=capacity,
            replay_keys=keys,
            align_mode=False,
            flush_request_indices=active,
            flush_request_counts=active_count,
        )

    verify_graph = commit_graph = None
    if graph_mode:
        verify()
        commit()
        torch.npu.synchronize()
        verify_graph, commit_graph = torch.npu.NPUGraph(), torch.npu.NPUGraph()
        with torch.npu.graph(verify_graph):
            verify()
        with torch.npu.graph(commit_graph):
            commit()

    for step, accepted in enumerate((3, 3, 3, 6, 8)):
        for target, source in zip(inputs, model_inputs(npu, 24, hk, hv, key, value)):
            target.copy_(source)
        before_state, before_raw = state.clone(), raw.clone()
        prefix_records, prefix_keys = records[1:3, :, :prior].clone(), keys[1:3, :, :prior].clone()
        expected, history, expected_records = cpu_reference(inputs, golden, [0, 8, 16, 24, 24], [1, 2, 0, 4])
        verify() if verify_graph is None else verify_graph.replay()
        check_accuracy(output, expected, record_property, f"verify/step{step}")
        torch.testing.assert_close(state, before_state, atol=0, rtol=0)
        torch.testing.assert_close(records[1:3, :, :prior], prefix_records, atol=0, rtol=0)
        torch.testing.assert_close(keys[1:3, :, :prior], prefix_keys, atol=0, rtol=0)
        expected_raw = before_raw.clone()
        expected_record_view = expected_raw.as_strided(records.shape, records.stride(), records.storage_offset())
        expected_key_view = expected_raw.as_strided(keys.shape, keys.stride(), keys.storage_offset())
        for row, page in enumerate((1, 2)):
            actual_packed = torch.cat(
                (
                    records[page, :, prior : prior + query, :value],
                    keys[page, :, prior : prior + query].repeat_interleave(hv // hk, 0),
                    records[page, :, prior : prior + query, value:],
                ),
                dim=-1,
            )
            check_accuracy(actual_packed, expected_records[page], record_property, f"records/{step}/{page}")
            # Check all untouched allocation lanes exactly, including headers,
            # both kinds of head padding, page padding, null and zero-query rows.
            expected_record_view[page, :, prior : prior + query].copy_(records[page, :, prior : prior + query])
            expected_key_view[page, :, prior : prior + query].copy_(keys[page, :, prior : prior + query])
            golden[page] = history[row][accepted]
        torch.testing.assert_close(raw, expected_raw, atol=0, rtol=0, equal_nan=True)
        total = prior + accepted
        records[1:3, :, total:].fill_(float("nan"))
        keys[1:3, :, total:].fill_(float("nan"))
        do_flush = total >= 7
        flush.copy_(torch.tensor([total if do_flush else 0] * 2 + [0, 0], device=npu))
        active.fill_(-1)
        if do_flush:
            active[:2].copy_(torch.tensor([1, 0], device=npu))
        active_count.fill_(2 if do_flush else 0)
        before_commit = raw.clone()
        commit() if commit_graph is None else commit_graph.replay()
        torch.testing.assert_close(raw, before_commit, atol=0, rtol=0, equal_nan=True)
        if do_flush:
            check_accuracy(state[1:3], golden[1:3], record_property, f"flush/{step}")
            prior = 0
        else:
            torch.testing.assert_close(state, before_state, atol=0, rtol=0)
            prior = total
        pending[1:3] = prior
        torch.testing.assert_close(state[[0, 3, 4]], before_state[[0, 3, 4]], atol=0, rtol=0)


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("hk,hv,key,value", [(2, 6, 33, 47), (8, 24, 128, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_split_keys_gather_and_materialize(npu, record_property, graph_mode, hk, hv, key, value, dtype):
    pages, capacity = 5, 14
    state = torch.randn(pages, hv, value, key, device=npu) * 0.02
    raw, records, keys, pending = split_storage(npu, pages, hk, hv, capacity, key, value)
    inputs = model_inputs(npu, 18, hk, hv, key, value)
    _, history, reference = cpu_reference(inputs, state, [0, 6, 12, 18], [1, 2, 3])
    indices = torch.tensor([1, 2, 3, 4, 0, -1, 2], dtype=torch.int32, device=npu)
    initial = torch.tensor([True, True, True, False, True, True, True], device=npu)
    pending.copy_(torch.tensor([999, 0, 1, 6, 999], device=npu))
    for page, count in enumerate((0, 1, 6), 1):
        write_reference(records, keys, page, reference[page], count)

    def gather():
        return gather_gdn_pending_state(
            state,
            indices,
            initial,
            replay_state=records,
            replay_keys=keys,
            pending_lens=pending,
            spec_query_len=8,
            replay_capacity=capacity,
            output_dtype=dtype,
        )

    graph = None
    if graph_mode:
        gather()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = gather()
    for step, counts in enumerate(((0, 1, 6), (6, 0, 1), (1, 6, 0))):
        for page, count in enumerate(counts, 1):
            pending[page] = count
            records[page].fill_(float("nan"))
            keys[page].fill_(float("nan"))
            write_reference(records, keys, page, reference[page], count)
        before_state, before_raw = state.clone(), raw.clone()
        if graph is None:
            actual = gather()
        else:
            graph.replay()
            actual = captured
        expected = torch.zeros(indices.numel(), hv, value, key, dtype=torch.float64)
        for row, page in enumerate((1, 2, 3, 4, 0, -1, 2)):
            if 0 < page < 4:
                expected[row] = history[page - 1][counts[page - 1]]
        check_accuracy(actual, expected, record_property, f"gather/{step}")
        torch.testing.assert_close(state, before_state, atol=0, rtol=0)
        torch.testing.assert_close(raw, before_raw, atol=0, rtol=0, equal_nan=True)
        restored = state.clone()
        local_counts = pending.clone()
        materialize_gdn_pending_state(
            restored,
            records,
            local_counts,
            indices[:6],
            has_initial_state=initial[:6],
            spec_query_len=8,
            replay_capacity=capacity,
            replay_keys=keys,
        )
        for row, page in enumerate((1, 2, 3, 4, 0, -1, 2)):
            if 0 < page < 4:
                torch.testing.assert_close(actual[row], restored[page].to(dtype), atol=0, rtol=0)
        torch.testing.assert_close(local_counts, torch.tensor([999, 0, 0, 0, 0], dtype=torch.int32, device=npu))
        torch.testing.assert_close(raw, before_raw, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("hk,hv,key,value", [(2, 6, 33, 47), (8, 24, 128, 128)])
@torch.inference_mode()
def test_split_keys_compact_multilayer_boundary(npu, record_property, graph_mode, hk, hv, key, value):
    """Cross compact groups, skip poisoned inactive rows, and change graph counts."""
    batch, pages, layers, capacity = 130, 5, 2, 14
    states = [torch.randn(pages, hv, value, key, device=npu) * 0.02 for _ in range(layers)]
    allocations = [split_storage(npu, pages, hk, hv, capacity, key, value) for _ in range(layers)]
    records, keys = [x[1] for x in allocations], [x[2] for x in allocations]
    expected = []
    for layer in range(layers):
        inputs = model_inputs(npu, 14, hk, hv, key, value)
        _, histories, reference = cpu_reference(inputs, states[layer], [0, 14], [1])
        for page in (1, 3):
            states[layer][page].copy_(states[layer][1])
            write_reference(records[layer], keys[layer], page, reference[1], 14)
        expected.append(histories[0])
    originals = [x.clone() for x in states]
    raw_before = [x[0].clone() for x in allocations]
    sources = torch.full((batch,), -999, dtype=torch.int32, device=npu)
    finals = sources.clone()
    boundaries = sources.clone()
    lengths = sources.clone()
    boundary_lengths = sources.clone()
    for row, source, final in ((5, 1, 2), (129, 3, 4)):
        sources[row], finals[row], boundaries[row] = source, final, source
        lengths[row], boundary_lengths[row] = 14, 7
    active = torch.full_like(sources, -999)
    active[0], active[128] = 5, 129
    counts = torch.tensor([1, 1], dtype=torch.int32, device=npu)
    table = address_table(states, records, keys)

    def launch():
        gdn_recoverssm_commit(
            states[0],
            records[0],
            table,
            sources,
            lengths,
            finals,
            boundaries,
            boundary_lengths,
            spec_query_len=8,
            replay_capacity=capacity,
            replay_keys=keys[0],
            align_mode=True,
            flush_request_indices=active,
            flush_request_counts=counts,
        )

    graph = None
    if graph_mode:
        launch()
        for tensor, original in zip(states, originals):
            tensor.copy_(original)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            launch()
    for group_counts in ((0, 0), (1, 0), (0, 1), (1, 1)):
        counts.copy_(torch.tensor(group_counts, device=npu))
        for tensor, original in zip(states, originals):
            tensor.copy_(original)
        launch() if graph is None else graph.replay()
        for layer, state in enumerate(states):
            for group, source, final in ((0, 1, 2), (1, 3, 4)):
                if group_counts[group]:
                    check_accuracy(state[source], expected[layer][7], record_property, f"boundary/{layer}/{group}")
                    check_accuracy(state[final], expected[layer][14], record_property, f"final/{layer}/{group}")
                else:
                    torch.testing.assert_close(
                        state[[source, final]], originals[layer][[source, final]], atol=0, rtol=0
                    )
            torch.testing.assert_close(state[0], originals[layer][0], atol=0, rtol=0)
            torch.testing.assert_close(allocations[layer][0], raw_before[layer], atol=0, rtol=0, equal_nan=True)
