# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU wrapper contracts for cumulative, paged GDN replay."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton.gdn import gdn_recoverssm_commit as commit_module
from vllm_ascend.ops.triton.gdn import gdn_recoverssm_verify as verify_module


class RecordingKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.calls.append((grid, kwargs))

        return launch


@pytest.fixture
def kernels(monkeypatch):
    triton = SimpleNamespace(next_power_of_2=lambda x: 1 << (x - 1).bit_length(), cdiv=lambda x, y: (x + y - 1) // y)
    verify = RecordingKernel()
    ordinary, grouped = RecordingKernel(), RecordingKernel()
    monkeypatch.setattr(verify_module, "triton", triton)
    monkeypatch.setattr(commit_module, "triton", triton)
    monkeypatch.setattr(verify_module, "is_950", lambda: False)
    monkeypatch.setattr(commit_module, "is_950", lambda: False)
    monkeypatch.setattr(commit_module, "get_ub_size_bytes", lambda: 192 * 1024)
    monkeypatch.setattr(commit_module, "get_vectorcore_num", lambda: 40)
    monkeypatch.setattr(verify_module, "_gdn_recoverssm_verify_kernel", verify)
    monkeypatch.setattr(commit_module, "_commit_gdn_state_kernel", ordinary)
    monkeypatch.setattr(commit_module, "_commit_gdn_state_grouped_kernel", grouped)
    return verify, ordinary, grouped


def verify_arguments(*, capacity=14, dtype=torch.float32):
    pages, hk, hv, dim, query_len = 4, 2, 6, 4, 8
    query = torch.zeros(1, query_len, hk, dim, dtype=torch.bfloat16)
    values = torch.zeros(1, query_len, hv, dim, dtype=torch.bfloat16)
    storage = torch.zeros(pages, hv, capacity * (2 * dim + 1) + 2)
    records = storage[..., :-2].unflatten(-1, (capacity, 2 * dim + 1))
    return {
        "A_log": torch.zeros(hv),
        "a": torch.zeros(query_len, hv),
        "b": torch.zeros(query_len, hv),
        "dt_bias": torch.zeros(hv),
        "q": query,
        "k": query,
        "v": values,
        "checkpoint_state": torch.zeros(pages, hv, dim, dim, dtype=dtype),
        "replay_cache": records,
        "query_start_loc": torch.tensor([0, query_len], dtype=torch.int32),
        "state_indices": torch.tensor([2], dtype=torch.int32),
        "spec_query_len": query_len,
    }


def test_verify_passes_dynamic_page_counts_and_preserves_strides(kernels):
    verify, _, _ = kernels
    arguments = verify_arguments()
    pending = torch.zeros(4, 8, dtype=torch.int32)[:, 0]
    verify_module.gdn_recoverssm_verify(**arguments, pending_lens=pending, replay_capacity=14)
    _, call = verify.calls[-1]
    assert call["pending_lens_ptr"] is pending
    assert call["stride_pending_lens"] == 8
    assert call["replay_strides"] == arguments["replay_cache"].stride()
    assert call["HAS_PENDING"]
    assert call["SPEC_QUERY_LEN"] == 8
    assert call["REPLAY_CAPACITY"] == 14
    pending[2] = 6
    verify_module.gdn_recoverssm_verify(**arguments, pending_lens=pending, replay_capacity=14)
    assert verify.calls[-1][0] == verify.calls[0][0]
    for name in ("HAS_PENDING", "SPEC_QUERY_LEN", "REPLAY_CAPACITY", "replay_strides", "stride_pending_lens"):
        assert verify.calls[-1][1][name] == call[name]


def test_verify_keeps_bf16_immediate_mode(kernels):
    verify, _, _ = kernels
    arguments = verify_arguments(capacity=8, dtype=torch.bfloat16)
    verify_module.gdn_recoverssm_verify(**arguments)
    _, call = verify.calls[-1]
    assert not call["HAS_PENDING"]
    assert call["pending_lens_ptr"] is None
    assert call["REPLAY_CAPACITY"] == 8
    with pytest.raises(ValueError, match="requires FP32"):
        verify_module.gdn_recoverssm_verify(**arguments, pending_lens=torch.zeros(4, dtype=torch.int32))


@pytest.mark.parametrize(
    "pending", [torch.zeros(3, dtype=torch.int32), torch.zeros(4), torch.zeros(1, dtype=torch.int32).expand(4)]
)
def test_verify_rejects_incompatible_page_metadata(kernels, pending):
    with pytest.raises(ValueError, match="pending lengths"):
        verify_module.gdn_recoverssm_verify(**verify_arguments(), pending_lens=pending, replay_capacity=14)


@pytest.mark.parametrize("is_a5", [False, True])
def test_commit_uses_cumulative_capacity_for_both_dispatches(kernels, monkeypatch, is_a5):
    _, ordinary, grouped = kernels
    monkeypatch.setattr(commit_module, "is_950", lambda: is_a5)
    state = torch.zeros(4, 2, 128, 128)
    replay = torch.zeros(4, 2, 14, 257)
    one = torch.ones(1, dtype=torch.int32)
    commit_module.gdn_recoverssm_commit(
        state,
        replay,
        torch.zeros(2, 2, 1, dtype=torch.int64),
        one,
        one * 14,
        one,
        one,
        one * 7,
        spec_query_len=8,
        replay_capacity=14,
        align_mode=True,
    )
    calls = grouped.calls if is_a5 else ordinary.calls
    assert len(calls) == 1
    assert calls[0][1]["SPEC_QUERY_LEN"] == 14
    assert calls[0][1]["ALIGN_MODE"]


def test_capacity_is_explicit_and_covers_the_query(kernels):
    arguments = verify_arguments()
    with pytest.raises(ValueError, match="incompatible shape"):
        verify_module.gdn_recoverssm_verify(**arguments)
    with pytest.raises(ValueError, match="cover the speculative window"):
        verify_module.gdn_recoverssm_verify(**arguments, replay_capacity=6)


def test_materialize_passes_initial_mask_then_clears_all_selected_headers(kernels, monkeypatch):
    materialize, clear = RecordingKernel(), RecordingKernel()
    monkeypatch.setattr(commit_module, "_materialize_gdn_pending_state_kernel", materialize)
    monkeypatch.setattr(commit_module, "_clear_gdn_pending_lens_kernel", clear)
    arguments = verify_arguments()
    pending = torch.zeros(4, 8, dtype=torch.int32)[:, 0]
    initial = torch.tensor([False])
    indices = arguments["state_indices"]
    commit_module.materialize_gdn_pending_state(
        arguments["checkpoint_state"],
        arguments["replay_cache"],
        pending,
        indices,
        spec_query_len=8,
        replay_capacity=14,
        has_initial_state=initial,
    )
    assert materialize.calls[0][1]["has_initial_state_ptr"] is initial
    assert materialize.calls[0][1]["HAS_INITIAL_STATE_MASK"]
    assert materialize.calls[0][1]["MAX_PENDING"] == 6
    assert clear.calls[0][1]["state_indices_ptr"] is indices
    assert clear.calls[0][1]["pending_lens_ptr"] is pending
    assert clear.calls[0][1]["stride_pending_lens"] == 8
    assert not clear.calls[0][1]["HAS_VALID_OFFSETS"]
    offsets = torch.tensor([1])
    commit_module.reset_gdn_pending_state(pending, indices, valid_offsets=offsets)
    assert clear.calls[1][1]["valid_offsets_ptr"] is offsets
    assert clear.calls[1][1]["HAS_VALID_OFFSETS"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_gather_restores_into_output_in_one_launch(kernels, monkeypatch, dtype):
    gather, materialize, clear = RecordingKernel(), RecordingKernel(), RecordingKernel()
    monkeypatch.setattr(commit_module, "_gather_gdn_pending_state_kernel", gather)
    monkeypatch.setattr(commit_module, "_materialize_gdn_pending_state_kernel", materialize)
    monkeypatch.setattr(commit_module, "_clear_gdn_pending_lens_kernel", clear)
    arguments = verify_arguments()
    state, records = arguments["checkpoint_state"], arguments["replay_cache"]
    counts = torch.zeros(4, 8, dtype=torch.int32)[:, 0]
    indices = torch.tensor([2, -99, 2, -99], dtype=torch.int32)[::2]
    initial = torch.tensor([True, False, False, False])[::2]
    for pending in (0, 6):
        counts[2] = pending
        output = commit_module.gather_gdn_pending_state(
            state,
            indices,
            initial,
            replay_state=records,
            pending_lens=counts,
            spec_query_len=8,
            replay_capacity=14,
            output_dtype=dtype,
        )
        assert output.shape == (2, *state.shape[1:])
        assert output.dtype == dtype and output.is_contiguous()
        assert output.data_ptr() != state.data_ptr()
        _, call = gather.calls[-1]
        assert call["out_ptr"] is output
        assert call["state_ptr"] is state
        assert call["replay_ptr"] is records
        assert call["pending_lens_ptr"] is counts
        assert call["replay_strides"] == records.stride()
        assert call["stride_pending_lens"] == 8
        assert call["stride_state_indices"] == call["stride_has_initial_state"] == 2
        assert call["MAX_PENDING"] == 6
    assert len(gather.calls) == 2
    assert gather.calls[0][0] == gather.calls[1][0]
    assert not materialize.calls and not clear.calls


@pytest.mark.parametrize(
    "override,error",
    [
        ({"has_initial_state": torch.ones(1)}, "boolean vector"),
        ({"has_initial_state": torch.ones(2, dtype=torch.bool)}, "boolean vector"),
        ({"pending_lens": torch.zeros(4)}, "integer vector"),
        ({"pending_lens": torch.zeros(1, dtype=torch.int32).expand(4)}, "positive strides"),
        ({"output_dtype": torch.float16}, "FP32 or BF16"),
    ],
)
def test_prefill_gather_rejects_invalid_metadata(kernels, override, error):
    arguments = verify_arguments()
    kwargs = dict(
        checkpoints=arguments["checkpoint_state"],
        state_indices=arguments["state_indices"],
        has_initial_state=torch.ones(1, dtype=torch.bool),
        replay_state=arguments["replay_cache"],
        pending_lens=torch.zeros(4, dtype=torch.int32),
        spec_query_len=8,
        replay_capacity=14,
    )
    kwargs.update(override)
    with pytest.raises(ValueError, match=error):
        commit_module.gather_gdn_pending_state(**kwargs)


def test_prefill_gather_empty_rows_do_not_launch(kernels, monkeypatch):
    gather = RecordingKernel()
    monkeypatch.setattr(commit_module, "_gather_gdn_pending_state_kernel", gather)
    arguments = verify_arguments()
    output = commit_module.gather_gdn_pending_state(
        arguments["checkpoint_state"],
        torch.empty(0, dtype=torch.int32),
        torch.empty(0, dtype=torch.bool),
        replay_state=arguments["replay_cache"],
        pending_lens=torch.zeros(4, dtype=torch.int32),
        spec_query_len=8,
        replay_capacity=14,
    )
    assert output.shape == (0, 6, 4, 4)
    assert not gather.calls


def split_verify_arguments():
    arguments = verify_arguments()
    # Preserve padding between heads/pages in both independent views.
    storage = torch.zeros(4, 6, 14 * 5 + 3)
    arguments["replay_cache"] = storage[..., :-3].unflatten(-1, (14, 5))
    keys = torch.zeros(4, 2, 14 * 4 + 8)
    arguments["replay_keys"] = keys[..., :-8].unflatten(-1, (14, 4))
    arguments["replay_capacity"] = 14
    return arguments


def test_verify_split_keys_uses_key_heads_and_physical_strides(kernels):
    verify, _, _ = kernels
    arguments = split_verify_arguments()
    verify_module.gdn_recoverssm_verify(**arguments, pending_lens=torch.zeros(4, dtype=torch.int32))
    _, call = verify.calls[-1]
    assert call["SPLIT_KEYS"]
    assert call["NUM_KEY_HEADS"] == 2 and call["NUM_VALUE_HEADS"] == 6
    assert call["replay_keys_ptr"] is arguments["replay_keys"]
    assert call["replay_key_strides"] == arguments["replay_keys"].stride()
    assert call["replay_strides"] == arguments["replay_cache"].stride()


@pytest.mark.parametrize(
    "shape,dtype,error",
    [
        ((4, 2, 13, 4), torch.float32, "incompatible shape"),
        ((3, 2, 14, 4), torch.float32, "incompatible shape"),
        ((4, 4, 14, 4), torch.float32, "integral GQA"),
        ((4, 3, 14, 4), torch.float32, "input key-head count"),
        ((4, 2, 14, 4), torch.bfloat16, "FP32"),
    ],
)
def test_verify_rejects_invalid_split_keys(kernels, shape, dtype, error):
    arguments = split_verify_arguments()
    arguments["replay_keys"] = torch.zeros(shape, dtype=dtype)
    with pytest.raises(ValueError, match=error):
        verify_module.gdn_recoverssm_verify(**arguments)


@pytest.mark.parametrize("is_a5", [False, True])
def test_commit_compacts_requests_without_reading_device_counts(kernels, monkeypatch, is_a5):
    _, ordinary, grouped = kernels
    monkeypatch.setattr(commit_module, "is_950", lambda: is_a5)
    # Any host inspection of device scalar metadata would break graph replay.
    monkeypatch.setattr(torch.Tensor, "item", lambda self: pytest.fail("host scalar read"))
    state = torch.zeros(4, 6, 128, 128)
    records = torch.zeros(4, 6, 14, 129)
    keys = torch.zeros(4, 2, 14, 128)
    table = torch.zeros(3, 2, 2, dtype=torch.int64)
    rows = torch.ones(129, dtype=torch.int32)
    compact = torch.zeros_like(rows)
    counts = torch.zeros(2, dtype=torch.int32)
    kernel = grouped if is_a5 else ordinary
    for count in (0, 1, 128):
        counts[0] = count
        commit_module.gdn_recoverssm_commit(
            state,
            records,
            table,
            rows,
            rows * 7,
            rows,
            rows * 0,
            rows * 0,
            spec_query_len=8,
            replay_capacity=14,
            align_mode=True,
            replay_keys=keys,
            flush_request_indices=compact,
            flush_request_counts=counts,
        )
        grid, call = kernel.calls[-1]
        assert grid == (80,)
        assert call["COMPACT_FLUSH"] and call["WORKERS_PER_GROUP"] == 40
        assert call["flush_request_indices_ptr"] is compact
        assert call["flush_request_counts_ptr"] is counts
        assert call["replay_keys_ref_ptr"] is keys
        assert call["NUM_KEY_HEADS"] == 2 and call["SPLIT_KEYS"]
        assert call["key_base_addrs_ptr"].data_ptr() == table[2, 0].data_ptr()
        assert call["key_block_strides_ptr"].data_ptr() == table[2, 1].data_ptr()
    assert len(kernel.calls) == 3


@pytest.mark.parametrize("operation", ["gather", "materialize"])
def test_pending_reconstruction_uses_shared_key_view(kernels, monkeypatch, operation):
    gather, materialize, clear = RecordingKernel(), RecordingKernel(), RecordingKernel()
    monkeypatch.setattr(commit_module, "_gather_gdn_pending_state_kernel", gather)
    monkeypatch.setattr(commit_module, "_materialize_gdn_pending_state_kernel", materialize)
    monkeypatch.setattr(commit_module, "_clear_gdn_pending_lens_kernel", clear)
    arguments = split_verify_arguments()
    kwargs = dict(
        spec_query_len=8,
        replay_capacity=14,
        replay_keys=arguments["replay_keys"],
    )
    pending = torch.zeros(4, dtype=torch.int32)
    if operation == "gather":
        commit_module.gather_gdn_pending_state(
            arguments["checkpoint_state"],
            arguments["state_indices"],
            torch.ones(1, dtype=torch.bool),
            replay_state=arguments["replay_cache"],
            pending_lens=pending,
            **kwargs,
        )
        _, call = gather.calls[0]
        assert not clear.calls
    else:
        commit_module.materialize_gdn_pending_state(
            arguments["checkpoint_state"],
            arguments["replay_cache"],
            pending,
            arguments["state_indices"],
            **kwargs,
        )
        _, call = materialize.calls[0]
        assert len(clear.calls) == 1
    assert call["replay_keys_ptr"] is arguments["replay_keys"]
    assert call["key_strides"] == arguments["replay_keys"].stride()
    assert call["NUM_KEY_HEADS"] == 2 and call["SPLIT_KEYS"]


def compact_commit_arguments(batch=1):
    arguments = split_verify_arguments()
    rows = torch.ones(batch, dtype=torch.int32)
    return dict(
        state=arguments["checkpoint_state"],
        replay=arguments["replay_cache"],
        replay_keys=arguments["replay_keys"],
        state_commit_cache_address_stride_table=torch.zeros(3, 2, 1, dtype=torch.int64),
        state_indices=rows,
        commit_lens=rows * 7,
        final_state_indices=rows,
        boundary_state_indices=rows * 0,
        boundary_recovery_lens=rows * 0,
        spec_query_len=8,
        replay_capacity=14,
        align_mode=False,
        flush_request_indices=torch.zeros(batch, dtype=torch.int32),
        flush_request_counts=torch.zeros((batch + 127) // 128, dtype=torch.int32),
    )


def test_compact_commit_caps_workers_for_small_batches(kernels):
    _, ordinary, _ = kernels
    gdn_arguments = compact_commit_arguments()
    commit_module.gdn_recoverssm_commit(**gdn_arguments)
    grid, call = ordinary.calls[-1]
    assert grid == (6,) and call["WORKERS_PER_GROUP"] == 6
    commit_module.gdn_recoverssm_commit(**compact_commit_arguments(batch=0))
    assert len(ordinary.calls) == 1


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"flush_request_counts": None}, "supplied together"),
        ({"flush_request_counts": torch.zeros(2, dtype=torch.int32)}, "contiguous integer"),
        ({"flush_request_indices": torch.zeros(1)}, "contiguous integer"),
        ({"state_commit_cache_address_stride_table": torch.zeros(2, 2, 1, dtype=torch.int64)}, "address table"),
    ],
)
def test_compact_commit_rejects_incompatible_metadata(kernels, overrides, error):
    arguments = compact_commit_arguments()
    arguments.update(overrides)
    with pytest.raises(ValueError, match=error):
        commit_module.gdn_recoverssm_commit(**arguments)
