# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page ownership, capacity and aliasing for deferred GDN replay storage."""

import pytest
import torch

from vllm_ascend.models.gdn_replay_layout import GDNReplayLayout


@pytest.mark.parametrize(
    "num_value_heads,state_bytes,kv_token_bytes,component_bytes,expected_page_bytes,expected_padding",
    [
        pytest.param(16, 1130496, 1024, 173088, 1310720, 7136, id="qwen35b-tp2"),
        pytest.param(24, 1675264, 2048, 230944, 2097152, 190944, id="qwen27b-tp2"),
    ],
)
def test_compact_gqa_records_fit_immediate_replay_page(
    num_value_heads, state_bytes, kv_token_bytes, component_bytes, expected_page_bytes, expected_padding
):
    layout = GDNReplayLayout(num_value_heads, 7, 128, 128, 8)
    assert (layout.query_len, layout.flush_threshold, layout.capacity) == (8, 7, 14)
    assert layout.record_head_stride_bytes == 7232
    assert layout.key_head_stride_bytes == 7168
    assert layout.storage_shape == (component_bytes // 4,)
    kernel_page_bytes = 128 * kv_token_bytes
    page_bytes = ((state_bytes + component_bytes + kernel_page_bytes - 1) // kernel_page_bytes) * kernel_page_bytes
    immediate_bytes = num_value_heads * layout.query_len * 257 * 4
    immediate_page = ((state_bytes + immediate_bytes + kernel_page_bytes - 1) // kernel_page_bytes) * kernel_page_bytes
    assert page_bytes == immediate_page == expected_page_bytes
    assert page_bytes - state_bytes - component_bytes == expected_padding


@pytest.mark.parametrize("num_spec", [1, 2, 7, 8, 15])
def test_pending_prefix_and_full_verify_window_fit(num_spec):
    layout = GDNReplayLayout(24, num_spec, 128, 128, 8)
    for pending in range(layout.flush_threshold):
        assert pending + layout.query_len <= layout.capacity
        for accepted in range(layout.query_len + 1):
            total = pending + accepted
            after = 0 if total >= layout.flush_threshold else total
            assert 0 <= after < layout.flush_threshold


@pytest.mark.parametrize(
    "shape",
    [(0, 7, 128, 128, 8), (24, 0, 128, 128, 8), (24, 7, 0, 128, 8), (24, 7, 128, -1, 8), (24, 7, 128, 128, 0)],
)
def test_layout_rejects_nonpositive_geometry(shape):
    with pytest.raises(ValueError, match="must be positive"):
        GDNReplayLayout(*shape)


@pytest.mark.parametrize("num_value_heads,num_key_heads", [(3, 2), (2, 4)])
def test_layout_rejects_nonintegral_gqa(num_value_heads, num_key_heads):
    with pytest.raises(ValueError, match="integral GQA"):
        GDNReplayLayout(num_value_heads, 7, 128, 128, num_key_heads)


@pytest.mark.parametrize("num_spec,key_dim,value_dim", [(7, 128, 128), (2, 7, 9), (1, 1, 1)])
@pytest.mark.parametrize("num_key_heads", [1, 3])
def test_unpack_preserves_page_offset_and_all_padding(num_spec, key_dim, value_dim, num_key_heads):
    layout = GDNReplayLayout(3, num_spec, value_dim, key_dim, num_key_heads)
    prefix = 16
    page_stride = layout.storage_elements + 32
    backing = torch.full((prefix + 3 * page_stride,), -123.0, dtype=torch.float32)
    original = backing.view(torch.int32).clone()
    storage = torch.as_strided(backing, (3, layout.storage_elements), (page_stride, 1), storage_offset=prefix)
    pending, records, keys = layout.unpack(storage)

    assert pending.shape == (3,) and pending.dtype == torch.int32
    assert records.shape == (3, 3, layout.capacity, layout.record_width)
    assert records.stride() == (page_stride, layout.record_head_stride_elements, layout.record_width, 1)
    assert keys.shape == (3, num_key_heads, layout.capacity, key_dim)
    assert keys.stride() == (page_stride, layout.key_head_stride_elements, key_dim, 1)
    pending[1] = num_spec - 1
    records[1].fill_(5.0)
    keys[1].fill_(7.0)

    expected = original.clone()
    expected[prefix + page_stride] = num_spec - 1
    record_bits = torch.tensor(5.0, dtype=torch.float32).view(torch.int32)
    for head in range(3):
        start = prefix + page_stride + layout.records_offset_elements + head * layout.record_head_stride_elements
        expected[start : start + layout.capacity * layout.record_width] = record_bits
    key_bits = torch.tensor(7.0, dtype=torch.float32).view(torch.int32)
    for head in range(num_key_heads):
        start = prefix + page_stride + layout.keys_offset_elements + head * layout.key_head_stride_elements
        expected[start : start + layout.capacity * key_dim] = key_bits
    torch.testing.assert_close(backing.view(torch.int32), expected, rtol=0, atol=0)
    assert pending.data_ptr() == storage.data_ptr()
    assert records.data_ptr() == storage.data_ptr() + 32
    assert keys.data_ptr() == storage.data_ptr() + 4 * layout.keys_offset_elements
    assert keys.data_ptr() % 32 == 0


def test_unpack_rejects_wrong_storage_without_touching_memory():
    layout = GDNReplayLayout(3, 7, 128, 128, 1)
    with pytest.raises(ValueError, match="two-dimensional FP32"):
        layout.unpack(torch.zeros(2, layout.storage_elements, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="incompatible page geometry"):
        layout.unpack(torch.zeros(2, layout.storage_elements - 1))
    with pytest.raises(ValueError, match="must not overlap"):
        layout.unpack(torch.zeros(1, layout.storage_elements).expand(2, -1))
