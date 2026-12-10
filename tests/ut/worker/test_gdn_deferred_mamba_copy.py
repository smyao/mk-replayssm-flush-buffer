# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import get_conv_copy_spec, get_temporal_copy_spec
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from vllm_ascend.models.gdn_replay_layout import GDNReplayLayout
from vllm_ascend.ops.triton.mamba.precopy import (
    GDN_STATE_KIND_CHECKPOINT,
    GDN_STATE_KIND_NONE,
    GDN_STATE_KIND_REPLAY,
)
from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace
from vllm_ascend.worker.v2.model_states import mamba_hybrid
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


@pytest.fixture
def copy_state(monkeypatch):
    gdn_type = MambaAttentionBackendEnum.GDN_ATTN
    conv_type = MambaAttentionBackendEnum.SHORT_CONV
    model_copy_funcs = {
        gdn_type: (get_conv_copy_spec, get_temporal_copy_spec),
        conv_type: (get_conv_copy_spec,),
    }
    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state._align_mode = True
    state._use_flashinfer_replayssm = False
    state._mamba_ctx = None
    state._mamba_state_copy_funcs = None
    state._layer_state_ranges = None
    state._gdn_replay_precopy = None
    state.max_num_reqs = 4
    state.device = torch.device("cpu")
    state.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    state.model = SimpleNamespace(get_mamba_state_copy_funcs=Mock(return_value=model_copy_funcs))
    monkeypatch.setattr(mamba_hybrid, "use_gdn_deferred_flush", lambda config: True)
    monkeypatch.setattr(
        mamba_hybrid,
        "get_mamba_groups",
        lambda config: [SimpleNamespace(mamba_type=gdn_type), SimpleNamespace(mamba_type=conv_type)],
    )
    monkeypatch.setattr(mamba_hybrid, "validate_mamba_state_copy_funcs", Mock())
    return state, model_copy_funcs


def _assert_deferred_copy_funcs(state, original):
    gdn_type = MambaAttentionBackendEnum.GDN_ATTN
    assert state._mamba_state_copy_funcs[gdn_type] == (
        get_conv_copy_spec,
        get_temporal_copy_spec,
        get_temporal_copy_spec,
    )
    # Model-level defaults may also be used by other workers or configurations.
    assert len(original[gdn_type]) == 2
    assert (
        state._mamba_state_copy_funcs[MambaAttentionBackendEnum.SHORT_CONV]
        is original[MambaAttentionBackendEnum.SHORT_CONV]
    )


def test_initialize_installs_pending_record_copy_before_context_allocation(copy_state, monkeypatch):
    state, original = copy_state
    kv_cache_config, block_tables = object(), object()

    def initialize_upstream(self, config, tables):
        assert self is state
        assert config is kv_cache_config
        assert tables is block_tables
        _assert_deferred_copy_funcs(state, original)

    monkeypatch.setattr(MambaHybridModelState, "initialize_kv_cache", initialize_upstream)
    state.initialize_kv_cache(kv_cache_config, block_tables)
    # Reinitialization must not append another descriptor.
    state.initialize_kv_cache(kv_cache_config, block_tables)
    state.model.get_mamba_state_copy_funcs.assert_called_once()
    mamba_hybrid.validate_mamba_state_copy_funcs.assert_called_once()


def test_lazy_context_includes_pending_records_and_keeps_persistent_tables(copy_state, monkeypatch):
    state, original = copy_state
    ctx = Mock(is_initialized=False)
    create = Mock(return_value=ctx)
    monkeypatch.setattr(state, "_ensure_gdn_replay_precopy", Mock())
    monkeypatch.setattr(mamba_hybrid.MambaSpecDecodeGPUContext, "create", create)
    block_table = torch.zeros((4, 3), dtype=torch.int32)
    kv_cache_config = object()

    assert state._ensure_align_ctx(kv_cache_config, [0], (block_table,)) is ctx
    _assert_deferred_copy_funcs(state, original)
    assert create.call_args.kwargs["copy_funcs"] is state._mamba_state_copy_funcs
    ctx.initialize_from_forward_context.assert_called_once_with(
        kv_cache_config,
        state.vllm_config.compilation_config.static_forward_context,
        state._mamba_state_copy_funcs,
        [block_table],
    )
    ctx.is_initialized = True
    assert state._ensure_align_ctx(kv_cache_config, [0], (torch.ones_like(block_table),)) is ctx
    create.assert_called_once()
    ctx.initialize_from_forward_context.assert_called_once()


def test_non_align_model_does_not_require_a_copy_context(copy_state, monkeypatch):
    state, _ = copy_state
    state._align_mode = False
    state._use_flashinfer_replayssm = False
    # Upstream only creates this attribute for align or ReplaySSM trackers.
    del state._mamba_ctx
    monkeypatch.setattr(MambaHybridModelState, "initialize_kv_cache", Mock())
    state.initialize_kv_cache(object(), object())
    assert state._gdn_replay_precopy is None
    state.model.get_mamba_state_copy_funcs.assert_not_called()


def test_deferred_copy_ranges_include_third_component(copy_state, monkeypatch):
    state, _ = copy_state
    gdn = SimpleNamespace(mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    conv = SimpleNamespace(mamba_type=MambaAttentionBackendEnum.SHORT_CONV)
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["gdn.0", "gdn.1"], kv_cache_spec=gdn),
            SimpleNamespace(layer_names=["conv.0"], kv_cache_spec=conv),
        ]
    )
    state._mamba_spec = gdn
    state._mamba_group_ids = [0, 1]
    state._ensure_mamba_state_copy_funcs(config)
    monkeypatch.setattr(mamba_hybrid.mamba_utils, "_get_mamba_spec_for_layer", lambda group, name: group.kv_cache_spec)
    assert state._get_layer_state_ranges(config) == {"gdn.0": (0, 3), "gdn.1": (3, 6), "conv.0": (6, 7)}


def test_disabled_deferred_flush_preserves_existing_copy_prefix(copy_state, monkeypatch):
    state, original = copy_state
    monkeypatch.setattr(mamba_hybrid, "use_gdn_deferred_flush", lambda config: False)
    state._ensure_mamba_state_copy_funcs(object())
    assert state._mamba_state_copy_funcs is original
    assert len(state._mamba_state_copy_funcs[MambaAttentionBackendEnum.GDN_ATTN]) == 2


def test_flat_pending_component_descriptor_copies_header_records_and_head_padding():
    # Components are views into padded physical KV pages, not a contiguous
    # [num_pages, component_size] allocation. Copy only the component payload.
    backing = torch.zeros((3, 128), dtype=torch.float32)
    replay = backing[:, 32:96]
    replay[1] = torch.arange(64, dtype=torch.float32)
    descriptor = get_temporal_copy_spec(replay, [1, 2], 0, 1)
    assert descriptor.start_addr == replay[1].data_ptr()
    assert descriptor.num_elements == replay.shape[1]
    assert descriptor.num_elements < replay.stride(0)


def test_prefix_copy_on_write_preserves_the_complete_deferred_state():
    layout = GDNReplayLayout(num_value_heads=2, num_speculative_tokens=7, value_dim=4, key_dim=4, num_key_heads=1)
    backing = torch.zeros((3, 64 + layout.storage_elements))
    conv = backing[:, :12].view(3, 3, 4)
    checkpoint = backing[:, 16:48].view(3, 2, 4, 4)
    replay = backing[:, 64:]
    pending, records, keys = layout.unpack(replay)
    conv[1].fill_(2)
    checkpoint[1].fill_(3)
    pending[1] = 6
    records[1].fill_(4)
    keys[1].fill_(5)

    copy_kv_cache_blocks_inplace(
        [(conv, checkpoint, replay)],
        3,
        [SimpleNamespace(src_block_id=1, dst_block_id=2)],
    )

    torch.testing.assert_close(conv[2], conv[1])
    torch.testing.assert_close(checkpoint[2], checkpoint[1])
    torch.testing.assert_close(replay[2].view(torch.int32), replay[1].view(torch.int32))
    assert pending.tolist() == [0, 6, 6]
    # A new request may overwrite its candidate records without changing the
    # shared prefix page or its accepted pending record count.
    records[2].zero_()
    keys[2].zero_()
    pending[2] = 0
    assert pending[1] == 6
    assert torch.all(records[1] == 4)
    assert torch.all(keys[1] == 5)


def _bind_precopy_layers(state, monkeypatch):
    layout = GDNReplayLayout(4, 7, 5, 3, 2)
    gdn = SimpleNamespace(mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    conv = SimpleNamespace(mamba_type=MambaAttentionBackendEnum.SHORT_CONV)
    groups = [
        SimpleNamespace(layer_names=["conv.0"], kv_cache_spec=conv),
        SimpleNamespace(layer_names=["gdn.0", "gdn.1"], kv_cache_spec=gdn),
    ]
    config = SimpleNamespace(kv_cache_groups=groups)
    state._ensure_mamba_state_copy_funcs(config)
    monkeypatch.setattr(mamba_hybrid.mamba_utils, "_get_mamba_spec_for_layer", lambda group, name: group.kv_cache_spec)
    forward_context = state.vllm_config.compilation_config.static_forward_context
    forward_context["conv.0"] = SimpleNamespace()
    for name in groups[1].layer_names:
        backing = torch.empty((3, layout.storage_elements + 64))
        forward_context[name] = SimpleNamespace(
            _gdn_replay_layout=layout,
            kv_cache=(None, None, backing[:, 32 : 32 + layout.storage_elements]),
        )
    ctx = SimpleNamespace(mamba_group_ids=[0, 1], num_states=7, is_initialized=True)
    return config, ctx, layout


def test_precopy_metadata_matches_upstream_state_order_and_reuses_mask(copy_state, monkeypatch):
    state, _ = copy_state
    config, ctx, layout = _bind_precopy_layers(state, monkeypatch)
    state._ensure_gdn_replay_precopy(ctx, config)
    replay = state._gdn_replay_precopy
    assert replay.state_kinds.tolist() == [
        GDN_STATE_KIND_NONE,
        GDN_STATE_KIND_NONE,
        GDN_STATE_KIND_CHECKPOINT,
        GDN_STATE_KIND_REPLAY,
        GDN_STATE_KIND_NONE,
        GDN_STATE_KIND_CHECKPOINT,
        GDN_STATE_KIND_REPLAY,
    ]
    assert replay.geometry == (
        7,
        4,
        2,
        6,
        3,
        layout.records_offset_elements,
        layout.record_head_stride_elements,
        layout.keys_offset_elements,
        layout.key_head_stride_elements,
    )
    # No metadata tensor or address table is rebuilt on a subsequent step.
    state._ensure_gdn_replay_precopy(ctx, config)
    assert state._gdn_replay_precopy is replay
    # A replacement cache context must receive its own metadata lifetime.
    replacement = SimpleNamespace(**vars(ctx))
    state._ensure_gdn_replay_precopy(replacement, config)
    assert state._gdn_replay_precopy.ctx is replacement
    assert state._gdn_replay_precopy.state_kinds.data_ptr() != replay.state_kinds.data_ptr()


@pytest.mark.parametrize("bad_binding", ["state_count", "geometry", "storage"])
def test_precopy_rejects_incompatible_bound_context(copy_state, monkeypatch, bad_binding):
    state, _ = copy_state
    config, ctx, _ = _bind_precopy_layers(state, monkeypatch)
    layer = state.vllm_config.compilation_config.static_forward_context["gdn.1"]
    if bad_binding == "state_count":
        ctx.num_states += 1
    elif bad_binding == "geometry":
        layer._gdn_replay_layout = GDNReplayLayout(4, 6, 5, 3, 2)
    else:
        layer.kv_cache = (None, None, torch.empty((3, 4)))
    with pytest.raises(ValueError):
        state._ensure_gdn_replay_precopy(ctx, config)


@pytest.mark.parametrize("state_range", [None, (1, 4)])
def test_deferred_precopy_uses_one_existing_launch_with_persistent_metadata(copy_state, monkeypatch, state_range):
    state, _ = copy_state
    config, ctx, _ = _bind_precopy_layers(state, monkeypatch)
    state._ensure_gdn_replay_precopy(ctx, config)
    for name in (
        "state_base_addrs",
        "state_block_strides",
        "state_elem_sizes",
        "state_inner_sizes",
        "state_conv_widths",
        "state_group_indices",
        "state_dim_row_count",
        "state_dim_row_stride",
    ):
        setattr(ctx, name, torch.arange(ctx.num_states))
    ctx.block_table_ptrs = torch.tensor([100, 200])
    ctx.block_table_stride_req = 8
    ctx.replayssm = None
    ctx.run_fused_precopy = Mock()
    state._mamba_state_idx_gpu = torch.zeros(4, dtype=torch.int32)
    state._mamba_src_col_gpu = torch.zeros(4, dtype=torch.int32)
    state._mamba_src_off_gpu = torch.zeros(4, dtype=torch.int32)
    mapping = torch.tensor([2, 0], dtype=torch.int32)
    launch = Mock()
    kernel = Mock()
    kernel.__getitem__ = Mock(return_value=launch)
    monkeypatch.setattr(mamba_hybrid.mamba_utils, "precopy_mamba_align_fused_kernel", kernel)
    monkeypatch.setattr(mamba_hybrid.mamba_utils, "_TEMPORAL_TILES", 1)
    state._run_mamba_precopy(ctx, 2, mapping, state_range)
    start, end = state_range or (0, ctx.num_states)
    expected_grid = (2, end - start, 1) if state_range is None else (2, end - start)
    kernel.__getitem__.assert_called_once_with(expected_grid)
    launch.assert_called_once()
    ctx.run_fused_precopy.assert_not_called()
    args, kwargs = launch.call_args
    assert args[3] is ctx.block_table_ptrs
    assert args[-2] is mapping
    assert args[5].data_ptr() == ctx.state_base_addrs[start:end].data_ptr()
    assert kwargs["gdn_state_kind_ptr"].data_ptr() == state._gdn_replay_precopy.state_kinds[start:end].data_ptr()
    assert kwargs["GDN_REPLAY_GEOMETRY"] == state._gdn_replay_precopy.geometry


def test_default_precopy_still_delegates_to_upstream(copy_state):
    state, _ = copy_state
    state._mamba_state_idx_gpu = object()
    state._mamba_src_col_gpu = object()
    state._mamba_src_off_gpu = object()
    ctx, mapping = Mock(), object()
    state._run_mamba_precopy(ctx, 2, mapping)
    ctx.run_fused_precopy.assert_called_once_with(
        2, state._mamba_state_idx_gpu, state._mamba_src_col_gpu, state._mamba_src_off_gpu, mapping
    )
