# Adapted from vllm/v1/worker/mamba_utils.py.
# SPDX-License-Identifier: Apache-2.0

from vllm.triton_utils import tl, triton

GDN_STATE_KIND_NONE = 0
GDN_STATE_KIND_CHECKPOINT = 1
GDN_STATE_KIND_REPLAY = 2


@triton.jit
def _copy_mamba_state_block(
    state_idx,
    bt_row_idx,
    src_col,
    dst_col,
    token_bias,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
):
    """Copy one Mamba state block without casting pointers in copy loops.

    triton-ascend's AxisInfo analysis can abort on
    ``(integer_address + loop_offset).to(pointer_type)``. Cast the base
    addresses once and use pointer arithmetic inside the loops instead.
    """
    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)
    state_block_stride = tl.load(state_block_strides_ptr + state_idx)
    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx)
    state_inner_size = tl.load(state_inner_sizes_ptr + state_idx)
    conv_width = tl.load(state_conv_widths_ptr + state_idx)

    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table_typed = group_base_addr.to(tl.pointer_type(tl.int32))
    block_table_base = block_table_typed + bt_row_idx * block_table_stride_req

    dest_block_id = tl.load(block_table_base + dst_col).to(tl.int64)
    dst_addr = state_base_addr + dest_block_id * state_block_stride

    is_conv_state = conv_width > 0
    if CONV_STATE_DIM_FIRST and is_conv_state:
        if tile_idx > 0:
            return
        src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
        dim_rows = tl.load(state_dim_row_count_ptr + state_idx)
        row_stride = tl.load(state_dim_row_stride_ptr + state_idx)
        per_row_bytes = (conv_width - token_bias).to(tl.int64) * state_elem_size
        bias_bytes = token_bias.to(tl.int64) * state_elem_size
        src_block_addr = state_base_addr + src_block_id * state_block_stride
        offsets = tl.arange(0, COPY_BLOCK_SIZE)

        for row in range(0, dim_rows):
            row_src = (src_block_addr + row * row_stride + bias_bytes).to(tl.pointer_type(tl.uint8))
            row_dst = (dst_addr + row * row_stride).to(tl.pointer_type(tl.uint8))
            for offset in range(0, per_row_bytes, COPY_BLOCK_SIZE):
                mask = offset + offsets < per_row_bytes
                data = tl.load(row_src + offset + offsets, mask=mask)
                tl.store(row_dst + offset + offsets, data, mask=mask)
        return

    if is_conv_state:
        if tile_idx > 0:
            return
        src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
        src_offset = token_bias.to(tl.int64) * state_inner_size * state_elem_size
        src_addr = state_base_addr + src_block_id * state_block_stride + src_offset
        copy_size = (conv_width - token_bias).to(tl.int64) * state_inner_size * state_elem_size
        offsets = tl.arange(0, COPY_BLOCK_SIZE)
        src_ptr = src_addr.to(tl.pointer_type(tl.uint8))
        dst_ptr = dst_addr.to(tl.pointer_type(tl.uint8))
        for offset in range(0, copy_size, COPY_BLOCK_SIZE):
            mask = offset + offsets < copy_size
            data = tl.load(src_ptr + offset + offsets, mask=mask)
            tl.store(dst_ptr + offset + offsets, data, mask=mask)
        return

    actual_src_block_id = tl.load(block_table_base + src_col + token_bias).to(tl.int64)
    src_addr = state_base_addr + actual_src_block_id * state_block_stride
    copy_size = state_inner_size * state_elem_size
    copy_size_u64 = copy_size // 8
    src_u64 = src_addr.to(tl.pointer_type(tl.uint64))
    dst_u64 = dst_addr.to(tl.pointer_type(tl.uint64))

    work_per_tile = tl.cdiv(copy_size_u64, TEMPORAL_TILES)
    tile_start = tile_idx.to(tl.int64) * work_per_tile
    tile_end = tl.minimum(tile_start + work_per_tile, copy_size_u64)
    offsets = tl.arange(0, COPY_BLOCK_SIZE)
    for offset in range(tile_start, tile_end, COPY_BLOCK_SIZE):
        mask = offset + offsets < tile_end
        data = tl.load(src_u64 + offset + offsets, mask=mask)
        tl.store(dst_u64 + offset + offsets, data, mask=mask)

    if tile_idx == 0:
        tail_start = copy_size_u64 * 8
        tail_bytes = copy_size - tail_start
        tail_offsets = tl.arange(0, 8)
        tail_src = (src_addr + tail_start).to(tl.pointer_type(tl.uint8))
        tail_dst = (dst_addr + tail_start).to(tl.pointer_type(tl.uint8))
        tail_mask = tail_offsets < tail_bytes
        tail_data = tl.load(tail_src + tail_offsets, mask=tail_mask)
        tl.store(tail_dst + tail_offsets, tail_data, mask=tail_mask)


@triton.jit
def _copy_gdn_replay_state_block(
    state_idx,
    bt_row_idx,
    src_col,
    dst_col,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_group_indices_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    GDN_REPLAY_GEOMETRY: tl.constexpr,
):
    """Copy only the accepted replay prefix, preserving all inactive bytes.

    The checkpoint and convolution are separate programs in this same launch.
    The header is data, not a completion flag: consumers must wait for the
    entire pre-copy launch, as they do for the ordinary Mamba components.
    """
    if tile_idx > 0:
        return
    FLUSH_THRESHOLD: tl.constexpr = GDN_REPLAY_GEOMETRY[0]
    NUM_VALUE_HEADS: tl.constexpr = GDN_REPLAY_GEOMETRY[1]
    NUM_KEY_HEADS: tl.constexpr = GDN_REPLAY_GEOMETRY[2]
    RECORD_WIDTH: tl.constexpr = GDN_REPLAY_GEOMETRY[3]
    KEY_DIM: tl.constexpr = GDN_REPLAY_GEOMETRY[4]
    RECORDS_OFFSET: tl.constexpr = GDN_REPLAY_GEOMETRY[5]
    RECORD_HEAD_STRIDE: tl.constexpr = GDN_REPLAY_GEOMETRY[6]
    KEYS_OFFSET: tl.constexpr = GDN_REPLAY_GEOMETRY[7]
    KEY_HEAD_STRIDE: tl.constexpr = GDN_REPLAY_GEOMETRY[8]
    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    table_addr = tl.load(block_table_ptrs_ptr + group_idx)
    table = table_addr.to(tl.pointer_type(tl.int32)) + bt_row_idx * block_table_stride_req
    src_block = tl.load(table + src_col).to(tl.int64)
    dst_block = tl.load(table + dst_col).to(tl.int64)
    if src_block <= 0 or dst_block <= 0 or src_block == dst_block:
        return
    state_addr = tl.load(state_base_addrs_ptr + state_idx)
    page_stride = tl.load(state_block_strides_ptr + state_idx)
    src = (state_addr + src_block * page_stride).to(tl.pointer_type(tl.uint32))
    dst = (state_addr + dst_block * page_stride).to(tl.pointer_type(tl.uint32))
    pending_bits = tl.load(src)
    pending = pending_bits.to(tl.int32, bitcast=True)
    # Preserve a corrupt header instead of turning it into a plausible state;
    # bounds checks prevent an invalid count from accessing records out of range.
    tl.store(dst, pending_bits)
    valid_pending = (pending >= 0) & (pending < FLUSH_THRESHOLD)
    tl.device_assert(valid_pending, "Invalid GDN pending count during page migration")
    if valid_pending and pending > 0:
        offsets = tl.arange(0, COPY_BLOCK_SIZE)
        record_elements = pending * RECORD_WIDTH
        # Flatten only the valid head prefixes. This avoids a separate short
        # vector copy for every head while still skipping capacity and padding.
        for offset in range(0, NUM_VALUE_HEADS * record_elements, COPY_BLOCK_SIZE):
            flat = offset + offsets
            mask = flat < NUM_VALUE_HEADS * record_elements
            position = RECORDS_OFFSET + flat // record_elements * RECORD_HEAD_STRIDE + flat % record_elements
            values = tl.load(src + position, mask=mask)
            tl.store(dst + position, values, mask=mask)
        key_elements = pending * KEY_DIM
        for offset in range(0, NUM_KEY_HEADS * key_elements, COPY_BLOCK_SIZE):
            flat = offset + offsets
            mask = flat < NUM_KEY_HEADS * key_elements
            position = KEYS_OFFSET + flat // key_elements * KEY_HEAD_STRIDE + flat % key_elements
            values = tl.load(src + position, mask=mask)
            tl.store(dst + position, values, mask=mask)


@triton.jit(do_not_specialize=["num_reqs"])
def precopy_mamba_align_fused_kernel(
    mamba_state_idx_ptr,
    src_col_ptr,
    token_bias_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    idx_mapping_ptr,
    num_reqs,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr = 1,
    ZERO_TEMPORAL_TOKEN_BIAS: tl.constexpr = False,
    gdn_state_kind_ptr=None,
    GDN_REPLAY_GEOMETRY: tl.constexpr = None,
    GDN_CHECKPOINT_KIND: tl.constexpr = GDN_STATE_KIND_CHECKPOINT,
    GDN_REPLAY_KIND: tl.constexpr = GDN_STATE_KIND_REPLAY,
):
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)

    if batch_idx >= num_reqs:
        return

    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping_ptr + batch_idx)

        if req_idx < 0:
            return
    else:
        req_idx = batch_idx

    src_col = tl.load(src_col_ptr + req_idx)
    dst_col = tl.load(mamba_state_idx_ptr + req_idx)

    if src_col < 0 or src_col == dst_col:
        return

    if gdn_state_kind_ptr is not None:
        state_kind = tl.load(gdn_state_kind_ptr + state_idx)
        if state_kind == GDN_REPLAY_KIND:
            _copy_gdn_replay_state_block(
                state_idx,
                req_idx,
                src_col,
                dst_col,
                block_table_ptrs_ptr,
                block_table_stride_req,
                state_base_addrs_ptr,
                state_block_strides_ptr,
                state_group_indices_ptr,
                tile_idx,
                COPY_BLOCK_SIZE,
                GDN_REPLAY_GEOMETRY,
            )
            return

    token_bias = tl.load(token_bias_ptr + req_idx)
    if gdn_state_kind_ptr is not None:
        if state_kind == GDN_CHECKPOINT_KIND:
            # This checkpoint and its pending records form one state. It is
            # not a speculative per-token snapshot selected by src_col+bias.
            token_bias = 0
    if ZERO_TEMPORAL_TOKEN_BIAS:
        conv_width = tl.load(state_conv_widths_ptr + state_idx)
        token_bias = tl.where(conv_width > 0, token_bias, 0)

    _copy_mamba_state_block(
        state_idx,
        req_idx,
        src_col,
        dst_col,
        token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        state_dim_row_count_ptr,
        state_dim_row_stride_ptr,
        tile_idx,
        COPY_BLOCK_SIZE,
        CONV_STATE_DIM_FIRST,
        TEMPORAL_TILES,
    )
