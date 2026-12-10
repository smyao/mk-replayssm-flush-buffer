# precopy_mamba_align_fused_kernel

## 功能说明

- 算子功能：在 Mamba 前向计算前，将跨 block 请求的旧运行状态复制到目标 block；`src_col < 0` 或 `src_col == dst_col` 时跳过。
- 计算公式：
    - SD 卷积：`state[dst, :W-bias, ...] = state[src, bias:, ...]`。
    - DS 卷积：`state[dst, row, :W-bias] = state[src, row, bias:]`。
    - Temporal：`state[dst] = state[block_table[src_col+bias]]`。
- 算法流程（逐请求、逐状态独立处理）：
  1. 从三维 grid 获取 `batch_idx`、`state_idx` 和 `tile_idx`。
  2. 可选地通过 `idx_mapping_ptr` 获取请求下标，并查询源、目标物理 block。
  3. 卷积状态仅由 tile 0 复制；DS 布局逐 dim row 复制，SD 布局连续复制。
  4. Temporal 状态由 `TEMPORAL_TILES` 个 CTA 分段复制，tail 由 tile 0 处理。
- 支持模式：SD/DS 卷积布局、temporal 状态、V1/V2 请求索引、单 tile/多 tile temporal 复制。
- Deferred GDN 模式在同一次 launch 中对第三个 cache 分量按源页的有效记录数 `P` 裁剪：复制 4 字节 header、每个 value head 的前 `P` 条 correction/decay、每个 key head 的前 `P` 条 key。`P=0` 仅复制 header；目标的无效槽位与 padding 不写。UD 和 key 分别展平有效前缀，再按各自的 aligned head stride 寻址，避免逐 head 的短复制循环。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:--------|:----------------|:------|:---------|:---------|
| mamba_state_idx_ptr | 输入 | 目标 block-table 列。 | INT32 | 1D |
| src_col_ptr | 输入 | 源 block-table 列；负数表示跳过。 | INT32 | 1D |
| token_bias_ptr | 输入 | 卷积切片或 temporal 源列偏移。 | INT32 | 1D |
| block_table_ptrs_ptr | 输入 | 各 group 的 block-table 地址。 | INT64 | 1D |
| block_table_stride_req | 输入 | block table 请求行步长。 | INT64 | Scalar |
| state_base_addrs_ptr | 输入/输出 | 状态基地址，目标 block 原地更新。 | INT64 | 1D |
| state_block_strides_ptr | 输入 | 状态 block 字节步长。 | INT64 | 1D |
| state_elem_sizes_ptr | 输入 | 状态元素字节数。 | INT32 | 1D |
| state_inner_sizes_ptr | 输入 | temporal block 元素数或卷积 inner size。 | INT64 | 1D |
| state_conv_widths_ptr | 输入 | 卷积宽度；0 表示 temporal。 | INT32 | 1D |
| state_group_indices_ptr | 输入 | state 到 block-table group 的映射。 | INT32 | 1D |
| state_dim_row_count_ptr | 输入 | DS 卷积 dim row 数。 | INT32 | 1D |
| state_dim_row_stride_ptr | 输入 | DS 卷积 dim row 字节步长。 | INT64 | 1D |
| idx_mapping_ptr | 输入 | 可选的 batch 到请求槽位映射。 | INT32/None | 1D/- |
| num_reqs | 输入 | 有效请求数。 | INT | Scalar |
| COPY_BLOCK_SIZE | 属性 | 向量化复制宽度。 | tl.constexpr | Scalar |
| CONV_STATE_DIM_FIRST | 属性 | 是否使用 DS 布局。 | tl.constexpr | Scalar |
| HAS_IDX_MAPPING | 属性 | 是否使用请求映射。 | tl.constexpr | Scalar |
| TEMPORAL_TILES | 属性 | temporal 复制 CTA 数量。 | tl.constexpr | Scalar |
| ZERO_TEMPORAL_TOKEN_BIAS | 属性 | 普通 temporal 是否忽略投机源列偏移；默认 False。 | tl.constexpr | Scalar |
| gdn_state_kind_ptr | 输入 | 可选的逐 state 类型：0 普通，1 Deferred GDN checkpoint，2 Deferred GDN replay；默认 None 保留原路径。 | INT32/None | 1D/- |
| GDN_REPLAY_GEOMETRY | 属性 | `(D, HV, HK, V+1, K, UD offset, UD head stride, key offset, key head stride)`，offset/stride 单位为 FP32 元素；与 state kind 配套，默认 None。 | tl.constexpr | Tuple/- |
| GDN_CHECKPOINT_KIND / GDN_REPLAY_KIND | 属性 | 内部类型标签常量的编译期默认值，分别为 1 / 2；生产调用使用默认值。 | tl.constexpr | Scalar |

## 约束说明

- grid 必须为 `(num_reqs, num_layers * num_state_types, TEMPORAL_TILES)`。
- `COPY_BLOCK_SIZE`、`TEMPORAL_TILES` 必须为正整数编译期常量。
- 有效请求的列下标、偏移和 block ID 必须在合法范围内；卷积要求 `0 <= token_bias < conv_width`。
- DS 布局必须提供正确的 row count 和 row stride；各状态元数据长度必须一致。
- Temporal 主体按 `uint64` 复制，剩余 0～7 字节按 `uint8` 复制。
- 支持 Ascend NPU Triton JIT；图模式要求 grid 和编译期属性固定。
- Deferred GDN 只在 tile 0 复制第三组件；要求 `0 <= P < D`。源/目标 block 为 null 或两者是同一物理页时跳过。无效 `P` 不读取 records，保留其原始 header 并触发可选 device assert，使后续校验仍能发现损坏状态。
- Deferred GDN 的 source 是 `block_table[src_col]`；GDN checkpoint 和 replay 都直接读同一个源页，只有卷积沿用 token bias；pending 不表示 speculative state 列偏移。正常跨轮 commit 已将 accepted count 归一为 1（bias 为 0），且 GDN 的 `ctx.replayssm=None`，因为其不使用上游 Mamba2 tracker。本分支明确同页契约，并不依赖 tracker 的 `ZERO_TEMPORAL_TOKEN_BIAS`，也不改变其他类型的 temporal 寻址。第三组件用 `uint32` 位拷贝，保留 header 的 INT32 别名和 FP32 中的任意位模式。
- 同一请求的目标必须是私有运行页；多个请求可以共享只读源页。不能将其他请求仍会读取的源页作为目标。此约束与原 Mamba pre-copy 相同。源 header 不清零，目标 header 不是跨程序同步标志；后续消费必须等待整个 kernel 完成。
- Ascend MRv2 在 cache context 初始化时，按 upstream 的 group/layer/state 展平顺序构建一次 device state-kind 表，并验证绑定的第三组件布局。该 state-kind 表和地址表跨步复用，运行路径没有 host 同步或额外 NPU launch。所有 Deferred GDN 层须共享同一 replay 几何。

## Deferred GDN 复制量与覆盖范围

单个迁移页的第三组件实际复制量为 `4 + 4 * P * (HV * (V+1) + HK * K)` 字节，读、写各一次。
例如 `D=7, HV=24, HK=8, K=V=128`，完整组件为 230944 字节；`P=0/1/6` 分别复制 4/16484/98884 字节。
这是数据量计算，不是已经测得的性能提升；展平寻址新增整数除余，收益需在目标 NPU 上验证。

该优化仅覆盖 running-page align pre-copy。通用 prefix copy-on-write 的 `copy_kv_cache_blocks_inplace` 仍复制完整的 conv/checkpoint/第三组件，不改变其共享页生命周期契约。常规 Mamba 的 conv、SSM 和默认调用不变。

相对上游 pin `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15` 的 `MambaSpecDecodeGPUContext`，继续使用 temporal descriptor 注册第三组件以满足其布局校验；Ascend 仅扩展已有 pre-copy kernel 的可选分支。未来上游支持 GDN 可变长度状态复制时可移除该专用分支。

JIT 特化只增加固定模型几何与 state-kind 表是否存在两个维度。`P`、请求槽位、源/目标列和物理页均从设备读取；它们变化不重新编译。`num_reqs` 不特化。没有新增 warmup 注册；沿用该 pre-copy 路径现有 JIT/capture 生命周期。

## 调用示例

```python
grid = (num_reqs, num_layers * num_state_types, temporal_tiles)
precopy_mamba_align_fused_kernel[grid](
    dst_col, src_col, token_bias, block_table_ptrs, block_table_stride,
    state_base_addrs, state_block_strides, state_elem_sizes, state_inner_sizes,
    state_conv_widths, state_group_indices, state_dim_row_count,
    state_dim_row_stride, idx_mapping, num_reqs, COPY_BLOCK_SIZE=128,
    CONV_STATE_DIM_FIRST=False, HAS_IDX_MAPPING=True,
    TEMPORAL_TILES=temporal_tiles,
)
```

## test ut

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_precopy.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/worker/test_gdn_deferred_mamba_copy.py
```

NPU 测试以 CPU 位级复制为 reference，要求所有元素完全一致；覆盖 `P=0/1/D-1`、GQA 两段各自 padding、页 padding、源页不变、多 cache group、SD/DS 卷积、零/非零 bias、identity/稀疏/重排请求、null 页、物理 self-copy 和 graph 多次 replay。CPU 生命周期测试覆盖 descriptor 顺序、metadata 复用/重绑、错误布局拒绝以及同一次 launch 的 dispatch。NPU 精度、性能和端到端模型结果必须在 Ascend A2/A3/A5 上实际取得。
