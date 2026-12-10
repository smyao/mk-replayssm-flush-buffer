# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dependency-light layout for a page's deferred GDN replay state.

The third cache component owns its header, per-value-head correction/decay
records, and per-key-head keys. Keys are shared by the value heads in each
GQA group instead of being repeated. The declared size includes all internal
alignment, so cache planning and page copies account for every byte.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


GDN_REPLAY_ALIGNMENT_BYTES = 32
GDN_REPLAY_ELEMENT_BYTES = 4
GDN_REPLAY_HEADER_BYTES = GDN_REPLAY_ALIGNMENT_BYTES


@dataclass(frozen=True)
class GDNReplayLayout:
    num_value_heads: int
    num_speculative_tokens: int
    value_dim: int
    key_dim: int
    num_key_heads: int

    def __post_init__(self) -> None:
        if min(self.num_value_heads, self.num_speculative_tokens, self.value_dim, self.key_dim, self.num_key_heads) < 1:
            raise ValueError("Deferred GDN replay dimensions and speculative token count must be positive")
        if self.num_value_heads % self.num_key_heads:
            raise ValueError("Deferred GDN replay requires integral GQA")

    @property
    def query_len(self) -> int:
        return self.num_speculative_tokens + 1

    @property
    def flush_threshold(self) -> int:
        return self.num_speculative_tokens

    @property
    def capacity(self) -> int:
        # Between steps pending < threshold. All current candidates must fit
        # before sampling identifies the accepted prefix.
        return self.flush_threshold - 1 + self.query_len

    @property
    def record_width(self) -> int:
        return self.value_dim + 1

    @property
    def header_elements(self) -> int:
        return GDN_REPLAY_HEADER_BYTES // GDN_REPLAY_ELEMENT_BYTES

    @property
    def records_offset_elements(self) -> int:
        return self.header_elements

    @property
    def record_head_stride_bytes(self) -> int:
        head_bytes = self.capacity * self.record_width * GDN_REPLAY_ELEMENT_BYTES
        return (head_bytes + GDN_REPLAY_ALIGNMENT_BYTES - 1) // GDN_REPLAY_ALIGNMENT_BYTES * GDN_REPLAY_ALIGNMENT_BYTES

    @property
    def record_head_stride_elements(self) -> int:
        return self.record_head_stride_bytes // GDN_REPLAY_ELEMENT_BYTES

    @property
    def keys_offset_elements(self) -> int:
        return self.records_offset_elements + self.num_value_heads * self.record_head_stride_elements

    @property
    def key_head_stride_bytes(self) -> int:
        head_bytes = self.capacity * self.key_dim * GDN_REPLAY_ELEMENT_BYTES
        return (head_bytes + GDN_REPLAY_ALIGNMENT_BYTES - 1) // GDN_REPLAY_ALIGNMENT_BYTES * GDN_REPLAY_ALIGNMENT_BYTES

    @property
    def key_head_stride_elements(self) -> int:
        return self.key_head_stride_bytes // GDN_REPLAY_ELEMENT_BYTES

    @property
    def storage_elements(self) -> int:
        return self.keys_offset_elements + self.num_key_heads * self.key_head_stride_elements

    @property
    def storage_shape(self) -> tuple[int]:
        return (self.storage_elements,)

    def unpack(self, storage: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """Return ``(pending_len, records, keys)`` without allocating or copying.

        Records have shape ``[pages, HV, capacity, V + 1]`` with decay last.
        Keys have shape ``[pages, HK, capacity, K]``; value head ``hv`` uses
        key head ``hv // (HV // HK)``. Both regions use FP32 storage and each
        head starts on a 32-byte boundary within the component.

        Import torch only when a worker binds its allocated cache. Platform
        sizing and standalone geometry validation need no torch runtime.
        """
        import torch

        if storage.dtype != torch.float32 or storage.ndim != 2:
            raise ValueError("Deferred GDN replay storage must be a two-dimensional FP32 tensor")
        if storage.shape[1] != self.storage_elements or storage.stride(1) != 1:
            raise ValueError("Deferred GDN replay storage has incompatible page geometry")
        if storage.stride(0) < self.storage_elements:
            raise ValueError("Deferred GDN replay pages must not overlap")
        page_stride = storage.stride(0)
        base = storage.storage_offset()
        pending_len = torch.as_strided(
            storage.view(torch.int32),
            size=(storage.shape[0],),
            stride=(page_stride,),
            storage_offset=base,
        )
        records = torch.as_strided(
            storage,
            size=(storage.shape[0], self.num_value_heads, self.capacity, self.record_width),
            stride=(page_stride, self.record_head_stride_elements, self.record_width, 1),
            storage_offset=base + self.records_offset_elements,
        )
        keys = torch.as_strided(
            storage,
            size=(storage.shape[0], self.num_key_heads, self.capacity, self.key_dim),
            stride=(page_stride, self.key_head_stride_elements, self.key_dim, 1),
            storage_offset=base + self.keys_offset_elements,
        )
        return pending_len, records, keys
