# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Five draft rows expanded to four HC branches in one launch."""

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor


@triton.jit
def _draft_embedding_hc5(ids, table, out, mix, mask, BASE: tl.constexpr, COUNT: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // 10
    col = pid % 10 * 512 + tl.arange(0, 512)
    token = tl.load(ids + row)
    # The caller supplies one bonus token and four vocabulary mask tokens.
    # Keep the table byte offset bounded even in a padded graph.
    valid = (token >= 0) & (token < 129280)
    source = tl.where(valid, token, 0).to(tl.int32)
    data = tl.load(table + source * 5120 + col, mask=valid, other=0.0)
    for branch in tl.static_range(4):
        tl.store(out + (row * 4 + branch) * 5120 + col, data)
    if pid % 10 == 0:
        lane = tl.arange(0, 4)
        tl.store(mix + row * 4 + lane, (lane == 0).to(tl.float32))
        if mask is not None:
            tl.store(mask + row, (token >= BASE) & (token < BASE + COUNT))


def run_draft_embedding_hc5(
    ids: torch.Tensor, table: torch.Tensor, *, image_base: int | None = None, image_count: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Read a full [129280,5120] BF16 table for five IDs, returning HC data, mix and mask."""
    check_device(ids, table)
    check_tensor(ids, (5,))
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Token IDs must be int32 or int64")
    check_tensor(table, (129280, 5120), torch.bfloat16)
    mask = None if image_base is None else ids.new_empty((5,), dtype=torch.bool)
    out = table.new_empty((5, 4, 5120))
    mix = ids.new_empty((5, 4), dtype=torch.float32)
    _draft_embedding_hc5[(50,)](ids, table, out, mix, mask, image_base or 0, image_count)
    return out, mix, mask
