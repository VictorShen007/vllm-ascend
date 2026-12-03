# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression coverage for the Step5 Triton router gate row tiling.

The 12-02 "bucket 32" degeneration traced back to ``_router_logits_kernel``:
it accepts up to 32 rows but launched with ``BLOCK_M=16`` and has no loop
over M, so rows 16-31 of the output were never written.  The host-side
``_router_block_m`` must therefore cover every row it accepts.
"""

import pytest

from vllm_ascend.models.step5.router_kernels import _router_block_m


@pytest.mark.parametrize(
    ("m", "expected"),
    [
        (1, 16),
        (8, 16),
        (16, 16),
        (17, 32),
        (24, 32),
        (32, 32),
    ],
)
def test_router_block_m_covers_every_row(m, expected):
    assert _router_block_m(m) == expected
