# SPDX-License-Identifier: Apache-2.0
# Third Party
import pytest
import torch

# First Party
from lmcache.inprocess.v1.token_database import SegmentTokenDatabase


@pytest.mark.parametrize(
    "tokens, prefix, ranges",
    [
        ([1, 2, 7, 7, 3, 4], 0, [(0, 2), (4, 6)]),
        ([1, 2, 7, 7, 3, 4], 2, [(4, 6)]),
        ([7, 1, 7, 2, 7], 0, [(1, 2), (3, 4)]),
        ([7, 7], 0, []),
        ([1, 7, 2], 0, [(0, 1), (2, 3)]),
    ],
)
def test_skip_empty_segments(tokens, prefix, ranges):
    # Exercise the splitter without loading a tokenizer or model.
    db = SegmentTokenDatabase.__new__(SegmentTokenDatabase)
    db.sep_tokens = torch.tensor([7])
    db.sep_len = 1
    db.hash_func = hash
    mask = torch.arange(len(tokens)) >= prefix

    result = list(db.process_tokens(tokens=tokens, mask=mask, make_key=False))

    assert result == [(i, j, db._hash_tokens(tokens[i:j])) for i, j in ranges]
