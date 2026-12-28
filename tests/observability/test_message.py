"""human_bytes: pick the unit after rounding."""

from __future__ import annotations

import pytest

from private_gpt.observability.message import human_bytes


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1 KB"),
        (1536, "2 KB"),
        (1024 * 1023 + 511, "1023 KB"),
        # Just under the next unit, the whole-number format rounds to 1024.
        (1024 * 1023 + 512, "1 MB"),
        (1024 * 1024 - 1, "1 MB"),
        (1024**3 - 1, "1.0 GB"),
        (3 * 1024**3, "3.0 GB"),
    ],
)
def test_human_bytes_moves_up_when_rounding_reaches_1024(
    size: int, expected: str
) -> None:
    assert human_bytes(size) == expected
