from decimal import Decimal

import pytest

from benchmarks.bench_speculative_e2e import answer, explicit_final


def test_strict_grade_requires_one_numeric_line():
    assert answer("#### 8\r\n#### -1,204.25\r\n") == Decimal("-1204.25")
    for malformed in ("####\n18", "#### 2,,1", "Final answer: 8", "#### 2,45"):
        assert answer(malformed) is None


@pytest.mark.parametrize("text", ["Final answer: $1,200.", r"\boxed{1200}"])
def test_secondary_grade_recognizes_explicit_terminal_answers(text):
    assert explicit_final(text) == 1200


def test_secondary_grade_ignores_intermediate_numbers_and_ambiguous_answers():
    for text in ("2 + 2 = 4", "Final answer: 3 or 4", "Final answer: 4\nBut wait", "#### 9", ""):
        assert explicit_final(text) is None
