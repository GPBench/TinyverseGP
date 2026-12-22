from math import inf, nan

import pytest

from gp.functions import (
    AND,
    BUFA,
    BUFB,
    NAND,
    NOR,
    NOT,
    NOTA,
    NOTB,
    OR,
    SHFTL,
    SHFTR,
    XNOR,
    XOR,
    p2i,
)

UNARY_BITWISE = [NOT, SHFTL, SHFTR]
BINARY_BITWISE = [AND, OR, NAND, NOR, XOR, XNOR, NOTA, NOTB, BUFA, BUFB]
NON_FINITE_OR_HUGE = [inf, -inf, nan, 1e300, -1e300]


@pytest.mark.parametrize("function", UNARY_BITWISE)
@pytest.mark.parametrize("value", NON_FINITE_OR_HUGE)
def test_unary_bitwise_functions_accept_non_finite_and_huge_inputs(function, value):
    assert isinstance(int(function(value)), int)


@pytest.mark.parametrize("function", BINARY_BITWISE)
@pytest.mark.parametrize("value", NON_FINITE_OR_HUGE)
def test_binary_bitwise_functions_accept_non_finite_and_huge_inputs(function, value):
    assert isinstance(int(function(value, 1)), int)
    assert isinstance(int(function(1, value)), int)


def test_p2i_clips_huge_values_and_keeps_big_integers():
    assert p2i(inf) == int(1e100)
    assert p2i(-inf) == -int(1e100)
    assert p2i(nan) == 0
    assert p2i(10**400) == 10**400
