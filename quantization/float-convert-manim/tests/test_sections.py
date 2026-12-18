"""Lessons 14 and 16 print these numbers; they must match the notebook's §2 and §4 look cells."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fractions import Fraction as F
import l14_fp8_scale as L14
import l16_zero_point as L16


def test_fp8_round_and_clamp():
    assert L14.e4m3s("1.97") == (2, "01000000")          # carries into [2, 4)
    assert L14.e4m3s("0.3") == (F(5, 16), "00101010")
    assert L14.e4m3s(500) == (448, "01111110")             # clamped, never the NaN code 0 1111 111
    assert L14.e4m3s("-2.25") == (F(-9, 4), "11000001")


def test_fp8_per_tensor_scale():
    assert L14.S == F(448) / F("7.2")
    assert max(abs(q) for q in L14.Q) == 448
    assert all(q == 0 for q in L14.TINY_RAW)               # no scale: the tiny block vanishes
    assert all(a * 10000 == b for a, b in zip(L14.TINY_XH, L14.XH))


def test_zero_point_worked_block():
    s, z, rs = L16.SYM
    assert (s, z) == (F("2.6") / 6, 0)
    assert [r[2] for r in rs] == [F(1, 2), 2, 3, 6]
    s, z, rs = L16.ASYM
    assert (s, z) == (F("0.2"), -7)
    assert [r[2] for r in rs] == [-6, -2, F(-1, 2), 6]
    assert all(r[3] == r[0] for r in rs)                   # asymmetric: all four exact
