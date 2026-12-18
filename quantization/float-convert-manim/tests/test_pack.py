"""Lesson 15 draws these numbers: the 16 codes from lesson 17 packed two per byte, low nibble first."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import l15_fp4_grid as L
import toy


def test_codes_are_lesson_17s():
    assert L.CODES == [int(b, 2) for b in toy.NVX.codes] == [0, 9, 5, 0, 11, 0, 4, 9, 2, 15, 0, 2, 9, 6, 0, 12]


def test_packed_bytes():
    assert L.PACKED == [144, 5, 11, 148, 242, 32, 105, 192]
    assert all(b == 16 * L.CODES[2 * p + 1] + L.CODES[2 * p] for p, b in enumerate(L.PACKED))


def test_worked_pair():
    assert (L.A, L.B, L.PACKED[L.PAIR]) == (2, 15, 242)
    assert toy.NVX.q[8] == 1 and toy.NVX.q[9] == -6       # the values the slide names
    assert (L.B << 4) == 240 and 242 & 0xF == 2 and 242 >> 4 == 15
    assert 242 - 256 == -14 and (-14) >> 4 == -1           # the int8 warning


def test_unpack_is_inverse():
    assert L.unpack_fp4(L.PACKED) == L.CODES
