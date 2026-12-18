"""Lesson 15 · the FP4 grid (notebook §3): round 16 values to E2M1 (ties to even), value → 4-bit code,
then pack two codes per byte. Worked pair: codes[8] = 0010 (value 1, low half) and codes[9] = 1111
(value −6, high half) → (15 << 4) | 2 = 242. Unpack: 242 & 0xF = 2, 242 >> 4 = 15."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

N = toy.NVX
CODES = [int(b, 2) for b in N.codes]          # [0, 9, 5, 0, 11, 0, 4, 9, 2, 15, 0, 2, 9, 6, 0, 12] (lesson 20 makes the same)
LO_C, HI_C = ACCENT, GOLD                     # even code → low half (teal) · odd code → high half (gold)
MIDS = [toy.F(s) for s in ("0.25", "0.75", "1.25", "1.75", "2.5", "3.5", "5")]   # FP4 midpoints


def pack_fp4(codes):
    """Same as the notebook: codes[2i] → low 4 bits, codes[2i+1] → high 4 bits."""
    return [(codes[i + 1] << 4) | codes[i] for i in range(0, len(codes), 2)]


def unpack_fp4(packed):
    return [c for b in packed for c in (b & 0xF, b >> 4)]


PACKED = pack_fp4(CODES)                      # [144, 5, 11, 148, 242, 32, 105, 192]
PAIR = 4                                      # byte 4 = codes 8 and 9
A, B = CODES[2 * PAIR], CODES[2 * PAIR + 1]   # 2 (value 1) and 15 (value −6)


def b4(v):
    return f"{v:04b}"


def b8(v):
    return f"{v:08b}"


class Byte8:
    """One byte as 8 boxes: high half | low half. `colors` per box, `dim` = boxes whose digit is filler 0."""

    def __init__(self, bits, y, colors, dim=(), x=0.4, cell=0.58, gap=0.06, ngap=0.3, size=34):
        self.x, self.y, self.cell, self.gap, self.ngap = x, y, cell, gap, ngap
        self.cells, self.digits = VGroup(), VGroup()
        for i in range(8):
            sq = RoundedRectangle(width=cell, height=cell * 1.15, corner_radius=0.06, stroke_color=colors[i],
                                  stroke_width=2.5, fill_color=colors[i], fill_opacity=0.12).move_to(self.pos(i))
            self.cells.add(sq)
            self.digits.add(Text(bits[i], font=MONO, font_size=size).set_color(DIM if i in dim else INK).move_to(sq))
        self.group = VGroup(self.cells, self.digits)

    def pos(self, i):
        return np.array([self.x + (i - 3.5) * (self.cell + self.gap) + (self.ngap / 2 if i >= 4 else -self.ngap / 2), self.y, 0])

    def halves(self):
        hi = num("high 4 bits", 22, HI_C).next_to(self.cells[:4], UP, buff=0.12)
        lo = num("low 4 bits", 22, LO_C).next_to(self.cells[4:], UP, buff=0.12)
        return VGroup(hi, lo)


def side(byte, left, right, lcol=SOFT, rcol=INK):
    l = num(left, 28, lcol).next_to(byte.cells, LEFT, buff=0.45)
    r = num(right, 32, rcol).next_to(byte.cells, RIGHT, buff=0.45)
    return l, r


def code_line(parts, y=3.3, size=26):
    """A line of code as coloured Menlo pieces: [(text, colour), …]."""
    return VGroup(*[Text(t, font=MONO, font_size=size).set_color(c) for t, c in parts]).arrange(RIGHT, buff=0.16).move_to([0, y, 0])


HI4, LO4 = [HI_C] * 4, [LO_C] * 4
CHIP_W, CHIP_G = 0.78, 0.06


def chip_x(k):
    return (k - 7.5) * (CHIP_W + CHIP_G)


class L15_FP4Grid(Lesson):
    NUM, TITLE, SUB = 15, "The FP4 grid: round, encode, pack", "16 values → 16 codes → 8 bytes"
    NB = "§3"
    SECTIONS = ["title", "round", "why", "pack", "all", "unpack", "cue"]
    TOPICS = {"round": "round to the nearest FP4 value → 4-bit code", "why": "a byte holds 8 bits, a code needs 4", "pack": f"one pair: codes[{2 * PAIR}] = {A}, codes[{2 * PAIR + 1}] = {B} → {PACKED[PAIR]}",
              "all": "all 16 codes → 8 bytes", "unpack": f"unpack: {PACKED[PAIR]} → {A}, {B} again",
              "cue": "→ notebook §3: the FP4 grid"}

    def why(self):
        g = Grid16(N.codes, ACCENT, size=32)
        self.play(FadeIn(g.group), FadeIn(block_title("16 codes")))
        self.say("each code is 4 bits")
        self.beat()

        P = Panel(self)
        P.head("storage")
        P.text("torch's smallest type: uint8 = 8 bits", 30, SOFT)
        one = Byte8("0000" + N.codes[1], 0.9, [RULE] * 4 + LO4, dim=range(4), x=3.6, cell=0.5, size=30)
        waste = num("wasted", 24, BAD).next_to(one.cells[:4], DOWN, buff=0.15)
        self.play(FadeIn(one.group), FadeIn(waste))
        self.say("one code per byte: half the byte is empty", BAD)
        self.beat()

        pairs = VGroup(*[SurroundingRectangle(VGroup(g.cells[2 * p], g.cells[2 * p + 1]), buff=0.05, stroke_color=GOLD,
                                              stroke_width=3) for p in range(8)])
        self.play(LaggedStartMap(ShowCreation, pairs, lag_ratio=0.1), FadeOut(one.group), FadeOut(waste))
        P.text("two codes per byte → 8 bytes", 32, GOLD)
        self.say("pair the codes: 8 bytes for 16 values", GOLD)
        self.beat()
        P.text("+ 1 byte for the block scale (160)", 28, SOFT)
        P.eq(r"9\ \text{bytes} = 72\ \text{bits} \quad\to\quad 4.5\ \text{bits per value}", 36, t2c={"4.5": ACCENT})
        self.say("8 + 1 = 9 bytes per block of 16", ACCENT)
        self.beat()
        self.clear_all()

    def pack(self):
        code = code_line([("(codes[..., 1::2]", HI_C), ("<< 4)", SOFT), ("|", SOFT), ("codes[..., 0::2]", LO_C)])
        ca = VGroup(num(f"codes[{2 * PAIR}] =", 30, LO_C), bitrow(b4(A), 34, LO_C), num(f"(value {fx(N.q[2 * PAIR])}, even)", 26, DIM)).arrange(RIGHT, buff=0.2)
        cb = VGroup(num(f"codes[{2 * PAIR + 1}] =", 30, HI_C), bitrow(b4(B), 34, HI_C), num(f"(value {fx(N.q[2 * PAIR + 1])}, odd)", 26, DIM)).arrange(RIGHT, buff=0.2)
        VGroup(ca, cb).arrange(RIGHT, buff=1.0).move_to([0, 2.45, 0])
        self.play(FadeIn(code), FadeIn(ca), FadeIn(cb))
        self.say("one pair: the even code goes low, the odd code goes high")
        self.beat()

        # 1. the even code fills the low 4 bits
        r1 = Byte8("0000" + b4(A), 1.05, HI4 + LO4, dim=range(4))
        l1, v1 = side(r1, f"codes[{2 * PAIR}]", f"= {A}", LO_C)
        self.play(FadeIn(r1.cells), FadeIn(r1.halves()), FadeIn(l1))
        self.play(FadeIn(r1.digits[:4]), *[TransformFromCopy(ca[1][k], r1.digits[4 + k]) for k in range(4)], FadeIn(v1))
        self.say(f"codes[{2 * PAIR}] = {A}: it already sits in the low 4 bits", LO_C)
        self.beat()

        # 2. the odd code, then << 4
        r2 = Byte8("0000" + b4(B), -0.35, HI4 + LO4, dim=range(4))
        l2, v2 = side(r2, f"codes[{2 * PAIR + 1}]", f"= {B}", HI_C)
        self.play(FadeIn(r2.cells), FadeIn(l2), FadeIn(r2.digits[:4]),
                  *[TransformFromCopy(cb[1][k], r2.digits[4 + k]) for k in range(4)], FadeIn(v2))
        self.say(f"codes[{2 * PAIR + 1}] = {B}: also in the low 4 bits, for now", HI_C)
        self.beat()
        shifted = Byte8(b4(B) + "0000", -0.35, HI4 + LO4, dim=range(4, 8))
        l2b, v2b = side(r2, f"codes[{2 * PAIR + 1}] << 4", f"= {B << 4} = {B} × 16", HI_C, HI_C)
        self.play(*[r2.digits[4 + k].animate.move_to(r2.pos(k)) for k in range(4)],
                  *[FadeOut(r2.digits[k], shift=0.6 * LEFT) for k in range(4)],
                  FadeIn(shifted.digits[4:]), Transform(l2, l2b), Transform(v2, v2b), run_time=1.2)
        self.say("<< 4 moves every bit four places left = × 16", HI_C)
        self.beat()

        # 3. OR the two rows
        rule = Line(r2.cells.get_corner(DL) + np.array([-0.1, -0.22, 0]), r2.cells.get_corner(DR) + np.array([0.1, -0.22, 0]),
                    stroke_color=SOFT, stroke_width=2)
        r3 = Byte8(b8(PACKED[PAIR]), -1.9, HI4 + LO4)
        l3, v3 = side(r3, "OR  →  byte", f"= {PACKED[PAIR]}", INK, ACCENT)
        self.play(ShowCreation(rule))
        self.play(FadeIn(r3.cells), FadeIn(l3),
                  *[TransformFromCopy(r2.digits[4 + k], r3.digits[k]) for k in range(4)],
                  *[TransformFromCopy(r1.digits[4 + k], r3.digits[4 + k]) for k in range(4)], run_time=1.2)
        self.play(FadeIn(v3))
        self.say(f"OR: the halves never overlap → {B << 4} + {A} = {PACKED[PAIR]}", ACCENT)
        self.beat()
        self.play(Indicate(v3, color=ACCENT, scale_factor=1.3))
        self.say(f"one byte = 16 × high + low = 16 × {B} + {A}", ACCENT)
        self.beat()
        self.clear_all()

    def codes_row(self, y=2.3):
        chips, idx = VGroup(), VGroup()
        for k, c in enumerate(CODES):
            col = LO_C if k % 2 == 0 else HI_C
            r = RoundedRectangle(width=CHIP_W, height=0.55, corner_radius=0.06, stroke_color=col, stroke_width=2,
                                 fill_color=col, fill_opacity=0.10).move_to([chip_x(k), y, 0])
            chips.add(VGroup(r, Text(b4(c), font=MONO, font_size=22).set_color(INK).move_to(r)))
            idx.add(num(str(k), 18, DIM).next_to(r, UP, buff=0.08))
        return chips, idx

    def byte_chip(self, p, y=0.6):
        x = (chip_x(2 * p) + chip_x(2 * p + 1)) / 2
        r = RoundedRectangle(width=2 * CHIP_W + CHIP_G, height=0.62, corner_radius=0.06, stroke_color=SOFT, stroke_width=2,
                             fill_color=PANEL, fill_opacity=1).move_to([x, y, 0])
        hi = Text(b4(CODES[2 * p + 1]), font=MONO, font_size=22).set_color(HI_C)
        lo = Text(b4(CODES[2 * p]), font=MONO, font_size=22).set_color(LO_C)
        bits = VGroup(hi, lo).arrange(RIGHT, buff=0.1).move_to(r)
        dec = num(str(PACKED[p]), 28, INK).next_to(r, DOWN, buff=0.15)
        return VGroup(r, bits, dec), hi, lo

    def all(self):
        chips, idx = self.codes_row()
        lab = num("codes", 24, SOFT).next_to(chips, UP, buff=0.45).align_to(chips, LEFT)
        self.play(FadeIn(chips), FadeIn(idx), FadeIn(lab))
        self.say("the 16 codes: even positions teal, odd positions gold")
        self.beat()

        g, hi, lo = self.byte_chip(PAIR)
        lines = VGroup(
            Line(chips[2 * PAIR].get_bottom(), lo.get_top(), stroke_color=LO_C, stroke_width=3),
            Line(chips[2 * PAIR + 1].get_bottom(), hi.get_top(), stroke_color=HI_C, stroke_width=3))
        self.play(ShowCreation(lines), FadeIn(g))
        self.say(f"codes {2 * PAIR}, {2 * PAIR + 1} → byte {PAIR}: the order flips inside the byte", GOLD)
        self.beat()

        rest = [self.byte_chip(p) for p in range(8) if p != PAIR]
        rlines = VGroup()
        for p, (gg, h, l) in zip([p for p in range(8) if p != PAIR], rest):
            rlines.add(Line(chips[2 * p].get_bottom(), l.get_top(), stroke_color=LO_C, stroke_width=2),
                       Line(chips[2 * p + 1].get_bottom(), h.get_top(), stroke_color=HI_C, stroke_width=2))
        self.play(ShowCreation(rlines), LaggedStartMap(FadeIn, VGroup(*[r[0] for r in rest]), lag_ratio=0.1), run_time=1.4)
        self.say("every pair the same way: 16 codes → 8 bytes")
        self.beat()
        out = num("packed = [" + ", ".join(map(str, PACKED)) + "]", 32, ACCENT).move_to([0, -1.6, 0])
        shape = num("shape (…, 16) → (…, 8)", 26, DIM).next_to(out, DOWN, buff=0.25)
        self.play(FadeIn(out), FadeIn(shape))
        self.say("the last dimension halves", ACCENT)
        self.beat()
        self.clear_all()

    def unpack(self):
        code = code_line([("packed & 0xF", LO_C), ("·", DIM), ("packed >> 4", HI_C)])
        top = Byte8(b8(PACKED[PAIR]), 2.1, HI4 + LO4)
        lt, vt = side(top, "packed", f"= {PACKED[PAIR]}")
        self.play(FadeIn(code), FadeIn(top.group), FadeIn(lt), FadeIn(vt))
        self.say(f"start from the stored byte {PACKED[PAIR]}")
        self.beat()

        # & 0xF: keep the low half
        low = Byte8("0000" + b4(A), 0.75, [RULE] * 4 + LO4, dim=range(4))
        ll, vl = side(low, "& 0xF", f"= {A} = codes[{2 * PAIR}]", LO_C, LO_C)
        self.play(FadeIn(low.cells), FadeIn(ll), FadeIn(low.digits[:4]),
                  *[TransformFromCopy(top.digits[4 + k], low.digits[4 + k]) for k in range(4)])
        self.play(FadeIn(vl))
        self.say("& 0xF (0000 1111) keeps only the low 4 bits", LO_C)
        self.beat()

        # >> 4: move the high half down
        high = Byte8("0000" + b4(B), -0.6, [RULE] * 4 + HI4, dim=range(4))
        lh, vh = side(high, ">> 4", f"= {B} = codes[{2 * PAIR + 1}]", HI_C, HI_C)
        self.play(FadeIn(high.cells), FadeIn(lh), FadeIn(high.digits[:4]),
                  *[TransformFromCopy(top.digits[k], high.digits[4 + k]) for k in range(4)], run_time=1.2)
        self.play(FadeIn(vh))
        self.say(">> 4 moves the high half four places right = ÷ 16", HI_C)
        self.beat()

        st = num(f"stack [low, high], flatten  →  [{A}, {B}]: codes {2 * PAIR}, {2 * PAIR + 1} in order", 28, INK).move_to([0, -1.75, 0])
        self.play(FadeIn(st))
        self.say("stack low then high: the original order comes back", ACCENT)
        self.beat()
        warn = num(f"int8 would break it: 1111 0010 = −14, and −14 >> 4 = −1", 26, PINK).move_to([0, -2.5, 0])
        self.play(FadeIn(warn))
        self.say("keep it uint8: >> must fill with zeros", PINK)
        self.beat()
        self.clear_all()

    def round(self):
        P = Panel(self)
        vals = list(N.v)
        vals[9] = toy.F(-6)
        g = Grid16(vals, MANT_C)
        self.play(FadeIn(g.group), FadeIn(block_title("16 values in [−6, 6]")))
        P.head("round_to_nearest_even")
        self.say("16 values already in FP4's range (lesson 20: where they come from)")
        self.beat()

        line, px = fp4_line(-6.5, -1.0, -1.55)
        mids = VGroup(*[Line([px(m), -1.55 - 0.08, 0], [px(m), -1.55 + 0.2, 0], stroke_color=GOLD, stroke_width=2) for m in MIDS])
        self.play(FadeIn(line), FadeIn(mids))
        P.eq(r"q_i = \mathrm{E2M1}(v_i)")
        P.text("midpoints: 0.25 · 0.75 · 1.25 · 1.75 · 2.5 · 3.5 · 5", 26, GOLD)
        P.text("a tie goes to the even code (mantissa bit 0)", 26, GOLD)
        self.say("round each |v| to the nearest FP4 value", SOFT)
        self.beat()

        # three close calls, one at a time
        for i, why in ((2, "2.604: past 2.5 → 3"), (8, "0.756: just past 0.75 → 1"), (7, "−0.2772: just past 0.25 → −0.5")):
            v = vals[i]
            q = N.q[i]
            m = Dot([px(abs(v)), -1.55, 0], radius=0.07, fill_color=MANT_C)
            a = arrow([px(abs(v)), -1.25, 0], [px(abs(q)), -1.25, 0], ACCENT, thick=3, tip=0.5)
            self.play(g.mark(i, ACCENT), FadeIn(m), run_time=0.5)
            self.play(GrowArrow(a), run_time=0.5)
            self.say(why, ACCENT)
            self.beat()
            self.play(g.unmark(i), FadeOut(m), FadeOut(a), run_time=0.4)

        cols = [PINK if q == 0 and x != 0 else ACCENT for q, x in zip(N.q, N.x)]
        self.play(*g.show(N.q, cols))
        self.say("all 16 rounded: 4 small values become 0", PINK)
        self.beat()

        P.clear()
        P.eq(r"\mathrm{code} = \text{position in FP4\_VALUES}", 34)
        P.text("encode_fp4_codes: −1.5 → 1011 = 11", 28, SOFT)
        P.text("cast_from_fp4: FP4_VALUES[11] = −1.5", 28, SOFT)
        self.play(*g.show(N.codes, cols, size=32))
        self.say("each value → its 4-bit code (and back by table lookup)", ACCENT)
        self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§3", "the FP4 grid: round, encode, pack",
                      ["round_to_nearest_even", "encode_fp4_codes", "cast_from_fp4", "pack_fp4", "unpack_fp4"],
                      "check: the 16 codes → [" + ", ".join(map(str, PACKED)) + "]")

split_sections(L15_FP4Grid, globals())
