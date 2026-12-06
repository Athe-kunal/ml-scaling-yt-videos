"""Lesson 4 · a float = sign · range · offset: 17.125 is right of 0, in the window [2⁴, 2⁵),
and halving that window 7 times lands exactly on it → bits 0001001 (+16 zeros = slot 589,824 of 2²³)."""
import math
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
import toy

XS = toy.dec(toy.X)
W, BAR_Y = 10.0, 0.75          # the interval being halved, always drawn this wide
BITS_Y, BIT_DX = -1.35, 0.4


def interval(lo, hi):
    """[lo, hi] drawn W wide, with 17.125 marked."""
    bar = Rectangle(width=W, height=0.7, stroke_color=SOFT, stroke_width=2, fill_color=PANEL, fill_opacity=1)
    bar.move_to([0, BAR_Y, 0])
    l = num(toy.dec(lo), 32, DIM).next_to(bar.get_corner(DL), DOWN, buff=0.15)
    r = num(toy.dec(hi), 32, DIM).next_to(bar.get_corner(DR), DOWN, buff=0.15)
    px = -W / 2 + float((toy.X - lo) / (hi - lo)) * W
    mk = VGroup(Line([px, BAR_Y - 0.45, 0], [px, BAR_Y + 0.45, 0], stroke_color=GOLD, stroke_width=5),
                num(XS, 30, GOLD).move_to([px, BAR_Y + 0.72, 0]))
    return VGroup(bar, l, r, mk)


RY, RCAP_Y = 2.45, 2.0          # the fixed ruler: the whole window [16, 32), never zoomed


def rx(v):
    return -W / 2 + float((v - 16) / 16) * W


def ruler(k, lo):
    """[16, 32) cut into 2^k equal slots; the slot [lo, lo + 16/2^k) that holds 17.125 is lit."""
    w = toy.F(16, 2 ** k)
    hl = Rectangle(width=rx(lo + w) - rx(lo), height=0.3, stroke_width=0, fill_color=MANT_C, fill_opacity=0.45)
    hl.move_to([(rx(lo) + rx(lo + w)) / 2, RY, 0])
    ticks = VGroup(*[Line([rx(16 + i * w), RY - 0.15, 0], [rx(16 + i * w), RY + 0.15, 0], stroke_color=SOFT,
                          stroke_width=1.2 if k > 4 else 2) for i in range(1, 2 ** k)])
    bits = "".join(str(h.bit) for h in toy.HALVES[:k])
    cap = (f"whole window [16, 32): {2 ** k} equal slots, each {toy.dec(w)} wide · bits {bits} = slot {int((lo - 16) / w)}"
           if k else "the whole window [16, 32), never zoomed: 17.125 stays put")
    return VGroup(hl, ticks, num(cap, 24, MANT_C).move_to([0, RCAP_Y, 0]))


def bit_x(i):
    return (i - (toy.MBITS - 1) / 2) * BIT_DX


class L4_Window(Lesson):
    NUM, TITLE, SUB = 4, "Sign · range · offset", f"where {XS} lives on the number line"
    SECTIONS = ["title", "sign", "range", "offset", "summary"]
    TOPICS = {"sign": "sign: which side of 0", "range": "range: between which two powers of 2",
              "offset": "offset: halve the window, again and again", "summary": f"{XS} = + · [2⁴, 2⁵) · slot"}

    def sign(self):
        sc, y = 6.0 / 32, 0.3
        pos = lambda v: np.array([float(v) * sc, y, 0])  # noqa: E731
        axis = Line(pos(-35), pos(35), stroke_color=RULE, stroke_width=3)
        ticks = VGroup(*[VGroup(Line(pos(v) + 0.12 * DOWN, pos(v) + 0.12 * UP, stroke_color=DIM, stroke_width=3),
                                num(str(v), 26, DIM).next_to(pos(v), DOWN, buff=0.25)) for v in (-32, -16, 0, 16, 32)])
        dot = Dot(pos(toy.X), radius=0.11, fill_color=GOLD)
        lab = num(XS, 36, GOLD).next_to(dot, UP, buff=0.3)
        self.play(ShowCreation(axis), FadeIn(ticks))
        self.play(FadeIn(dot, scale=0.5), FadeIn(lab))
        self.say("first question: which side of 0?")
        self.beat()

        right = Rectangle(width=35 * sc, height=0.5, stroke_width=0, fill_color=SIGN_C, fill_opacity=0.18)
        right.move_to(pos(17.5))
        bit = VGroup(num("sign bit", 34, SIGN_C), num("0", 60, SIGN_C)).arrange(RIGHT, buff=0.3).move_to([3.0, 2.3, 0])
        self.play(FadeIn(right), FadeIn(bit, shift=0.1 * DOWN))
        self.bring_to_back(right)
        self.say("right of 0 → sign 0", SIGN_C)
        self.beat()

        mdot = Dot(pos(-toy.X), radius=0.11, fill_color=PINK)
        mlab = num("−" + XS, 36, PINK).next_to(mdot, UP, buff=0.3)
        mbit = VGroup(num("sign bit", 34, PINK), num("1", 60, PINK)).arrange(RIGHT, buff=0.3).move_to([-3.0, 2.3, 0])
        self.play(TransformFromCopy(dot, mdot), TransformFromCopy(lab, mlab), FadeIn(mbit, shift=0.1 * DOWN))
        self.say("the mirror image: same rest, sign 1")
        self.beat()
        self.clear_all()

    def range(self):
        lhs = num(f"{XS} =", 52)
        b = num(toy.FIXED, 52, MANT_C)
        sub = num("2", 28, DIM)
        eq = VGroup(lhs, b, sub).arrange(RIGHT, buff=0.25).move_to([0, 2.7, 0])
        sub.shift(0.22 * DOWN + 0.15 * LEFT)
        self.play(FadeIn(eq))
        self.say("from lessons 1–2")
        self.beat()

        cw, x0, y = 1.9, -5.7, 0.4
        wins = VGroup()
        for e in range(6):
            r = Rectangle(width=cw, height=0.8, stroke_color=RULE, stroke_width=2, fill_color=PANEL, fill_opacity=1)
            wins.add(r.move_to([x0 + (e + 0.5) * cw, y, 0]))
        edges = VGroup(*[num(str(2 ** e), 30, DIM).move_to([x0 + e * cw, y - 0.75, 0]) for e in range(7)])
        widths = VGroup(*[num(f"width {2 ** e}", 22, DIM).move_to(wins[e].get_center() + 0.8 * UP) for e in range(6)])
        self.play(LaggedStartMap(FadeIn, wins, lag_ratio=0.08), FadeIn(edges))
        self.say("windows between powers of 2: [1, 2), [2, 4), …")
        self.beat()
        self.play(LaggedStartMap(FadeIn, widths, lag_ratio=0.08))
        self.say("each window is twice as wide as the one before")
        self.beat()

        px = x0 + math.log2(float(toy.X)) * cw
        mk = VGroup(Line([px, y - 0.5, 0], [px, y + 0.5, 0], stroke_color=GOLD, stroke_width=5),
                    num(XS, 30, GOLD).move_to([px, y - 1.35, 0]))
        hit = wins[toy.E]
        self.play(hit.animate.set_fill(EXP_C, 0.3).set_stroke(EXP_C, 3), FadeIn(mk), FadeOut(widths))
        ineq = num(f"2⁴ = 16  ≤  {XS}  <  32 = 2⁵", 44, EXP_C).move_to([0, -1.9, 0])
        self.play(FadeIn(ineq, shift=0.1 * UP))
        self.say("range: the window [16, 32), number 4", EXP_C)
        self.beat()

        lead = SurroundingRectangle(b[0], stroke_color=EXP_C, buff=0.08)
        place = num("2⁴ place", 28, EXP_C).next_to(lead, UP, buff=0.12)
        self.play(ShowCreation(lead), FadeIn(place), Indicate(hit, color=EXP_C, scale_factor=1.0))
        self.say("the leading 1 sits at the 2⁴ place: same answer", EXP_C)
        self.beat()
        self.clear_all()

    def offset(self):
        head = num(f"inside [16, 32): offset = {XS} − 16 = {toy.dec(toy.OFFSET)}", 36).move_to([0, 3.25, 0])
        view = interval(toy.HALVES[0].lo, toy.HALVES[0].hi)
        frame = Rectangle(width=W, height=0.3, stroke_color=SOFT, stroke_width=1.5).move_to([0, RY, 0])
        ends = VGroup(num("16", 24, DIM).next_to(frame, LEFT, buff=0.15), num("32", 24, DIM).next_to(frame, RIGHT, buff=0.15))
        pin = Line([rx(toy.X), RY - 0.24, 0], [rx(toy.X), RY + 0.24, 0], stroke_color=GOLD, stroke_width=4)
        rul = ruler(0, 16)
        zoom = num("zoom", 24, DIM).next_to(view[0], LEFT, buff=0.15)
        self.play(FadeIn(head), FadeIn(view), FadeIn(frame), FadeIn(ends), FadeIn(rul), FadeIn(pin), FadeIn(zoom))
        self.say("top: the fixed window · middle: a zoom on the half we keep")
        self.beat()

        slots = VGroup(*[Dot([bit_x(i), BITS_Y - 0.32, 0], radius=0.035, fill_color=RULE) for i in range(toy.MBITS)])
        blab = num("bits", 28, MANT_C).next_to(slots, LEFT, buff=0.35).shift(0.3 * UP)
        self.play(FadeIn(slots), FadeIn(blab))
        got = VGroup()
        for k, h in enumerate(toy.HALVES):
            tick = Line([0, BAR_Y - 0.35, 0], [0, BAR_Y + 0.35, 0], stroke_color=INK, stroke_width=3)
            mid = num(toy.dec(h.mid), 30, INK).move_to([0, BAR_Y - 0.6, 0])
            half = Rectangle(width=W / 2, height=0.7, stroke_width=0, fill_color=MANT_C, fill_opacity=0.3)
            half.move_to([(W / 4) * (1 if h.bit else -1), BAR_Y, 0])
            self.play(ShowCreation(tick), FadeIn(mid), run_time=0.5)
            g = num(str(h.bit), 48, MANT_C).move_to(half).shift(0.02 * UP)
            self.play(FadeIn(half), FadeIn(g, scale=0.6), run_time=0.5)
            self.bring_to_back(half)
            self.bring_to_back(view[0])
            d = num(str(h.bit), 40, MANT_C).move_to([bit_x(k), BITS_Y, 0])
            lo, hi = (h.mid, h.hi) if h.bit else (h.lo, h.mid)
            self.play(Transform(g, d), FadeOut(slots[k]), Transform(rul, ruler(k + 1, lo)), run_time=0.6)
            self.bring_to_front(pin)
            got.add(g)
            side = "right" if h.bit else "left"
            self.say(f"{XS} {'≥' if h.bit else '<'} {toy.dec(h.mid)} → {side} half → {h.bit}", MANT_C if k < 3 else SOFT)
            self.beat()
            new = interval(lo, hi)
            self.play(half.animate.stretch_to_fit_width(W).move_to(view[0]).set_fill(opacity=0),
                      FadeOut(tick), FadeOut(mid), Transform(view, new), run_time=0.7)
            self.remove(half)

        self.say(f"{XS} sits exactly on a tick → every later half is the left one", GOLD)
        self.beat()
        zeros = VGroup(*[num("0", 40, DIM).move_to([bit_x(i), BITS_Y, 0]) for i in range(len(toy.HALVES), toy.MBITS)])
        self.play(FadeOut(slots[len(toy.HALVES):]), LaggedStartMap(FadeIn, zeros, lag_ratio=0.04), run_time=1.0)
        allbits = VGroup(got, zeros)
        br = Brace(allbits, DOWN, buff=0.15).set_color(MANT_C)
        bl = num("fp32 keeps 23 halvings → 2²³ equal slots, each 2⁻¹⁹ wide", 30, MANT_C).next_to(br, DOWN, buff=0.12)
        self.play(GrowFromCenter(br), FadeIn(bl))
        self.say(f"precision = how many times we may halve the window")
        self.beat()
        self.clear_all()

    def summary(self):
        rows = VGroup(
            VGroup(num("sign", 40, SIGN_C), num("right of 0", 36, INK), num("→ 0", 36, SIGN_C)),
            VGroup(num("range", 40, EXP_C), num("window [2⁴, 2⁵) = [16, 32)", 36, INK), num("→ exponent 4", 36, EXP_C)),
            VGroup(num("offset", 40, MANT_C), num(f"slot {toy.SLOT32:,} of 2²³", 36, INK), num("→ 0001001 0…0", 36, MANT_C)),
        )
        for i, r in enumerate(rows):
            y = 1.6 - i * 1.0
            r[0].move_to([-4.2, y, 0], aligned_edge=RIGHT)
            r[1].move_to([-3.6, y, 0], aligned_edge=LEFT)
            r[2].move_to([2.6, y, 0], aligned_edge=LEFT)
        for i, r in enumerate(rows):
            self.play(FadeIn(r, shift=0.15 * RIGHT), run_time=0.6)
            if i < 2:
                self.beat()
        eq = M(r"17.125 = +\left(16 + 589{,}824 \times 2^{-19}\right)", 52, INK,
               t2c={"16": EXP_C, "589{,}824": MANT_C}).move_to([0, -1.75, 0])
        self.play(Write(eq))
        self.say("next lessons: turn these three into the 32 bits", ACCENT)
        self.beat()
        self.clear_all()


split_sections(L4_Window, globals())
