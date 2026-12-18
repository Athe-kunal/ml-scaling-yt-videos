"""Lesson 11 · FP4 E2M1: all 16 codes decoded with the one rule, the uneven number line, and rounding into it."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
import toy

S = toy.E2M1
X0, UNIT = -5.4, 1.8          # number line: value v sits at X0 + v·UNIT
LINE_Y = 0.6


def at(v):
    return np.array([X0 + float(v) * UNIT, LINE_Y, 0])


def fmt(v):
    return toy.dec(toy.F(v)) if v else "0"


class L11_FP4(Lesson):
    NUM, TITLE, SUB = 11, "FP4: E2M1", "16 codes, every one a number"
    NB = "§1"
    SECTIONS = ["title", "codes", "line"]
    TOPICS = {"codes": "all 8 positive codes by the rule", "line": "the number line · rounding into it"}

    def codes(self):
        rule = VGroup(num("bias = 2¹ − 1 = 1", 32, SOFT), num("E = 00 → 0.m × 2⁰", 32, SOFT),
                      num("E ≥ 01 → 1.m × 2ᴱ⁻¹", 32, SOFT)).arrange(RIGHT, buff=0.9).move_to([0, 3.15, 0])
        self.play(FadeIn(rule))
        self.say("1 sign · 2 exponent · 1 mantissa bit")
        self.beat()

        xs = [-4.3, -1.6, 1.6, 4.3]
        head = VGroup(*[num(h, 28, DIM).move_to([x, 2.35, 0]) for h, x in zip(["bits", "E", "rule", "value"], xs)])
        rows = VGroup()
        for i, (bits, v) in enumerate(toy.FP4_CODES):
            y = 1.75 - i * 0.56
            e, m = int(bits[1:3], 2), bits[3]
            how = f"0.{m} × 2⁰" if e == 0 else f"1.{m} × 2{toy.sup(e - 1)}"
            rows.add(VGroup(fieldbits(bits, S, 32).move_to([xs[0], y, 0]),
                            num(f"{bits[1:3]} = {e}", 30, EXP_C).move_to([xs[1], y, 0]),
                            num(how, 32, INK).move_to([xs[2], y, 0]),
                            num(fmt(v), 34, ACCENT).move_to([xs[3], y, 0])))
        self.play(FadeIn(head))
        caps = ["E = 00: subnormal → 0 and 0.5", "E = 01: 1 and 1.5", "E = 10: 2 and 3",
                "E = 11: 4 and 6 — still numbers, no Inf / NaN"]
        for k in range(4):
            g = rows[2 * k: 2 * k + 2]
            self.play(LaggedStartMap(FadeIn, g, shift=0.1 * RIGHT, lag_ratio=0.3))
            if k == 0:
                tagl = num("subnormal", 26, PINK).next_to(g, RIGHT, buff=0.25)
                self.play(FadeIn(tagl))
            self.say(caps[k], PINK if k in (0, 3) else SOFT)
            self.beat()
        self.say("sign bit 1 → −0 … −6: 16 codes in all")
        self.beat()
        self.clear_all()

    def line(self):
        vals = [v for _, v in toy.FP4_CODES]
        axis = Line(at(0) + 0.3 * LEFT, at(6) + 0.3 * RIGHT, stroke_color=RULE, stroke_width=3)
        ticks = VGroup(*[Line(at(v) + 0.18 * DOWN, at(v) + 0.18 * UP, stroke_color=ACCENT, stroke_width=4) for v in vals])
        labels = VGroup(*[num(fmt(v), 30, INK).next_to(at(v), DOWN, buff=0.3) for v in vals])
        self.play(ShowCreation(axis), LaggedStartMap(ShowCreation, ticks, lag_ratio=0.1), LaggedStartMap(FadeIn, labels, lag_ratio=0.1))
        self.say("the 8 positive values")
        self.beat()

        gaps = VGroup()
        for a, b, g, col in [(0, 2, "gap 0.5", BLUE), (2, 4, "gap 1", GOLD), (4, 6, "gap 2", PINK)]:
            br = Brace(Line(at(a), at(b)), UP, buff=0.3).set_color(col)
            gaps.add(VGroup(br, num(g, 28, col).next_to(br, UP, buff=0.08)))
        self.play(LaggedStartMap(FadeIn, gaps, lag_ratio=0.3))
        self.say("the gap doubles every binade")
        self.beat()

        cases = [(toy.F(1, 10), "0.1 → nearest is 0"),
                 (toy.F(5, 2), "2.5: tie 2 ↔ 3 → even code 0100 → 2"),
                 (toy.X, f"{toy.dec(toy.X)} > 6 → clamps to 6 (no Inf)")]
        prev = None
        for x, cap in cases:
            q = toy.code_value(toy.encode_small(x, S), S)
            src = at(min(x, toy.F(63, 10))) + 2.0 * DOWN
            dot = Dot(src, radius=0.09, fill_color=GOLD)
            lab = num(("→ " if x > 6 else "") + toy.dec(x), 30, GOLD).next_to(dot, DOWN, buff=0.18)
            arr = arrow(src + 0.12 * UP, at(q) + 0.8 * DOWN, GOLD, thick=4)
            hit = Circle(radius=0.22, stroke_color=GOLD, stroke_width=4).move_to(at(q))
            grp = VGroup(dot, lab, arr, hit)
            self.play(*([FadeOut(prev)] if prev else []), FadeIn(VGroup(dot, lab)))
            self.play(GrowArrow(arr), ShowCreation(hit))
            self.say(cap, GOLD)
            self.beat()
            prev = grp
        self.clear_all()


split_sections(L11_FP4, globals())
