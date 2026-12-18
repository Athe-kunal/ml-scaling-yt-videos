"""Lesson 9 · one rule for every format: value = (−1)^S × 2^(E − bias) × 1.m, bias = 2^(e−1) − 1, and the
three exponent-field cases (all 0s · normal · all 1s), with the FP8 / FP4 exceptions."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
import toy

LONG = {"E4M3": "FP8 E4M3", "E5M2": "FP8 E5M2", "E2M1": "FP4 E2M1"}
NEW = PINK   # the low-precision formats


def formula(lead="1.m", exp=r"E - \text{bias}", size=52):
    return M(r"x = (-1)^{S} \times 2^{" + exp + r"} \times " + lead, size, INK,
             t2c={"S": SIGN_C, exp: EXP_C, lead: MANT_C})


class L9_General(Lesson):
    NUM, TITLE, SUB = 9, "One rule, any format", "fp32 · fp16 · bf16 · FP8 · FP4"
    NB = "§1"
    SECTIONS = ["title", "rule", "fields"]
    TOPICS = {"rule": "one formula, six formats", "fields": "exponent field: all 0s · normal · all 1s"}

    def rule(self):
        f = formula().move_to([0, 2.95, 0])
        b = M(r"\text{bias} = 2^{e-1} - 1", 44, SOFT, t2c={"e-1": EXP_C}).next_to(f, DOWN, buff=0.35)
        self.play(Write(f))
        self.say("17.125 used this with e = 8, m = 23")
        self.beat()
        self.play(FadeIn(b, shift=0.1 * DOWN))
        self.say("only e and m change between formats")
        self.beat()

        xs = [-4.6, -2.2, -0.9, 0.4, 2.7]
        head = VGroup(*[num(h, 28, c).move_to([x, 1.1, 0]) for h, c, x in
                        zip(["format", "e", "m", "bits", "bias = 2ᵉ⁻¹ − 1"], [DIM, EXP_C, MANT_C, DIM, DIM], xs)])
        rows = VGroup()
        for i, s in enumerate(toy.SPECS):
            y = 0.5 - i * 0.56
            col = NEW if s.name in LONG else INK
            rows.add(VGroup(
                num(LONG.get(s.name, s.name), 32, col).move_to([xs[0], y, 0]),
                num(str(s.ebits), 32, EXP_C).move_to([xs[1], y, 0]),
                num(str(s.mbits), 32, MANT_C).move_to([xs[2], y, 0]),
                num(str(s.nbits), 32, SOFT).move_to([xs[3], y, 0]),
                num(f"2{toy.sup(s.ebits - 1)} − 1 = {s.bias}", 32, INK).move_to([xs[4], y, 0]),
            ))
        self.play(FadeIn(head), LaggedStart(*[FadeIn(r[:4], shift=0.1 * RIGHT) for r in rows[:3]], lag_ratio=0.15))
        self.say("the three you know")
        self.beat()
        self.play(LaggedStart(*[FadeIn(r[:4], shift=0.1 * RIGHT) for r in rows[3:]], lag_ratio=0.2))
        self.say("FP8 and FP4: 8 and 4 bits in total", NEW)
        self.beat()
        self.play(LaggedStart(*[FadeIn(r[4]) for r in rows], lag_ratio=0.12))
        self.say("bias: 127 · 15 · 127 · 7 · 15 · 1")
        self.beat()
        self.clear_all()

    def fields(self):
        head = num("the exponent field picks the rule", 40, SOFT).move_to([0, 3.1, 0])
        s = toy.SPEC["fp32"]
        cases = [
            ("00000000", "all 0s", "zero / subnormal", formula("0.m", r"1 - \text{bias}", 40)),
            ("00000001 … 11111110", "in between", "normal", formula("1.m", r"E - \text{bias}", 40)),
            ("11111111", "all 1s", "Inf (m = 0) · NaN (m ≠ 0)", None),
        ]
        rows = VGroup()
        for i, (bits, what, kind, rule) in enumerate(cases):
            y = 1.9 - i * 1.25
            r = VGroup(num(bits, 30, EXP_C).move_to([-4.6, y + 0.22, 0]),
                       num(what, 26, DIM).move_to([-4.6, y - 0.25, 0]),
                       num(kind, 32, INK).move_to([-1.4, y, 0]).align_to([-2.4, 0, 0], LEFT))
            if rule is not None:
                rule.move_to([3.6, y, 0])
                r.add(rule)
            rows.add(r)
        self.play(FadeIn(head))
        caps = ["E = 0: no hidden 1, exponent fixed at 1 − bias", "the usual case: hidden 1", "reserved for Inf / NaN"]
        for r, c in zip(rows, caps):
            self.play(FadeIn(r, shift=0.1 * RIGHT))
            self.say(c)
            self.beat()

        # the exceptions
        e4, e2 = toy.E4M3, toy.E2M1
        card = lambda t, lines, col: VGroup(num(t, 34, col), *[num(l, 28, SOFT) for l in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        c1 = card("FP8 E4M3", ["all 1s (1111) is a normal binade",
                               f"only S 1111 111 = NaN · no Inf",
                               f"max 0 1111 110 = 1.75 × 2⁸ = {int(toy.max_val(e4))}"], NEW)
        c2 = card("FP4 E2M1", ["no Inf, no NaN",
                               "all 16 codes are numbers",
                               f"max 0 11 1 = 1.5 × 2² = {int(toy.max_val(e2))}"], NEW)
        VGroup(c1, c2).arrange(RIGHT, buff=1.2, aligned_edge=UP).move_to([0, -2.05, 0])
        box = SurroundingRectangle(rows[2], stroke_color=NEW, buff=0.12)
        self.play(ShowCreation(box), FadeIn(c1), FadeIn(c2))
        self.say("tiny formats spend all 1s on numbers", NEW)
        self.beat()
        self.clear_all()


split_sections(L9_General, globals())
