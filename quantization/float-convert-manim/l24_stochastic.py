"""Lesson 24 · stochastic rounding (paper §4.4, blog 'Stochastic Rounding'): 2.604 → 3 w.p. 0.604, → 2 w.p. 0.396,
unbiased on average; used on gradients only. Flags the blog's spacing-1 formula and its near-zero code bug."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

V = toy.SR_V
LO, HI, P_HI = toy.sr_probs(V)
X0, X1, LY = -6.3, -1.0, 1.3


def px(v):
    return X0 + float(v - LO) / float(HI - LO) * (X1 - X0)


class L24_Stochastic(Lesson):
    NUM, TITLE, SUB = 24, "Stochastic rounding", "right on average, for gradients"
    NB = "§8"
    SECTIONS = ["title", "bias", "sr", "where", "cue"]
    TOPICS = {"cue": "→ notebook §8: stochastic rounding", "bias": "round-to-nearest is biased: 2.604 → 3 every time", "sr": "round up with probability 0.604",
              "where": "gradients only · two common mistakes"}

    def line(self):
        ln = Line([X0, LY, 0], [X1, LY, 0], stroke_color=RULE, stroke_width=3)
        ends = VGroup(*[VGroup(Line([px(v), LY - 0.15, 0], [px(v), LY + 0.15, 0], stroke_color=SOFT, stroke_width=3),
                               num(fx(v), 32, SOFT).move_to([px(v), LY - 0.45, 0])) for v in (LO, HI)])
        mk = VGroup(Dot([px(V), LY, 0], radius=0.09, fill_color=MANT_C), num(fx(V), 28, MANT_C).move_to([px(V), LY + 0.45, 0]))
        cap = num("element 2 after scaling (lesson 20)", 24, DIM).move_to([(X0 + X1) / 2, LY + 1.1, 0])
        return VGroup(ln, ends, mk, cap)

    def bias(self):
        P = Panel(self)
        L = self.line()
        self.play(FadeIn(L))
        P.head("why gradients need something else")
        self.say("2.604 sits between FP4 values 2 and 3")
        self.beat()
        a = arrow([px(V), LY - 0.75, 0], [px(HI), LY - 0.75, 0], ACCENT, thick=3, tip=0.4)
        self.play(GrowArrow(a))
        P.eq(r"\mathrm{RNE}(2.604) = 3 \quad \text{every time}".replace(r"\quad \text{every time}", r"\quad\text{always}"))
        self.say("round to nearest: always 3", ACCENT)
        self.beat()
        P.eq(r"\text{error} = +0.396 \ \text{per step}", 38, PINK)
        P.eq(r"1000\ \text{steps:}\ \ \sum \text{error} = +396", 38, PINK)
        self.say("a small gradient pushed the same way every step adds up", PINK)
        self.beat()
        self.clear_all()

    def sr(self):
        P = Panel(self)
        L = self.line()
        self.play(FadeIn(L))
        P.head("SR: pick a neighbour at random")
        P.eq(r"P(\to \text{hi}) = \frac{v - \text{lo}}{\text{hi} - \text{lo}} = \frac{2.604 - 2}{3 - 2} = 0.604", 36,
             t2c={"0.604": ACCENT})
        self.say("the closer neighbour is more likely", ACCENT)
        self.beat()
        y = LY - 0.85
        lo_bar = Rectangle(width=(X1 - X0) * float(1 - P_HI), height=0.4, stroke_width=0, fill_color=BLUE, fill_opacity=0.7)
        hi_bar = Rectangle(width=(X1 - X0) * float(P_HI), height=0.4, stroke_width=0, fill_color=ACCENT, fill_opacity=0.7)
        VGroup(lo_bar, hi_bar).arrange(RIGHT, buff=0).move_to([(X0 + X1) / 2, y, 0])
        bl = VGroup(num("→ 2: 0.396", 26, BLUE).next_to(lo_bar, DOWN, buff=0.12),
                    num("→ 3: 0.604", 26, ACCENT).next_to(hi_bar, DOWN, buff=0.12))
        self.play(GrowFromEdge(lo_bar, LEFT), GrowFromEdge(hi_bar, RIGHT), FadeIn(bl))
        P.eq(r"\mathbb{E}[q] = 0.604 \cdot 3 + 0.396 \cdot 2 = 2.604", 38, t2c={"2.604": ACCENT})
        self.say("on average exactly 2.604: unbiased", ACCENT)
        self.beat()

        tbl = VGroup(*[VGroup(num(f"{n:,} draws", 26, SOFT), num(f"mean {m:.4f}", 26, ACCENT if n >= 1000 else INK))
                       .arrange(RIGHT, buff=0.4) for n, m in toy.SR_MEANS]).arrange(DOWN, aligned_edge=RIGHT, buff=0.12)
        tbl.move_to([-3.6, -1.7, 0])
        self.play(LaggedStartMap(FadeIn, tbl, lag_ratio=0.2), run_time=1.2)
        P.text("cost: more noise per value (variance)", 28, PINK)
        self.say("each draw is noisier, the average converges", SOFT)
        self.beat()
        self.clear_all()

    def where(self):
        src = num("paper §4.4", 24, DIM).move_to([0, 3.35, 0])
        rows = VGroup(
            num("SR:  gradients ∂y entering Dgrad and Wgrad", 32, ACCENT),
            num("RNE:  weights and activations (SR there made training diverge)", 32, SOFT),
            num("Blackwell converts to FP4 with SR in hardware", 28, DIM),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([0, 2.0, 0])
        self.play(FadeIn(src), LaggedStartMap(FadeIn, rows, lag_ratio=0.3))
        self.say("forward tensors want low error · gradients want no bias")
        self.beat()

        flaws = VGroup(
            num("Two common mistakes:", 30, GOLD),
            num("1. P(⌈x⌉) = x − ⌊x⌋ is true only when the gap is 1", 28, INK),
            num("    use (v − lo) / (hi − lo)", 28, SOFT),
            num(f"2. taking the 2 nearest table entries breaks for |v| < 0.25:", 28, INK),
            num(f"    v = {fx(toy.SR_SMALL)} should give 0.5 with P = {fx(toy.sr_probs(toy.SR_SMALL)[2])}, they are +0 and −0, so it gives 0", 28, SOFT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([0, -1.2, 0])
        self.play(FadeIn(flaws[:3]))
        self.say("FP4 gaps are 0.5, 1 or 2, not 1", GOLD)
        self.beat()
        self.play(FadeIn(flaws[3:]))
        self.say("the 2 nearest entries are +0 and −0, so 0.5 is never picked", GOLD)
        self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§8", "stochastic rounding", ['fp4_neighbours', 'stochastic_round'])


split_sections(L24_Stochastic, globals())
