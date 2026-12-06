"""Lesson 17 · encode the 16 values (paper Eq. 4, blog steps 5–6): S_enc,b = 1/(160 · S_dec) = 0.84,
v = 0.84·x, clamp to ±6 (−6.048 → −6, only in the blog's code), RNE to E2M1 → 4-bit codes."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

N = toy.NVX
MIDS = [toy.F(s) for s in ("0.25", "0.75", "1.25", "1.75", "2.5", "3.5", "5")]


class L17_Encode(Lesson):
    NUM, TITLE, SUB = 17, "Encode the 16 values", "scale · clamp · round to FP4"
    SECTIONS = ["title", "scale", "clamp", "round"]
    TOPICS = {"scale": "the real encode scale: 134.4 / 160 = 0.84", "clamp": "v = 0.84 · x, clamp to ±6",
              "round": "round to nearest even → 4-bit codes"}

    def scale(self):
        P = Panel(self)
        g = Grid16(N.x)
        self.play(FadeIn(g.group), FadeIn(block_title("our block")))
        P.head("paper App. B.2 · blog step 5")
        P.eq(r"S_{enc,b} = \frac{1}{\mathrm{FP32}(s_b) \cdot S_{dec}}")
        self.say("encode with the scale that was actually stored")
        self.beat()
        P.eq(r"= \frac{1}{160 \cdot \frac{1}{134.4}} = \frac{134.4}{160} = 0.84", t2c={"0.84": ACCENT})
        self.say("one multiplier for the whole block: 0.84", ACCENT)
        self.beat()
        P.eq(r"\text{ideal}\ \tfrac{6}{7.2} = 0.8333 \quad\to\quad 0.84\ \text{is}\ 0.8\%\ \text{larger}", 34, PINK)
        self.say("the scale rounded down → every value lands 0.8% higher", PINK)
        self.beat()
        P.eq(r"S_{enc,b} \cdot S_{dec} \cdot s_b = 1", 36, SOFT)
        self.say("why: decoding must undo encoding exactly (paper B.2)")
        self.beat()
        self.clear_all()

    def clamp(self):
        P = Panel(self)
        g = Grid16(N.x)
        self.play(FadeIn(g.group), FadeIn(block_title("x")))
        P.head("paper Eq. 4 · blog step 6")
        P.eq(r"v_i = x_i \cdot S_{enc,b} = 0.84\, x_i")
        self.play(*g.show(N.v, MANT_C))
        self.say("all 16 values times 0.84", MANT_C)
        self.beat()

        self.play(g.mark(9, PINK))
        P.eq(r"v_9 = -7.2 \times 0.84 = -6.048 \;<\; -6", t2c={"-6.048": PINK})
        self.say("−6.048 is past FP4's largest value", PINK)
        self.beat()
        P.eq(r"v_i \leftarrow \mathrm{clamp}(v_i, -6, 6)")
        new = list(N.v)
        new[9] = toy.F(-6)
        self.play(*g.show(new, [PINK if i == 9 else MANT_C for i in range(16)]))
        P.text("this clamp is only in the blog's code,", 26, GOLD)
        P.text("not in the paper's or the blog's equations", 26, GOLD)
        self.say("without it, the block max could overflow FP4", GOLD)
        self.beat()
        self.clear_all()

    def round(self):
        P = Panel(self)
        vals = list(N.v)
        vals[9] = toy.F(-6)
        g = Grid16(vals, MANT_C)
        self.play(FadeIn(g.group), FadeIn(block_title("v (scaled, clamped)")))
        P.head("blog: round_to_nearest_even")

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

        self.play(*g.show(N.codes, cols, size=32))
        P.text("code = sign · exponent (2) · mantissa (1)", 26, SOFT)
        self.say("stored: 16 codes × 4 bits", ACCENT)
        self.beat()
        self.clear_all()


split_sections(L17_Encode, globals())
