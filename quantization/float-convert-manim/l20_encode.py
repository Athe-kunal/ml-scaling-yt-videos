"""Lesson 20 · encode the 16 values (paper Eq. 4, blog steps 5–6): S_enc,b = 1/(160 · S_dec) = 0.84,
v = 0.84·x, clamp to ±6 (−6.048 → −6, only in the blog's code), RNE to E2M1 → 4-bit codes."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

N = toy.NVX


class L20_Encode(Lesson):
    NUM, TITLE, SUB = 20, "Encode the 16 values", "scale · clamp · round to FP4"
    NB = "§5"
    SECTIONS = ["title", "scale", "clamp", "round"]
    TOPICS = {"scale": "the real encode scale: 134.4 / 160 = 0.84", "clamp": "v = 0.84 · x, clamp to ±6",
              "round": "round + encode + pack (lesson 15)"}

    def scale(self):
        P = Panel(self)
        g = Grid16(N.x)
        self.play(FadeIn(g.group), FadeIn(block_title("our block")))
        P.head("encode with the stored scale")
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
        self.say("why: decoding must undo encoding exactly")
        self.beat()
        self.clear_all()

    def clamp(self):
        P = Panel(self)
        g = Grid16(N.x)
        self.play(FadeIn(g.group), FadeIn(block_title("x")))
        P.head("paper Eq. 4")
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
        P.text("this clamp is not in the paper's equations,", 26, GOLD)
        P.text("but the code needs it", 26, GOLD)
        self.say("without it, the block max could overflow FP4", GOLD)
        self.beat()
        self.clear_all()

    def round(self):
        P = Panel(self)
        vals = list(N.v)
        vals[9] = toy.F(-6)
        g = Grid16(vals, MANT_C)
        self.play(FadeIn(g.group), FadeIn(block_title("v (scaled, clamped)")))
        P.head("round · encode · pack: lesson 15")
        P.eq(r"q_i = \mathrm{E2M1}(v_i)")
        cols = [PINK if q == 0 and x != 0 else ACCENT for q, x in zip(N.q, N.x)]
        self.play(*g.show(N.q, cols))
        self.say("round to FP4 exactly as in lesson 15: 4 small values become 0", PINK)
        self.beat()
        self.play(*g.show(N.codes, cols, size=32))
        P.text("these are lesson 15's 16 codes", 28, SOFT)
        P.text("packed: [144, 5, 11, 148, 242, 32, 105, 192]", 28, ACCENT)
        self.say("the same codes, the same 8 bytes", ACCENT)
        self.beat()
        self.clear_all()

split_sections(L20_Encode, globals())
