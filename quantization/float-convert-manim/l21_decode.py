"""Lesson 21 · decode and measure (paper Eq. 5 implied, blog dequantize_fp4): x̂ = q · 160 · S_dec = q · 25/21,
per-element error, MSE 0.0393, 4.5 bits per value; compared with an unrounded scale and with MXFP4."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

N, E = toy.NVX, toy.NVX_EXACT
MX_MSE = toy.MX[4]


class L21_Decode(Lesson):
    NUM, TITLE, SUB = 21, "Decode and measure", "how close did 4 bits get?"
    NB = "§5"
    SECTIONS = ["title", "decode", "error", "compare", "cue"]
    TOPICS = {"cue": "→ notebook §5: NVFP4: two-level scaling", "decode": "x̂ = q · 160 · S_dec = q · 25/21", "error": "per-value error · MSE 0.0393",
              "compare": "vs an unrounded scale · vs MXFP4"}

    def decode(self):
        P = Panel(self)
        cols = [PINK if q == 0 and x != 0 else ACCENT for q, x in zip(N.q, N.x)]
        g = Grid16(N.q, cols)
        self.play(FadeIn(g.group), FadeIn(block_title("q (FP4)")))
        P.head("dequantize_fp4 · paper Eq. 5")
        P.eq(r"\hat x_i = q_i \cdot \mathrm{FP32}(s_b) \cdot S_{dec}")
        self.say("decode: multiply back by both scales")
        self.beat()
        P.eq(r"= q_i \cdot \frac{160}{134.4} = q_i \cdot \frac{25}{21} \approx q_i \cdot 1.1905", t2c={"1.1905": ACCENT})
        P.text("(ideal: 7.2 / 6 = 1.2)", 26, DIM)
        self.say("one number per block: 1.1905")
        self.beat()
        self.play(*g.show(N.deq, cols))
        self.say("the 16 decoded values")
        self.beat()
        self.play(g.mark(9, GOLD))
        P.eq(r"\hat x_9 = -6 \times 1.1905 = -7.1429 \quad(x_9 = -7.2)", 36, t2c={"-7.1429": GOLD})
        self.say("even the max is off: the scale was rounded down", GOLD)
        self.beat()
        self.clear_all()

    def error(self):
        P = Panel(self)
        g = Grid16(N.x)
        self.play(FadeIn(g.group), FadeIn(block_title("x (original)")))
        P.head("error = x̂ − x")
        P.eq(r"e_i = \hat x_i - x_i")
        cols = [PINK if q == 0 and x != 0 else (GOLD if abs(e) > toy.F(1, 4) else SOFT) for q, x, e in zip(N.q, N.x, N.err)]
        self.play(*g.show(N.err, cols))
        self.say("error per value (pink = rounded to 0, gold = |e| > 0.25)")
        self.beat()
        P.text("4 values flush to 0: 100% relative error", 28, PINK)
        P.text("largest: 3.1 → 3.5714 (+0.4714)", 28, GOLD)
        self.say("small values vanish, mid values move up to half a step")
        self.beat()
        P.eq(r"\mathrm{MSE} = \frac{1}{16}\sum_i e_i^2 = " + fx(N.mse, 4), t2c={fx(N.mse, 4): ACCENT})
        P.text("storage: 16 × 4 + 8 = 72 bits → 4.5 bits per value", 28, SOFT)
        self.say(f"MSE {fx(N.mse, 4)} for 4.5 bits per value", ACCENT)
        self.beat()
        self.clear_all()

    def compare(self):
        rows = [("NVFP4 (E4M3 scale 160)", N.mse, ACCENT), ("NVFP4, scale not rounded (1.2)", E.mse, BLUE),
                ("MXFP4 (power-of-2 scale 2)", MX_MSE, PINK)]
        x0, sc = -1.2, 50.0
        g = VGroup()
        for i, (name, m, col) in enumerate(rows):
            y = 1.6 - i * 1.05
            bar = Rectangle(width=float(m) * sc, height=0.55, stroke_width=0, fill_color=col, fill_opacity=0.75)
            bar.move_to([x0 + float(m) * sc / 2, y, 0])
            g.add(VGroup(num(name, 30, INK).move_to([x0 - 0.3, y, 0], aligned_edge=RIGHT), bar,
                         num(fx(m, 4), 30, col).next_to(bar, RIGHT, buff=0.2)))
        head = num("MSE on our block (lower is better)", 30, DIM).move_to([0, 2.7, 0])
        self.play(FadeIn(head), LaggedStart(*[AnimationGroup(FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2])) for r in g],
                                            lag_ratio=0.3), run_time=1.6)
        self.say("same 16 values, three ways to pick the scale")
        self.beat()
        note1 = num("unrounded scale: 0.9 → 0.75 exactly, a tie → 1 (even)", 28, BLUE).move_to([0, -1.55, 0])
        self.play(FadeIn(note1))
        self.say("rounding the scale to E4M3 happened to help this block", BLUE)
        self.beat()
        note2 = num(f"MXFP4: {fx(MX_MSE / N.mse, 1)}× the error — the top FP4 codes go unused", 28, PINK).move_to([0, -2.2, 0])
        self.play(FadeIn(note2))
        self.say("the E4M3 block scale is what NVFP4 adds", ACCENT)
        self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§5", "NVFP4: two-level scaling", ['blockwise_quantize_nvfp4', 'dequantize_fp4', 'nvfp4_fake_quant', 'quantize_nvfp4'])


split_sections(L21_Decode, globals())
