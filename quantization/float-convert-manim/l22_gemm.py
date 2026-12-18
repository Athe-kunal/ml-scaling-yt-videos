"""Lesson 22 · the blockwise GEMM (paper Eq. 5, blog 'NVFP4 Blockwise GEMM'): Σ q_x·q_w in FP32, × both
E4M3 block scales inside the K loop, × α = amax_x·amax_w / 2688² once at the end."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

X, W = toy.NVX, toy.NVW
CW, CG = 0.74, 0.06


def row(vals, y, color, size=24):
    g = VGroup()
    for k, v in enumerate(vals):
        x = (k - 7.5) * (CW + CG) + 0.55
        r = Rectangle(width=CW, height=0.55, stroke_color=RULE, stroke_width=1.5, fill_color=PANEL, fill_opacity=1).move_to([x, y, 0])
        t = num(fx(v, 2), size, color)
        if t.get_width() > CW - 0.08:
            t.scale((CW - 0.08) / t.get_width())
        g.add(VGroup(r, t.move_to(r)))
    return g


class L22_Gemm(Lesson):
    NUM, TITLE, SUB = 22, "The blockwise GEMM", "where the two scales are applied"
    NB = "§6"
    SECTIONS = ["title", "dot", "cue"]
    TOPICS = {"cue": "→ notebook §6: the blockwise FP4 GEMM", "dot": "one block of a dot product: FP4 × FP4, then scales"}

    def dot(self):
        src = num("paper Eq. 5 · blockwise GEMM", 24, DIM).move_to([0, 3.4, 0])
        rx, rw = row(X.q, 2.55, ACCENT), row(W.q, 1.75, BLUE)
        lx = num("q_x", 26, ACCENT).next_to(rx, LEFT, buff=0.2)
        lw = num("q_w", 26, BLUE).next_to(rw, LEFT, buff=0.2)
        sx = num(f"x: s_b = {fx(X.s_b)}, tensor amax {fx(X.amax_t)}", 24, ACCENT)
        sw = num(f"w: s_b = {fx(W.s_b)}, tensor amax {fx(W.amax_t)}", 24, BLUE)
        VGroup(sx, sw).arrange(RIGHT, buff=1.0).next_to(rw, DOWN, buff=0.25)
        self.play(FadeIn(src), FadeIn(rx), FadeIn(lx))
        self.say("our block x, already encoded (lesson 20)", ACCENT)
        self.beat()
        self.play(FadeIn(rw), FadeIn(lw), FadeIn(sx), FadeIn(sw))
        self.say("a weight block w, encoded the same way: its scale is 256", BLUE)
        self.beat()

        prods = [a * b for a, b in zip(X.q, W.q)]
        rp = row(prods, 0.55, GOLD)
        lp = num("q_x·q_w", 26, GOLD).next_to(rp, LEFT, buff=0.2)
        self.play(*[TransformFromCopy(VGroup(rx[k][1], rw[k][1]), rp[k]) for k in range(16)], FadeIn(lp), run_time=1.2)
        self.say("16 products of 4-bit numbers: tiny, exact", GOLD)
        self.beat()

        eqs = VGroup()
        def add(tex, color=INK, t2c=None):
            m = M(tex, 36, color, t2c=t2c)
            m.next_to(eqs[-1] if len(eqs) else rp, DOWN, buff=0.3)
            m.set_x(0)
            eqs.add(m)
            self.play(FadeIn(m, shift=0.1 * DOWN), run_time=0.7)
        add(r"\sum_{k \in b} q^x_k\, q^w_k = " + fx(toy.DOT_Q), t2c={fx(toy.DOT_Q): GOLD})
        self.say("accumulate in FP32")
        self.beat()
        add(r"s^x_b \cdot s^w_b \cdot 3.25 = 160 \cdot 256 \cdot 3.25 = 133{,}120", t2c={"133{,}120": EXP_C})
        self.say("block scales: applied per block of 16, inside the K loop", EXP_C)
        self.beat()
        add(r"\alpha = \frac{\text{amax}_x \cdot \text{amax}_w}{2688^2} = \frac{20 \cdot 5}{7{,}225{,}344} \;\to\; "
            r"\alpha \cdot 133{,}120 = " + fx(toy.DOT_NV, 4), t2c={fx(toy.DOT_NV, 4): ACCENT})
        self.say("tensor scales: applied once, to the final sum", ACCENT)
        self.beat()
        self.say(f"exact x · w = {fx(toy.DOT_TRUE, 3)}: rounding 16 values each gave {fx(toy.DOT_NV, 3)}")
        self.beat()
        self.say("a K = 4096 dot product sums 256 such blocks")
        self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§6", "the blockwise FP4 GEMM", ['gemm', 'blockwise_quantized_gemm_ref'])


split_sections(L22_Gemm, globals())
