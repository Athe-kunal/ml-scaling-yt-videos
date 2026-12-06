"""Lesson 15 · level 1, the FP32 tensor scale (paper Eq. 1): S_enc = 6·448 / amax_x = 2688 / 20 = 134.4,
chosen so the tensor's largest block scale lands exactly on E4M3's max, 448."""
import math
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

N = toy.NVX
# a toy tensor of 6 blocks: their amaxes (ours is the 7.2 block; another block holds the tensor max 20)
BLOCK_AMAX = [toy.F(s) for s in ("7.2", "1.3", "20", "0.4", "11.5", "2.6")]
OURS = 0


class L15_TensorScale(Lesson):
    NUM, TITLE, SUB = 15, "Level 1: the tensor scale", "one FP32 number for the whole tensor"
    SECTIONS = ["title", "amax", "why448"]
    TOPICS = {"amax": "tensor amax 20 → S_enc = 2688 / 20 = 134.4", "why448": "why 6 · 448: the largest block lands on 448"}

    def blocks(self, y=1.75):
        w, gap, x0 = 0.86, 0.12, -6.55
        g = VGroup()
        for i, a in enumerate(BLOCK_AMAX):
            r = Rectangle(width=w, height=0.62, stroke_color=GOLD if i == OURS else RULE, stroke_width=3 if i == OURS else 2,
                          fill_color=PANEL, fill_opacity=1).move_to([x0 + w / 2 + i * (w + gap), y, 0])
            lab = num(fx(a), 26, GOLD if i == OURS else INK).move_to(r)
            g.add(VGroup(r, lab))
        head = num("a tensor = many blocks of 16 · block max shown", 24, DIM).next_to(g, UP, buff=0.22)
        ours = num("ours", 22, GOLD).next_to(g[OURS], DOWN, buff=0.12)
        return g, head, ours

    def amax(self):
        g, head, ours = self.blocks()
        P = Panel(self)
        self.play(FadeIn(head), LaggedStartMap(FadeIn, g, lag_ratio=0.1), FadeIn(ours))
        P.head("paper Eq. 1 · blog step 1–2")
        self.say("our block is one of many in the tensor")
        self.beat()

        top = max(range(len(BLOCK_AMAX)), key=lambda i: BLOCK_AMAX[i])
        self.play(g[top][0].animate.set_stroke(ACCENT, 4), Indicate(g[top][1], color=ACCENT))
        P.eq(r"\text{amax}_x = \max_i |x_i| = 20", t2c={"20": ACCENT})
        self.say("one pass over the whole tensor: its largest |x| is 20", ACCENT)
        self.beat()

        P.eq(r"S_{enc} = \frac{6 \cdot 448}{\text{amax}_x} = \frac{2688}{20} = 134.4", t2c={"134.4": BLUE})
        self.say("encode scale, stored as FP32", BLUE)
        self.beat()
        P.eq(r"S_{dec} = \frac{1}{S_{enc}} = \frac{1}{134.4} \approx 0.00744", t2c={"0.00744": BLUE})
        self.say("decode scale: applied once, after the GEMM")
        self.beat()
        P.text("6 = FP4's max  ·  448 = E4M3's max", 28, DIM)
        P.text("cost: one extra read of the tensor for amax", 28, DIM)
        self.say("the paper notes this extra memory pass")
        self.beat()
        self.clear_all()

    def why448(self):
        g, head, ours = self.blocks()
        P = Panel(self)
        self.play(FadeIn(head), FadeIn(g), FadeIn(ours))
        P.head("paper App. B.2: why 6 · 448?")
        P.eq(r"\mathrm{block\ scale} = S_{enc}\cdot\frac{\text{amax}_b}{6}")
        self.say("every block's scale gets multiplied by 134.4")
        self.beat()

        # E4M3's range on a log axis, its top 9 binades (1 … 448); it continues down to 2⁻⁹
        lo, hi = 0, math.log2(448)
        x0, x1, y = -6.5, -0.9, -0.55
        px = lambda v: x0 + (math.log2(float(v)) - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
        axis = Line([x0, y, 0], [x1, y, 0], stroke_color=EXP_C, stroke_width=4)
        ends = VGroup(num("1", 24, EXP_C).next_to(axis.get_start(), DOWN, buff=0.15))
        al = num("E4M3 range, log scale (continues down to 2⁻⁹):", 24, EXP_C).next_to(axis, UP, buff=0.7).align_to(axis, LEFT)
        self.play(ShowCreation(axis), FadeIn(ends), FadeIn(al))
        dots, labs = VGroup(), VGroup()
        rank = {a: k for k, a in enumerate(sorted(BLOCK_AMAX))}
        for i, a in enumerate(BLOCK_AMAX):
            v = a / 6 * N.s_enc
            col = GOLD if i == OURS else (ACCENT if a == max(BLOCK_AMAX) else SOFT)
            d = Dot([px(v), y, 0], radius=0.08, fill_color=col)
            dots.add(d)
            labs.add(num(fx(v, 2), 22, col).move_to([px(v), y + (0.36 if rank[a] % 2 == 0 else -0.38), 0]))
        self.play(*[TransformFromCopy(g[i][1], dots[i]) for i in range(len(g))], run_time=1.0)
        self.play(FadeIn(labs))
        self.say("every block's scale now fits inside E4M3")
        self.beat()

        P.eq(r"\max_b S_{enc}\frac{\text{amax}_b}{6} = \frac{2688}{20}\cdot\frac{20}{6} = 448", t2c={"448": ACCENT})
        self.say("the tensor's largest block lands exactly on 448", ACCENT)
        self.beat()
        P.eq(r"\text{ours:}\ 134.4 \cdot \frac{7.2}{6} = 161.28", t2c={"161.28": GOLD})
        self.say("our block: 161.28, next we round it to E4M3", GOLD)
        self.beat()
        self.clear_all()


split_sections(L15_TensorScale, globals())
