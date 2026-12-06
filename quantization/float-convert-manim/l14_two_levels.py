"""Lesson 14 · why NVFP4 needs two scales: one scale per 16 values (outliers), an E4M3 scale instead of a
power of two (MXFP4 wastes FP4's top binade), and an FP32 tensor scale (E4M3's own range is small)."""
import math
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

X = toy.NV_BLOCK


class L14_TwoLevels(Lesson):
    NUM, TITLE, SUB = 14, "NVFP4: why two scales?", "FP4 alone covers 3.6 binades"
    SECTIONS = ["title", "outlier", "mx", "two"]
    TOPICS = {"outlier": "one scale for many values: outliers win", "mx": "MXFP4: a power-of-2 scale wastes codes",
              "two": "NVFP4: FP32 per tensor + E4M3 per 16"}

    def outlier(self):
        g = Grid16(toy.OUTLIER)
        t = block_title("16 activations, one scale")
        P = Panel(self)
        self.play(FadeIn(g.group), FadeIn(t))
        P.head("blog · the outlier problem")
        self.say("FP4's largest value is 6: map the block's largest to it")
        self.beat()

        self.play(g.mark(4, GOLD))
        P.eq(r"s = \frac{\text{amax}}{6} = \frac{8}{6}", t2c={"8": GOLD})
        self.say("the outlier 8 sets the scale for all 16", GOLD)
        self.beat()

        P.eq(r"q_i = \mathrm{E2M1}(x_i / s)")
        cols = [PINK if q == 0 and x != 0 else ACCENT for q, x in zip(toy.OUT_Q, toy.OUTLIER)]
        self.play(*g.show(toy.OUT_Q, cols))
        zeros = sum(1 for c in cols if c == PINK)
        self.say(f"{zeros} of 16 round to 0", PINK)
        self.beat()

        P.eq(r"\hat x_i = q_i \cdot s")
        self.play(*g.show(toy.OUT_DEQ, cols))
        self.say("decoded: the small values are gone (100% error)", PINK)
        self.beat()
        P.text("fix 1: small blocks, each with its own scale", 30, ACCENT)
        self.say("that is micro-scaling (MX): blocks of 16 or 32", ACCENT)
        self.beat()
        self.clear_all()

    def mx(self):
        s, k, q, deq, mse = toy.MX
        g = Grid16(X)
        t = block_title("our block: 16 values")
        P = Panel(self)
        self.play(FadeIn(g.group), FadeIn(t))
        P.head("paper App. B.4 · MXFP4: scale = a power of 2 (UE8M0)")
        self.say("MXFP4 stores the scale as a power of 2 only")
        self.beat()

        self.play(g.mark(9, GOLD))
        P.eq(r"\frac{\text{amax}_b}{6} = \frac{7.2}{6} = 1.2", t2c={"7.2": GOLD})
        self.say("ideal scale 1.2, but only 1, 2, 4 … can be stored")
        self.beat()
        P.eq(r"s = 2^{\lceil \log_2 1.2 \rceil} = 2^{\lceil 0.26 \rceil} = 2^1 = 2")
        self.say("round the exponent up, so the largest value still fits")
        self.beat()

        P.eq(r"x_i / s = x_i / 2")
        self.play(*g.show([a / s for a in X]))
        self.say("the largest value lands at −3.6, not −6", GOLD)
        self.beat()

        line, px = fp4_line(-6.4, -1.1, -1.75)
        used = {abs(a) for a in q}
        dots = VGroup(*[Dot([px(v), -1.75, 0], radius=0.09, fill_color=ACCENT if v in used else PINK)
                        for v in toy.FP4_LEVELS])
        lab = num("FP4 codes used by this block", 24, DIM).move_to([-3.75, -1.25, 0])
        self.play(FadeIn(line), FadeIn(dots), FadeIn(lab))
        self.say("3 and 6 are never used: the top binade is wasted", PINK)
        self.beat()

        P.text("worst case amax = 3 + δ (paper B.4):", 28, SOFT)
        P.eq(r"\log_2\tfrac{3}{0.5} = 2.58 \quad\text{of}\quad \log_2\tfrac{6}{0.5} = 3.58\ \text{binades}", 36, PINK)
        self.say("almost one binade of FP4's 3.6 lost", PINK)
        self.beat()
        P.text("fix 2: store the scale in E4M3 (3 mantissa bits)", 30, ACCENT)
        self.say("then the block max lands close to 6", ACCENT)
        self.beat()
        self.clear_all()

    def two(self):
        src = num("paper §2 · blog 'Why two levels?'", 24, DIM).move_to([0, 3.35, 0])
        self.play(FadeIn(src))
        lo, hi = float(toy.min_sub(toy.E4M3)), float(toy.max_val(toy.E4M3))
        eq = M(r"\mathrm{block\ scale} = \tfrac{\text{amax}_b}{6} \;\in\; [\,2^{-9},\ 448\,]", 44, INK).move_to([0, 2.4, 0])
        self.play(Write(eq))
        self.say("an E4M3 scale can only hold 0.002 … 448")
        self.beat()

        cases = VGroup(
            VGroup(num("weights near 10⁻⁴:", 32, SOFT), num(f"block max ÷ 6 ≈ 2 × 10⁻⁵ < {lo:.4f} → underflow", 32, PINK)),
            VGroup(num("activations near 10⁴:", 32, SOFT), num("block max ÷ 6 ≈ 1667 > 448 → overflow", 32, PINK)),
        )
        for i, c in enumerate(cases):
            c.arrange(RIGHT, buff=0.3).move_to([0, 1.2 - i * 0.75, 0])
        self.play(LaggedStartMap(FadeIn, cases, lag_ratio=0.3))
        self.say("E4M3 has only ~18 binades of its own", PINK)
        self.beat()

        lv1 = block("level 1 · FP32 · one per tensor", 6.2, 0.85, BLUE, 28)
        lv2 = block("level 2 · E4M3 · one per 16 values", 6.2, 0.85, EXP_C, 28)
        lv3 = block("elements · FP4 E2M1 · 4 bits each", 6.2, 0.85, MANT_C, 28)
        stack = VGroup(lv1, lv2, lv3).arrange(DOWN, buff=0.35).move_to([0, -0.15, 0])
        arrows = VGroup(*[arrow(stack[i].get_bottom(), stack[i + 1].get_top(), SOFT, buff=0.04) for i in range(2)])
        self.play(FadeOut(cases), eq.animate.shift(0.3 * UP))
        self.play(LaggedStart(FadeIn(lv1), GrowArrow(arrows[0]), FadeIn(lv2), GrowArrow(arrows[1]), FadeIn(lv3), lag_ratio=0.3),
                  run_time=1.6)
        self.say("FP32 fits the tensor to E4M3 · E4M3 fits each block to FP4", ACCENT)
        self.beat()
        cost = num("16 × 4 bits + 8 bits = 72 bits per block → 4.5 bits per value", 30, GOLD).next_to(stack, DOWN, buff=0.35)
        self.play(FadeIn(cost))
        self.say("next: walk our block through every step")
        self.beat()
        self.clear_all()


split_sections(L14_TwoLevels, globals())
