"""Lesson 13 · range in binades = log₂(max ÷ smallest): FP4 covers 3.6 — why NVFP4 scales blocks of 16."""
import math
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
import toy

LONG = {"E4M3": "FP8 E4M3", "E5M2": "FP8 E5M2", "E2M1": "FP4 E2M1"}
ORDER = ["fp32", "bf16", "fp16", "E5M2", "E4M3", "E2M1"]


class L13_Binades(Lesson):
    NUM, TITLE, SUB = 13, "Range in binades", "how many powers of 2 fit"
    NB = "§1"
    SECTIONS = ["title", "count", "compare", "cue"]
    TOPICS = {"cue": "→ notebook §1: FP formats from bits", "count": "binade = one power of 2", "compare": "fp32 277 … FP4 3.6"}

    def count(self):
        # FP4 values on a log₂ axis: each binade is the same width
        x0, w, y = -4.5, 2.4, 0.9
        pos = lambda v: np.array([x0 + (math.log2(float(v)) + 1) * w, y, 0])
        vals = [v for _, v in toy.FP4_CODES if v]
        axis = Line(pos(0.5) + 0.4 * LEFT, pos(6) + 0.4 * RIGHT, stroke_color=RULE, stroke_width=3)
        ticks = VGroup(*[Line(pos(v) + 0.16 * DOWN, pos(v) + 0.16 * UP, stroke_color=ACCENT, stroke_width=4) for v in vals])
        labels = VGroup(*[num(toy.dec(v), 30, INK).next_to(pos(v), DOWN, buff=0.28) for v in vals])
        head = num("FP4 on a log scale: ×2 per step", 34, SOFT).move_to([0, 3.0, 0])
        self.play(FadeIn(head), ShowCreation(axis), LaggedStartMap(ShowCreation, ticks, lag_ratio=0.1), LaggedStartMap(FadeIn, labels, lag_ratio=0.1))
        self.say("powers of 2 are evenly spaced here")
        self.beat()

        cols = [BLUE, GOLD, PURPLE, PINK]
        spans = VGroup()
        for (a, b), col in zip([(0.5, 1), (1, 2), (2, 4), (4, 6)], cols):
            br = Brace(Line(pos(a), pos(b)), UP, buff=0.3).set_color(col)
            spans.add(VGroup(br, num(f"[{toy.dec(toy.F(a))}, {b})" if b < 6 else "[4, 6]", 26, col).next_to(br, UP, buff=0.08)))
        self.play(LaggedStartMap(FadeIn, spans, lag_ratio=0.25))
        self.say("one binade = from x to 2x")
        self.beat()

        eq = M(r"\text{binades} = \log_2 \frac{\text{max}}{\text{smallest}} = \log_2 \frac{6}{0.5} = "
               + f"{toy.binades(toy.E2M1):.1f}", 44, INK).move_to([0, -1.7, 0])
        self.play(Write(eq))
        self.say("FP4 spans only 3.6 binades", PINK)
        self.beat()
        self.clear_all()

    def compare(self):
        x0, scale, cap = -3.2, 0.2, 42           # bar length = binades × scale, axis capped at 42
        rows = VGroup()
        for i, name in enumerate(ORDER):
            s = toy.SPEC[name]
            b = toy.binades(s)
            y = 2.55 - i * 0.78
            col = PINK if name in LONG else BLUE
            length = min(b, cap) * scale
            bar = Rectangle(width=length, height=0.46, stroke_width=0, fill_color=col, fill_opacity=0.75)
            bar.move_to([x0 + length / 2, y, 0])
            val = f"{b:.0f}" if b > 10 else f"{b:.1f}"
            lab = num(("… " if b > cap else "") + val, 30, col).next_to(bar, RIGHT, buff=0.15)
            rows.add(VGroup(num(LONG.get(name, name), 30, INK).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT), bar, lab))
        self.play(LaggedStart(*[AnimationGroup(FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2])) for r in rows], lag_ratio=0.15),
                  run_time=2.0)
        self.say("log₂(max ÷ smallest subnormal)")
        self.beat()

        top, bot = rows[0].get_top()[1] + 0.1, rows[-1].get_bottom()[1] - 0.1
        band = Rectangle(width=10 * scale, height=top - bot, stroke_width=0, fill_color=GOLD, fill_opacity=0.16).move_to([x0 + 15 * scale, (top + bot) / 2, 0])
        bl = num("typical tensor: 10–20 binades", 28, GOLD).next_to(band, DOWN, buff=0.12)
        self.play(FadeIn(band), FadeIn(bl))
        self.bring_to_back(band)
        self.say("E4M3: 18, almost · FP4: 3.6, far short", GOLD)
        self.beat()

        fix = num("NVFP4: give each block of 16 values its own E4M3 scale", 32, ACCENT).move_to([0, -2.7, 0])
        self.play(FadeIn(fix, shift=0.1 * UP), Indicate(rows[-1][1], color=PINK, scale_factor=1.0))
        self.say("so FP4 only has to cover one block", ACCENT)
        self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§1", "FP formats from bits", ['decode', 'all_values', 'min_subnormal', 'max_normal', 'binades'], 'binades(2, 1) = 3.58')


split_sections(L13_Binades, globals())
