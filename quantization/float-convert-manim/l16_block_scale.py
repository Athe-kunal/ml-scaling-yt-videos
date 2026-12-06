"""Lesson 16 · level 2, the E4M3 block scale (paper Eqs. 2–3): amax_b = 7.2 → 7.2 / 6 = 1.2 →
× 134.4 = 161.28 → E4M3 (round to nearest even, step 16 in [128, 256)) = 160 = 0 1110 010."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

N = toy.NVX


class L16_BlockScale(Lesson):
    NUM, TITLE, SUB = 16, "Level 2: the block scale", "one E4M3 byte per 16 values"
    SECTIONS = ["title", "amax", "e4m3"]
    TOPICS = {"amax": "block amax 7.2 → 7.2 / 6 × 134.4 = 161.28", "e4m3": "161.28 → E4M3 = 160 = 0 1110 010"}

    def amax(self):
        g = Grid16(N.x)
        P = Panel(self)
        self.play(FadeIn(g.group), FadeIn(block_title("our block")))
        P.head("paper Eq. 2 · blog step 3")
        self.say("now look inside one block")
        self.beat()

        self.play(g.mark(9, GOLD))
        P.eq(r"\text{amax}_b = \max_{i \in b} |x_i| = 7.2", t2c={"7.2": GOLD})
        self.say("the block's largest |x|: −7.2", GOLD)
        self.beat()
        P.eq(r"S_{dec,b} = \frac{\text{amax}_b}{6} = \frac{7.2}{6} = 1.2")
        self.say("this scale would map −7.2 exactly onto −6")
        self.beat()

        P.head("paper Eq. 3 · blog step 4")
        P.eq(r"S_{enc} \cdot S_{dec,b} = 134.4 \times 1.2 = 161.28", t2c={"161.28": EXP_C})
        self.say("in tensor-scaled units: 161.28, which must fit in one E4M3 byte", EXP_C)
        self.beat()
        P.eq(r"s_b = \mathrm{E4M3}(161.28) = \;?", t2c={"s_b": EXP_C})
        self.say("E4M3 has 3 mantissa bits: 161.28 is not on its grid")
        self.beat()
        self.clear_all()

    def e4m3(self):
        P = Panel(self)
        P.head("E4M3 rounding, as in lesson 10")
        # the binade [128, 256): 8 slots of 16
        x0, x1, y = -6.5, -0.9, 0.9
        px = lambda v: x0 + (float(v) - 128) / 128 * (x1 - x0)  # noqa: E731
        line = Line([x0, y, 0], [x1, y, 0], stroke_color=EXP_C, stroke_width=3)
        ticks = VGroup(*[Line([px(v), y - 0.14, 0], [px(v), y + 0.14, 0], stroke_color=MANT_C, stroke_width=3)
                         for v in range(128, 257, 16)])
        labs = VGroup(*[num(str(v), 22, DIM).move_to([px(v), y - 0.38, 0]) for v in range(128, 257, 32)])
        head = num("E4M3 values in [128, 256): a step of 16", 26, SOFT).move_to([(x0 + x1) / 2, y + 0.75, 0])
        self.play(FadeIn(head), ShowCreation(line), FadeIn(ticks), FadeIn(labs))
        P.eq(r"161.28 \in [2^7, 2^8):\ \text{step} = 2^{7-3} = 16")
        self.say("3 mantissa bits → 8 slots per binade, 16 apart here")
        self.beat()

        mk = VGroup(Line([px(N.pre), y - 0.3, 0], [px(N.pre), y + 0.3, 0], stroke_color=GOLD, stroke_width=4),
                    num("161.28", 24, GOLD).move_to([px(N.pre), y + 0.45, 0]))
        self.play(FadeIn(mk), head.animate.shift(0.25 * UP))
        P.eq(r"161.28 / 16 = 10.08 \;\to\; 10 \;\to\; 10 \times 16 = 160", t2c={"160": EXP_C})
        hit = Dot([px(160), y, 0], radius=0.1, fill_color=EXP_C)
        self.play(FadeIn(hit, scale=0.5))
        self.say("nearest grid point: 160 (176 is 14.72 away)", EXP_C)
        self.beat()

        bits = fieldbits(N.s_b_bits, toy.E4M3, 50).move_to([-3.7, -1.0, 0])
        cap = VGroup(num("sign", 22, SIGN_C), num("exponent 14", 22, EXP_C), num("mantissa 2", 22, MANT_C))
        cap.arrange(RIGHT, buff=0.45).next_to(bits, DOWN, buff=0.2)
        self.play(FadeIn(bits, shift=0.1 * UP), FadeIn(cap))
        P.eq(r"2^{14-7}\times(1 + \tfrac{2}{8}) = 128 \times 1.25 = 160")
        self.say("the stored byte: 0 1110 010 (0x72)", EXP_C)
        self.beat()

        P.eq(r"\frac{160}{161.28} - 1 = -0.79\%", t2c={"-0.79": PINK})
        self.say("the scale rounded down by 0.8%: remember this", PINK)
        self.beat()
        self.clear_all()


split_sections(L16_BlockScale, globals())
