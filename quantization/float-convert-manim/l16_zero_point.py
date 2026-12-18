"""Lesson 16 · scale and zero point (notebook §4): q = RNE(x/s + z), x̂ = (q − z)·s on the FP4 grid [−6, 6].
Worked block [0.2 … 2.6]: symmetric s = 2.6/6 = 0.4333, z = 0 (only the positive half of the grid is used);
asymmetric s = 2.4/12 = 0.2, z = −6 − 0.2/0.2 = −7 (the whole grid, these 4 values come back exactly).
Then the notebook's numbers on real blocks, and why NVFP4 keeps z = 0."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

F = toy.F
XMIN, XMAX = F("0.2"), F("2.6")
XS = [F("0.2"), F("1.0"), F("1.3"), F("2.6")]
Q_MIN, Q_MAX = -6, 6


def affine_params(x_min, x_max, symmetric):
    if symmetric:
        s = max(abs(x_min), abs(x_max)) / Q_MAX
        return s, F(0)
    s = (x_max - x_min) / (Q_MAX - Q_MIN)
    return s, Q_MIN - x_min / s


def rows(symmetric):
    s, z = affine_params(XMIN, XMAX, symmetric)
    out = []
    for x in XS:
        u = x / s + z
        q = toy.e2m1(u)[0]
        out.append((x, u, q, (q - z) * s))
    return s, z, out


SYM, ASYM = rows(True), rows(False)                 # s 0.4333, z 0 · s 0.2, z −7
LINE_Y = -0.35


class L16_ZeroPoint(Lesson):
    NUM, TITLE, SUB = 16, "Scale and zero point", "map a block onto the grid"
    NB = "§4"
    SECTIONS = ["title", "idea", "symmetric", "asymmetric", "real", "cue"]
    TOPICS = {"idea": "q = round(x / s + z), x̂ = (q − z) · s", "symmetric": f"symmetric: s = 2.6 / 6, z = 0",
              "asymmetric": "asymmetric: s = 2.4 / 12 = 0.2, z = −7", "real": "on real blocks · why NVFP4 keeps z = 0",
              "cue": "→ notebook §4: scale and zero point"}

    def grid_line(self):
        line, px = fp4_line(-6.2, 6.2, LINE_Y, neg=True, size=22)
        return line, px

    def idea(self):
        f1 = M(r"q = \mathrm{RNE}\Big(\frac{x}{s} + z\Big) \qquad \hat x = (q - z)\cdot s", 50).move_to([0, 2.7, 0])
        self.play(Write(f1))
        self.say("scale s stretches, zero point z shifts")
        self.beat()
        line, px = self.grid_line()
        lab = num("the FP4 grid: −6 … 6", 26, DIM).move_to([0, LINE_Y + 0.75, 0])
        self.play(FadeIn(line), FadeIn(lab))
        rng = M(r"[x_{\min}, x_{\max}] = [0.2,\ 2.6] \;\longrightarrow\; [-6,\ 6]", 42, ACCENT).move_to([0, 1.35, 0])
        self.play(FadeIn(rng))
        self.say("pick s and z so the block's ends land on the grid's ends", ACCENT)
        self.beat()
        der = VGroup(
            M(r"\frac{x_{\min}}{s} + z = -6, \qquad \frac{x_{\max}}{s} + z = 6", 36),
            M(r"\Rightarrow\ s = \frac{x_{\max} - x_{\min}}{12}, \qquad z = -6 - \frac{x_{\min}}{s}", 36, GOLD),
        ).arrange(DOWN, buff=0.3).move_to([0, -2.1, 0])
        self.play(FadeIn(der[0]))
        self.say("two ends, two equations")
        self.beat()
        self.play(FadeIn(der[1]))
        self.say("subtract them → s, put it back → z", GOLD)
        self.beat()
        self.clear_all()

    def table(self, data, y, color):
        s, z, rs = data
        head = VGroup(*[num(h, 24, DIM) for h in ("x", "x / s + z", "q (FP4)", "x̂ = (q − z) s")])
        body = []
        for x, u, q, xh in rs:
            body.append(VGroup(num(fx(x), 30, INK), num(fx(u, 3), 30, color), num(fx(q), 30, ACCENT),
                               num(fx(xh), 30, GOLD if xh != x else GREEN)))
        cols = [VGroup(head[i], *[b[i] for b in body]).arrange(DOWN, buff=0.18) for i in range(4)]
        t = VGroup(*cols).arrange(RIGHT, buff=0.9).move_to([0, y, 0])
        return t, body

    def show_case(self, data, sym):
        s, z, rs = data
        color = MANT_C if sym else EXP_C
        if sym:
            f = M(r"s = \frac{\max(|x_{\min}|, |x_{\max}|)}{6} = \frac{2.6}{6} = " + fx(s) + r", \qquad z = 0", 40,
                  t2c={fx(s): color}).move_to([0, 3.1, 0])
        else:
            f = M(r"s = \frac{2.6 - 0.2}{12} = 0.2, \qquad z = -6 - \frac{0.2}{0.2} = -7", 40,
                  t2c={"0.2,": color, "-7": color}).move_to([0, 3.1, 0])
        self.play(FadeIn(f))
        self.say("symmetric: one number, the zero point stays 0" if sym else "asymmetric: both ends pinned", color)
        self.beat()
        t, body = self.table(data, 1.25, color)
        self.play(FadeIn(t[0][0]), FadeIn(t[1][0]), FadeIn(t[2][0]), FadeIn(t[3][0]))
        self.play(LaggedStart(*[FadeIn(b) for b in body], lag_ratio=0.2))
        self.say("four values of the block, end to end", color)
        self.beat()
        line, px = self.grid_line()
        dots = VGroup(*[Dot([px(q), LINE_Y, 0], radius=0.1, fill_color=color) for _, _, q, _ in rs])
        self.play(FadeIn(line), FadeIn(dots))
        if sym:
            neg = Rectangle(width=px(0) - px(-6.2), height=0.5, stroke_width=0, fill_color=BAD, fill_opacity=0.15)
            neg.move_to([(px(-6.2) + px(0)) / 2, LINE_Y, 0])
            n = num("never used: x ≥ 0.2", 26, BAD).next_to(neg, DOWN, buff=0.45)
            self.play(FadeIn(neg), FadeIn(n))
            self.say("all of the block maps to [0, 6]: half the grid is wasted", BAD)
        else:
            self.say("the block spreads over the whole grid, −6 to 6", color)
        self.beat()
        err = [abs(xh - x) for x, _, _, xh in rs]
        msg = (f"0.2 → {fx(rs[0][3])}, 1.0 → {fx(rs[1][3])}: off by {fx(max(err))}" if sym
               else "all four come back exactly")
        r = num(msg, 30, GOLD if sym else GREEN).move_to([0, -2.35, 0])
        self.play(FadeIn(r))
        self.say(msg, GOLD if sym else GREEN)
        self.beat()
        self.clear_all()

    def symmetric(self):
        self.show_case(SYM, True)

    def asymmetric(self):
        self.show_case(ASYM, False)

    def real(self):
        head = num("the notebook, 16-value blocks", 26, DIM).move_to([0, 3.2, 0])
        rows_ = [("ReLU block (seed 7)", "0.00411", "0.00055", "asymmetric 7× smaller"),
                 ("ReLU, 1024 blocks", "0.00354", "0.00158", "wins 79% of blocks"),
                 ("centred, 1024 blocks", "0.00866", "0.00760", "wins 64%"),
                 ("shifted +3", "0.10495", "0.00760", "wins 100%")]
        xs, cols_c = [-5.2, -1.6, 0.4, 2.5], [INK, MANT_C, EXP_C, SOFT]
        t = VGroup()
        for k, r in enumerate([("MSE", "symmetric", "asymmetric", "")] + rows_):
            for i in range(4):
                if r[i]:
                    t.add(num(r[i], 24 if k == 0 else 28, DIM if k == 0 and i == 0 else cols_c[i])
                          .move_to([xs[i], 2.55 - 0.48 * k, 0], aligned_edge=LEFT))
        self.play(FadeIn(head), FadeIn(t))
        self.say("one-sided data: the zero point wins big", EXP_C)
        self.beat()
        why = VGroup(
            num("NVFP4 still uses z = 0:", 30, ACCENT),
            num("• FP4 is densest near 0, where centred data sits", 28, SOFT),
            num("• z adds correction terms to every GEMM", 28, SOFT),
            num("• with a real-valued z, x = 0 is no longer exact", 28, SOFT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([0, -1.75, 0])
        self.play(FadeIn(why))
        self.say("so NVFP4 = the symmetric row, plus a second scale level", ACCENT)
        self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§4", "quantisation basics: scale and zero point",
                      ["affine_params", "affine_quantize", "affine_dequantize", "block_affine_fake_quant"],
                      "look: [0.2 … 2.6] → s 0.4333, z 0 · s 0.2, z −7")


split_sections(L16_ZeroPoint, globals())
