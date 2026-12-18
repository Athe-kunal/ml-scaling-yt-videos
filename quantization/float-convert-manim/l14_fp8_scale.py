"""Lesson 14 · FP32 → E4M3 (notebook §2): round with the binade's step (1.97 → 2.0 carries into the next
binade, 0.3 → 0.3125), clamp to 448 first (500 → 448), then plain FP8 with one per-tensor scale 448 / amax
on the 16-value block (amax 7.2 → scale 62.22); without the scale a tiny copy of the block becomes all 0."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

F = toy.F
E4M3_MAX = F(448)


def e4m3s(v):
    """Signed E4M3 (clamp to ±448, ties to even). Returns (value, 8-bit string)."""
    v = F(v)
    a, bits = toy.e4m3(min(abs(v), E4M3_MAX))
    return (-a if v < 0 else a), ("1" if v < 0 else "0") + bits[1:]


def fp8_tensor(x):
    """quantize_fp8_e4m3 + dequantize_fp8: one scale so that amax lands on 448."""
    amax = max(abs(a) for a in x)
    s = E4M3_MAX / amax
    xs = [a * s for a in x]
    q = [e4m3s(a)[0] for a in xs]
    xh = [a / s for a in q]
    return s, xs, q, xh, sum((a - b) ** 2 for a, b in zip(xh, x)) / len(x)


X = toy.NV_BLOCK
S, XS, Q, XH, MSE = fp8_tensor(X)                 # 448 / 7.2 = 62.2222
TINY = [a / 10000 for a in X]
TINY_RAW = [e4m3s(a)[0] for a in TINY]            # no scale: all 16 → 0
S_T, _, _, TINY_XH, _ = fp8_tensor(TINY)
STEP_197 = F(1, 8)                                # [1, 2): 2^(0 − 3)
STEP_03 = F(1, 32)                                # [0.25, 0.5): 2^(−2 − 3)


def fbits(bits):
    return f"{bits[0]} {bits[1:5]} {bits[5:]}"


class L14_FP8Scale(Lesson):
    NUM, TITLE, SUB = 14, "FP32 → FP8: round, clamp, scale", "encode · cast_to_e4m3 · one scale per tensor"
    NB = "§2"
    SECTIONS = ["title", "round", "clamp", "scale", "tiny", "cue"]
    TOPICS = {"round": "round with the binade's step: 1.97 → 2.0", "clamp": "clamp first: 500 → 448",
              "scale": f"one scale per tensor: 448 / 7.2 = {fx(S, 2)}", "tiny": "why the scale: a tiny block",
              "cue": "→ notebook §2: FP32 → a format"}

    def round(self):
        y = -0.2
        x0, x1, lo, hi = -6.0, 6.0, F("1.5"), F("2.5")
        px = lambda v: x0 + float((F(v) - lo) / (hi - lo)) * (x1 - x0)  # noqa: E731
        ticks = [F("1.5") + k * STEP_197 for k in range(5)] + [F("2.25"), F("2.5")]
        line = Line([x0, y, 0], [x1, y, 0], stroke_color=RULE, stroke_width=2)
        tk = VGroup(*[Line([px(t), y - 0.12, 0], [px(t), y + 0.12, 0], stroke_color=SOFT, stroke_width=2) for t in ticks])
        lb = VGroup(*[num(fx(t), 24, DIM).move_to([px(t), y - 0.42, 0]) for t in ticks])
        b1 = num("binade [1, 2): step 0.125", 24, MANT_C).move_to([(px(lo) + px(2)) / 2, y + 0.75, 0])
        b2 = num("[2, 4): step 0.25", 24, EXP_C).move_to([(px(2) + px(hi)) / 2, y + 0.75, 0])
        head = M(r"\text{step} = 2^{E - m}, \qquad q = \mathrm{RNE}(|v| / \text{step}) \cdot \text{step}", 40).move_to([0, 3.1, 0])
        self.play(FadeIn(head), FadeIn(line), FadeIn(tk), FadeIn(lb), FadeIn(b1), FadeIn(b2))
        self.say("E4M3 near 2: the step doubles at every power of 2")
        self.beat()

        d = Dot([px("1.97"), y, 0], radius=0.09, fill_color=ACCENT)
        dl = num("1.97", 30, ACCENT).next_to(d, UP, buff=0.35)
        self.play(FadeIn(d), FadeIn(dl))
        w1 = num("1.97 / 0.125 = 15.76  →  16  →  16 × 0.125 = 2.0", 32, INK).move_to([0, 1.8, 0])
        self.play(FadeIn(w1))
        self.say("1.97 lives in [1, 2): divide by its step, round, multiply back", ACCENT)
        self.beat()
        a = arrow([px("1.97"), y + 0.25, 0], [px(2), y + 0.25, 0], ACCENT, thick=3, tip=0.5)
        v, bits = e4m3s("1.97")
        w2 = num(f"2.0 is in the next binade → read the exponent again: {fbits(bits)}", 28, GOLD).move_to([0, -1.6, 0])
        self.play(GrowArrow(a), FadeIn(w2))
        self.say("rounding carried into [2, 4): the exponent goes up by 1", GOLD)
        self.beat()
        v3, b3 = e4m3s("0.3")
        w3 = num(f"0.3 in [0.25, 0.5): step 1/32 → 0.3 × 32 = 9.6 → 10 → {fx(v3)} = {fbits(b3)}", 28, SOFT).move_to([0, -2.4, 0])
        self.play(FadeIn(w3))
        self.say("the same rule in every binade: 0.3 → 0.3125")
        self.beat()
        self.clear_all()

    def clamp(self):
        top = VGroup(num("0 1111 110", 40, INK), num("=  448", 40, ACCENT), num("largest number", 26, DIM)).arrange(RIGHT, buff=0.4)
        nan = VGroup(num("0 1111 111", 40, INK), num("=  NaN", 40, BAD), num("the only NaN code", 26, DIM)).arrange(RIGHT, buff=0.4)
        g = VGroup(top, nan).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([0, 2.2, 0])
        self.play(FadeIn(g))
        self.say("E4M3 ends at 448: the code after it is NaN")
        self.beat()
        v, bits = e4m3s(500)
        c = VGroup(M(r"500 \quad\to\quad \min(500,\ 448) = 448 \quad\to", 44, t2c={"448": ACCENT}),
                   num(fbits(bits), 40, ACCENT)).arrange(RIGHT, buff=0.3).move_to([0, 0.3, 0])
        self.play(FadeIn(c))
        self.say("clamp first: then nothing can round past 448", ACCENT)
        self.beat()
        n = num("torch 2.8 without the clamp: 500 → NaN (newer versions give 448)", 28, PINK).move_to([0, -1.1, 0])
        n2 = num("so the code clamps to ±448, then casts", 28, SOFT).next_to(n, DOWN, buff=0.3)
        self.play(FadeIn(n), FadeIn(n2))
        self.say("x.clamp(−448, 448).to(float8_e4m3fn): the same on every version", PINK)
        self.beat()
        self.clear_all()

    def scale(self):
        P = Panel(self)
        g = Grid16(X)
        self.play(FadeIn(g.group), FadeIn(block_title("our block x (amax 7.2)")))
        P.head("quantize_fp8_e4m3")
        P.eq(r"\text{scale} = \frac{448}{\mathrm{amax}} = \frac{448}{7.2} = " + fx(S, 4), t2c={fx(S, 4): ACCENT})
        self.say("one scale for the whole tensor: amax lands on 448", ACCENT)
        self.beat()
        self.play(*g.show(XS, MANT_C))
        P.eq(r"x \cdot \text{scale}", 36, MANT_C)
        self.say("x × 62.22: the block now uses E4M3's whole range", MANT_C)
        self.beat()
        self.play(*g.show(Q, EXP_C))
        P.eq(r"\mathrm{E4M3}(x \cdot \text{scale})", 36, EXP_C)
        self.say("round each one to E4M3 (8 bits each)", EXP_C)
        self.beat()
        self.play(*g.show(XH, ACCENT))
        P.eq(r"\hat x = \mathrm{E4M3}(\cdot)\ /\ \mathrm{scale}", 36, ACCENT)
        P.text(f"MSE {fx(MSE, 6)}  ·  vs FP4 later: 0.0393", 28, SOFT)
        self.say("dequantize_fp8: divide by the same scale", ACCENT)
        self.beat()
        self.clear_all()

    def tiny(self):
        P = Panel(self)
        g = Grid16(TINY, SOFT, fmt=lambda v: "0" if v == 0 else f"{float(v):.2e}".replace("-", "−"))
        self.play(FadeIn(g.group), FadeIn(block_title("x / 10000 (amax 0.00072)")))
        P.head("why the scale")
        P.text("E4M3's smallest value: 2⁻⁹ ≈ 0.00195", 30, SOFT)
        self.say("a block of tiny values, e.g. gradients")
        self.beat()
        self.play(*g.show(TINY_RAW, BAD))
        P.text("cast with no scale: all 16 → 0", 30, BAD)
        self.say("no scale: every value is below E4M3's smallest step", BAD)
        self.beat()
        self.play(*g.show(TINY_XH, ACCENT))
        P.text("with scale 448 / 0.00072: exactly the big", 30, ACCENT)
        P.text("block's x̂ / 10000 (max error 5.2%)", 30, ACCENT)
        self.say("with the scale: the same accuracy as the big block", ACCENT)
        self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§2", "FP32 → a format: clamp, scale, round",
                      ["encode", "cast_to_e4m3", "quantize_fp8_e4m3", "dequantize_fp8"],
                      f"look: our block → scale {fx(S, 4)} → MSE {fx(MSE, 6)}")


split_sections(L14_FP8Scale, globals())
