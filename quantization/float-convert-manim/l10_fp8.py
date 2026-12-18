"""Lesson 10 · FP8: 17.125 by hand in E4M3 and E5M2 (it no longer fits → rounding), then each format's limits."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
import toy

ROW_Y = [1.35, -1.05]
X_NAME, X_LEFT = -5.75, -4.55


def sci(v, d=2):
    m, e = f"{float(v):.{d}e}".split("e")
    return f"{m} × 10{toy.sup(int(e))}"


class L10_FP8(Lesson):
    NUM, TITLE, SUB = 10, "FP8: E4M3 and E5M2", f"{toy.dec(toy.X)} in 8 bits"
    NB = "§1"
    SECTIONS = ["title", "encode", "limits"]
    TOPICS = {"encode": f"{toy.dec(toy.X)} → E4M3 · E5M2", "limits": "smallest · largest · Inf · NaN"}

    def encode(self):
        top = M(toy.dec(toy.X) + r" = 1." + toy.MANT + r"_2 \times 2^{" + str(toy.E) + "}", 54, INK,
                t2c={toy.MANT: MANT_C, "2^{" + str(toy.E) + "}": EXP_C}).move_to([0, 3.15, 0])
        self.play(Write(top))
        self.say("same start: 1.0001001 × 2⁴")
        self.beat()

        bars, names = [], VGroup()
        for r, y in zip(toy.FP8_X, ROW_Y):
            s = r.spec
            bars.append(FmtBar(s.ebits, s.mbits, X_LEFT, y, cell=0.5, gap=0.04, field_gap=0.16, size=30))
            names.add(num(s.name, 36, INK).move_to([X_NAME, y, 0]))
        self.play(*[AnimationGroup(FadeIn(n), FadeIn(b.cells), FadeIn(b.counts)) for n, b in zip(names, bars)])
        self.say("1 + 4 + 3 · 1 + 5 + 2")
        self.beat()

        # exponent: 4 + bias
        exp_txt = []
        for r, b, y in zip(toy.FP8_X, bars, ROW_Y):
            t = VGroup(num(f"{toy.E} + {r.spec.bias} = {r.biased} →", 28, SOFT), bitrow(r.exp_bits, 28, EXP_C, buff=0.02)).arrange(RIGHT, buff=0.15)
            t.move_to([0, y - 0.62, 0]).align_to(b.cells, LEFT)
            exp_txt.append(t)
        self.play(*[FadeIn(t) for t in exp_txt])
        self.play(*[LaggedStart(*[TransformFromCopy(t[1][i], b.slot(1 + i, bit)) for i, bit in enumerate(r.exp_bits)], lag_ratio=0.08)
                    for r, b, t in zip(toy.FP8_X, bars, exp_txt)],
                  *[FadeIn(b.slot(0, "0")) for b in bars], run_time=1.2)
        self.say("exponent: 4 + 7 = 11 · 4 + 15 = 19", EXP_C)
        self.beat()

        # mantissa: keep m bits, the rest is cut
        man_txt = []
        for r, b, y in zip(toy.FP8_X, bars, ROW_Y):
            t = VGroup(num("keep", 28, SOFT), bitrow(r.kept, 28, MANT_C, buff=0.02), num("cut", 28, SOFT),
                       bitrow(r.cut, 28, BAD, buff=0.02)).arrange(RIGHT, buff=0.15)
            t.move_to([0, y + 0.02, 0]).align_to([0.75, 0, 0], LEFT)
            man_txt.append(t)
        self.play(*[FadeIn(t) for t in man_txt])
        self.say(f"7 mantissa bits, room for 3 or 2", BAD)
        self.beat()

        rnd = []
        for r, t in zip(toy.FP8_X, man_txt):
            why = "> half → round up" if r.up else "< half → round down"
            n = VGroup(num(why, 26, ACCENT if r.up else DIM), num("→", 28, SOFT),
                       bitrow(r.bits[1 + r.spec.ebits:], 28, ACCENT, buff=0.02)).arrange(RIGHT, buff=0.15)
            n.next_to(t, DOWN, buff=0.22).align_to(t, LEFT)
            rnd.append(n)
        self.play(*[FadeIn(n) for n in rnd])
        self.play(*[LaggedStart(*[TransformFromCopy(n[2][i], b.slot(1 + r.spec.ebits + i, bit, MANT_C))
                                  for i, bit in enumerate(r.bits[1 + r.spec.ebits:])], lag_ratio=0.1)
                    for r, b, n in zip(toy.FP8_X, bars, rnd)], run_time=1.0)
        self.say("cut 1001 > half · cut 01001 < half")
        self.beat()

        vals = VGroup()
        for r, y in zip(toy.FP8_X, ROW_Y):
            lead = "1." + r.bits[1 + r.spec.ebits:]
            vals.add(VGroup(num(f"= {lead}₂ × 2⁴ = {int(r.value)}", 32, INK), tag(r.hex, GOLD, 30)).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
                     .move_to([0, y + 0.95, 0]).align_to([0.75, 0, 0], LEFT))
        self.play(FadeOut(top), LaggedStartMap(FadeIn, vals, lag_ratio=0.3))
        self.say(f"{toy.dec(toy.X)} doesn't fit in 8 bits: 18 or 16", PINK)
        self.beat()
        self.clear_all()

    def limits(self):
        xs = [-4.7, -1.4, 2.6]
        rows_spec = []
        for s in (toy.E4M3, toy.E5M2):
            ms, mx = toy.min_sub(s), toy.max_val(s)
            sub_bits = "0" + "0" * s.ebits + "0" * (s.mbits - 1) + "1"
            max_bits = toy.encode_small(mx, s)
            k = toy.F(mx) / toy.F(2) ** (len(bin(int(mx))) - 3)
            mx_txt = f"{float(k):g} × 2{toy.sup(len(bin(int(mx))) - 3)} = {int(mx)}"
            ms_txt = f"2{toy.sup(-(ms.denominator.bit_length() - 1))} = {toy.dec(ms)}" if s is toy.E4M3 else \
                     f"2{toy.sup(-(ms.denominator.bit_length() - 1))} ≈ {sci(ms)}"
            if s.special == "fn":
                inf, nan = ("—", "none"), ("0" + "1" * (s.ebits + s.mbits), "NaN")
            else:
                inf, nan = ("0" + "1" * s.ebits + "0" * s.mbits, "Inf"), ("0" + "1" * s.ebits + "0" * (s.mbits - 1) + "1", "NaN (m ≠ 0)")
            rows_spec.append((s, [("smallest", sub_bits, ms_txt), ("largest", max_bits, mx_txt),
                                  ("Inf", inf[0], inf[1]), ("NaN", nan[0], nan[1])]))
        for k, (s, rows) in enumerate(rows_spec):
            head = num(f"FP8 {s.name}", 40, PINK).move_to([0, 3.0, 0])
            g = VGroup()
            for i, (what, bits, val) in enumerate(rows):
                y = 1.8 - i * 0.95
                bt = fieldbits(bits, s, 34) if bits != "—" else num("—", 34, DIM)
                g.add(VGroup(num(what, 32, DIM).move_to([xs[0], y, 0]), bt.move_to([xs[1], y, 0]),
                             num(val, 32, INK).move_to([0, y, 0]).align_to([1.1, 0, 0], LEFT)))
            if k:
                self.play(FadeOut(self.prev), FadeIn(head), LaggedStartMap(FadeIn, g, lag_ratio=0.15))
            else:
                self.play(FadeIn(head), LaggedStartMap(FadeIn, g, lag_ratio=0.15))
            self.prev = VGroup(head, g)
            self.say("E4M3: more precision, max 448" if s is toy.E4M3 else "E5M2: more range, max 57344, has Inf", PINK)
            self.beat()
        self.clear_all()


split_sections(L10_FP8, globals())
