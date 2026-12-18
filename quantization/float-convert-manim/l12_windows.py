"""Lesson 12 · sign · range · offset again, in every format: exponent bits decide which windows
exist (FP4 has none at [16, 32)), mantissa bits decide how many slots split a window (fp32 2²³ … E5M2 4)."""
import math
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
import toy

XS = toy.dec(toy.X)
LONG = {"E4M3": "FP8 E4M3", "E5M2": "FP8 E5M2", "E2M1": "FP4 E2M1"}
NAME_X = -4.75                       # right edge of the format names
ROW_Y = [2.15 - i * 0.72 for i in range(6)]


def name(s, size=30):
    return num(LONG.get(s.name, s.name), size, INK).move_to([NAME_X, 0, 0], aligned_edge=RIGHT)


class L12_Windows(Lesson):
    NUM, TITLE, SUB = 12, "Sign · range · offset, every format", f"{XS} from fp32 down to FP4"
    NB = "§1"
    SECTIONS = ["title", "fields", "range", "offset"]
    TOPICS = {"fields": "exponent bits → windows · mantissa bits → slots",
              "range": f"which formats have the window [16, 32)?", "offset": f"how finely each one splits it"}

    def fields(self):
        xs = [NAME_X, -1.3, 3.6]
        head = VGroup(num("format", 28, DIM).move_to([xs[0], 2.9, 0], aligned_edge=RIGHT),
                      num("range: exponent bits → windows", 28, EXP_C).move_to([xs[1], 2.9, 0]),
                      num("offset: mantissa bits → slots", 28, MANT_C).move_to([xs[2], 2.9, 0]))
        rows = VGroup()
        for s, y in zip(toy.SPECS, ROW_Y):
            lo, hi = toy.e_range(s)
            rows.add(VGroup(name(s).set_y(y),
                            num(f"{s.ebits} → 2{toy.sup(lo)} … 2{toy.sup(hi)}  ({hi - lo + 1})", 30, INK).move_to([xs[1], y, 0]),
                            num(f"{s.mbits} → {2 ** s.mbits:,}", 30, INK).move_to([xs[2], y, 0])))
        sign = num("sign: 1 bit in every format → which side of 0", 30, SIGN_C).move_to([0, -2.35, 0])
        self.play(FadeIn(head))
        self.play(LaggedStartMap(FadeIn, rows, shift=0.1 * RIGHT, lag_ratio=0.12), run_time=1.6)
        self.say("same three questions, different budgets")
        self.beat()
        self.play(FadeIn(sign, shift=0.1 * UP))
        self.say("sign never changes", SIGN_C)
        self.beat()
        self.play(*[r[1].animate.set_color(EXP_C) for r in rows])
        self.say("more exponent bits → more windows", EXP_C)
        self.beat()
        self.play(*[r[1].animate.set_color(INK) for r in rows], *[r[2].animate.set_color(MANT_C) for r in rows])
        self.say("more mantissa bits → finer slots", MANT_C)
        self.beat()
        self.clear_all()

    def range(self):
        e0, e1, x0, cw = -16, 17, -3.9, 0.315        # windows 2^e for e in [e0, e1), one log₂ step = cw
        px = lambda e: x0 + (e - e0) * cw  # noqa: E731
        rows = VGroup()
        for s, y in zip(toy.SPECS, ROW_Y):
            lo, hi = toy.e_range(s)
            top = math.log2(float(toy.max_val(s)))
            sub = math.log2(float(toy.min_sub(s)))
            a, b = max(lo, e0), min(top, e1)
            normal = Rectangle(width=(b - a) * cw, height=0.42, stroke_width=0, fill_color=EXP_C, fill_opacity=0.7)
            normal.move_to([(px(a) + px(b)) / 2, y, 0])
            sa = max(sub, e0)
            subr = Rectangle(width=(a - sa) * cw, height=0.42, stroke_width=0, fill_color=EXP_C, fill_opacity=0.25)
            subr.move_to([(px(sa) + px(a)) / 2, y, 0])
            g = VGroup(name(s).set_y(y), subr, normal)
            if sub < e0:
                g.add(num("…", 30, DIM).next_to(subr, LEFT, buff=0.08))
            if top > e1:
                g.add(num("…", 30, DIM).next_to(normal, RIGHT, buff=0.08))
            rows.add(g)
        bottom = ROW_Y[-1] - 0.55
        axis = Line([px(e0), bottom, 0], [px(e1), bottom, 0], stroke_color=RULE, stroke_width=2)
        ticks = VGroup(*[num(f"2{toy.sup(e)}", 26, DIM).move_to([px(e), bottom - 0.3, 0]) for e in (-16, -8, 0, 8, 16)])
        key = VGroup(Rectangle(width=0.4, height=0.22, stroke_width=0, fill_color=EXP_C, fill_opacity=0.7),
                     num("normal windows", 24, DIM),
                     Rectangle(width=0.4, height=0.22, stroke_width=0, fill_color=EXP_C, fill_opacity=0.25),
                     num("subnormals (lesson 7)", 24, DIM)).arrange(RIGHT, buff=0.15)
        key[2].shift(0.35 * RIGHT); key[3].shift(0.35 * RIGHT)
        key.move_to([px(-9.5), 2.9, 0])
        self.play(ShowCreation(axis), FadeIn(ticks), FadeIn(key))
        self.play(LaggedStart(*[AnimationGroup(FadeIn(r[0]), *[GrowFromEdge(m, LEFT) for m in r[1:3]], *[FadeIn(m) for m in r[3:]])
                                for r in rows], lag_ratio=0.15), run_time=2.0)
        self.say("each bar: the windows a format has (log scale)")
        self.beat()

        col = Rectangle(width=cw, height=ROW_Y[0] - ROW_Y[-1] + 0.7, stroke_color=GOLD, stroke_width=2.5,
                        fill_color=GOLD, fill_opacity=0.12).move_to([px(4.5), (ROW_Y[0] + ROW_Y[-1]) / 2, 0])
        cl = num(f"[16, 32) ∋ {XS}", 28, GOLD).next_to(col, UP, buff=0.08)
        self.play(FadeIn(col), FadeIn(cl))
        self.say("17.125's window is column 2⁴")
        self.beat()

        w4 = toy.WINDOWS[-1]
        miss = num(f"stops at {toy.dec(toy.max_val(w4.spec))} → clamps", 28, PINK).next_to(rows[-1][2], RIGHT, buff=0.25)
        miss.set_x(max(miss.get_x(), col.get_right()[0] + 0.25 + miss.get_width() / 2))
        self.play(FadeIn(miss), Indicate(rows[-1][2], color=PINK, scale_factor=1.0))
        self.say(f"FP4 has no [16, 32) window: {XS} → 6", PINK)
        self.beat()
        self.clear_all()

    def offset(self):
        lo, hi, bx0, bw = 16, 20, -3.6, 5.6         # zoom: [16, 20] of the window [16, 32)
        px = lambda v: bx0 + float(v - lo) / (hi - lo) * bw  # noqa: E731
        head = num("zoom on [16, 20]: one tick = one slot", 30, DIM).move_to([px(18), 3.05, 0])
        edges = VGroup(*[num(str(v), 26, DIM).move_to([px(v), 2.65, 0]) for v in (16, 18, 20)])
        rows = VGroup()
        for w, y in zip(toy.WINDOWS, ROW_Y):
            s = w.spec
            g = VGroup(num(f"{LONG.get(s.name, s.name)} · {w.slots:,}", 28, INK).move_to([NAME_X + 0.95, y, 0], aligned_edge=RIGHT))
            if not w.has:
                g.add(DashedLine([px(lo), y, 0], [px(hi), y, 0], stroke_color=RULE, dash_length=0.12))
                g.add(num("no window", 28, PINK).move_to([px(18), y + 0.24, 0]))
                g.add(num(f"→ {toy.dec(w.value)}", 30, PINK).move_to([px(hi) + 0.3, y, 0], aligned_edge=LEFT))
                rows.add(g)
                continue
            g.add(Line([px(lo), y, 0], [px(hi), y, 0], stroke_color=RULE, stroke_width=2))
            n = int((hi - lo) / w.width)
            if n > 400:
                g.add(Rectangle(width=bw, height=0.3, stroke_width=0, fill_color=MANT_C, fill_opacity=0.55).move_to([px(18), y, 0]))
            else:
                g.add(VGroup(*[Line([px(lo + k * w.width), y - 0.15, 0], [px(lo + k * w.width), y + 0.15, 0],
                                    stroke_color=MANT_C, stroke_width=1.2 if n > 100 else 2.5) for k in range(n + 1)]))
            d = Dot([px(w.value), y, 0], radius=0.075, fill_color=ACCENT if w.exact else PINK)
            val = toy.dec(w.value)
            g.add(d, num(f"slot {w.slot:,} → {val}", 28, ACCENT if w.exact else PINK).move_to([px(hi) + 0.3, y, 0], aligned_edge=LEFT))
            rows.add(g)
        mk = DashedLine([px(toy.X), ROW_Y[0] + 0.45, 0], [px(toy.X), ROW_Y[-1] - 0.4, 0], stroke_color=GOLD, dash_length=0.08)
        ml = num(XS, 26, GOLD).move_to([px(toy.X), ROW_Y[-1] - 0.62, 0])
        self.play(FadeIn(head), FadeIn(edges), ShowCreation(mk), FadeIn(ml))
        for k in range(len(rows)):
            self.play(FadeIn(rows[k][:-2] if toy.WINDOWS[k].has else rows[k]), run_time=0.5)
        self.say("fewer mantissa bits → wider slots")
        self.beat()
        self.play(*[FadeIn(r[-2:]) for r, w in zip(rows, toy.WINDOWS) if w.has], run_time=0.8)
        self.say("exact in fp32 · fp16 · bf16; FP8 must round", PINK)
        self.beat()

        bits = VGroup()
        for r, w in zip(rows, toy.WINDOWS):
            if not w.has:
                continue
            b = num(w.mant if len(w.mant) <= 10 else w.mant[:10] + "…", 30, MANT_C)
            bits.add(b.move_to(r[-1], aligned_edge=LEFT))
        self.play(*[FadeOut(r[-1]) for r, w in zip(rows, toy.WINDOWS) if w.has], LaggedStartMap(FadeIn, bits, lag_ratio=0.1))
        self.say("slot number in binary = the mantissa field", MANT_C)
        self.beat()
        self.clear_all()


split_sections(L12_Windows, globals())
