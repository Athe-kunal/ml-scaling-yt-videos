"""Layout shared by the NVFP4 lessons (14–23): the dummy block as a 4×4 grid on the left,
the equations stacking up on the right, with the source (paper / blog) named above them."""
from decimal import ROUND_HALF_EVEN, Decimal

from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
import toy

GRID_X, GRID_TOP = -3.75, 2.05        # centre x of the grid, centre y of its first row
CELL_W, CELL_H, GAP = 1.42, 0.7, 0.08
PANEL_X, PANEL_TOP, PANEL_W = 0.45, 2.75, 6.45


def fx(v, n=4):
    """Exact value → short decimal: 0.1008, −6.048, 134.4 (at most n places, trailing zeros cut)."""
    d = Decimal(v.numerator) / Decimal(v.denominator) if hasattr(v, "numerator") else Decimal(str(v))
    d = d.quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_EVEN)
    s = format(d.normalize(), "f")
    if s in ("-0", "0"):
        s = "0"
    return s.replace("-", "−")


def cell_center(i, x=GRID_X, top=GRID_TOP):
    r, c = divmod(i, 4)
    return np.array([x + (c - 1.5) * (CELL_W + GAP), top - r * (CELL_H + GAP), 0])


class Grid16:
    """16 values as a 4×4 grid (index in the corner). `show` swaps the numbers in place."""

    def __init__(self, vals, color=INK, size=30, x=GRID_X, top=GRID_TOP, fmt=fx):
        self.x, self.top, self.size, self.fmt = x, top, size, fmt
        self.cells = VGroup(*[RoundedRectangle(width=CELL_W, height=CELL_H, corner_radius=0.08, stroke_color=RULE,
                                               stroke_width=2, fill_color=PANEL, fill_opacity=1).move_to(cell_center(i, x, top))
                              for i in range(16)])
        self.idx = VGroup(*[num(str(i), 15, DIM).move_to(c.get_corner(UL) + np.array([0.13, -0.12, 0]))
                            for i, c in enumerate(self.cells)])
        self.texts = self._texts(vals, color)
        self.group = VGroup(self.cells, self.idx, self.texts)

    def _texts(self, vals, color, size=None):
        out = VGroup()
        for i, v in enumerate(vals):
            s = v if isinstance(v, str) else self.fmt(v)
            col = color[i] if isinstance(color, (list, tuple)) else color
            t = num(s, size or self.size, col)
            if t.get_width() > CELL_W - 0.16:
                t.scale((CELL_W - 0.16) / t.get_width())
            out.add(t.move_to(self.cells[i]).shift(0.04 * DOWN))
        return out

    def show(self, vals, color=INK, size=None):
        """Animations that replace the numbers; call scene.play(*grid.show(...))."""
        new = self._texts(vals, color, size)
        anims = [Transform(a, b) for a, b in zip(self.texts, new)]
        return anims

    def mark(self, i, color, fill=0.22):
        return self.cells[i].animate.set_stroke(color, 3).set_fill(color, fill)

    def unmark(self, i):
        return self.cells[i].animate.set_stroke(RULE, 2).set_fill(PANEL, 1)


class Panel:
    """Equations stacking down the right half; `head` names where they come from."""

    def __init__(self, scene):
        self.scene, self.rows, self.header = scene, VGroup(), None

    def _place(self, mob):
        if mob.get_width() > PANEL_W:
            mob.scale(PANEL_W / mob.get_width())
        y = PANEL_TOP if not len(self.rows) else self.rows[-1].get_bottom()[1] - 0.32
        mob.move_to([PANEL_X, y, 0], aligned_edge=UL)
        return mob

    def head(self, text, color=DIM):
        new = num(text, 24, color).move_to([PANEL_X, PANEL_TOP + 0.5, 0], aligned_edge=LEFT)
        if self.header is None:
            self.scene.play(FadeIn(new), run_time=0.4)
        else:
            self.scene.play(Transform(self.header, new), run_time=0.4)
            return self.header
        self.header = new
        return new

    def push(self, mob, anim=None):
        self._place(mob)
        self.rows.add(mob)
        self.scene.play(anim(mob) if anim else FadeIn(mob, shift=0.1 * DOWN), run_time=0.7)
        return mob

    def eq(self, tex, size=40, color=INK, t2c=None):
        return self.push(M(tex, size, color, t2c=t2c))

    def text(self, s, size=30, color=SOFT):
        return self.push(num(s, size, color))

    def clear(self):
        if len(self.rows):
            self.scene.play(FadeOut(self.rows), run_time=0.4)
        self.rows = VGroup()


def block_title(text, x=GRID_X, color=SOFT):
    return num(text, 28, color).move_to([x, GRID_TOP + 0.75, 0])


def fp4_line(x0, x1, y, vmax=6, size=22, color=RULE, levels=None, neg=False):
    """A horizontal FP4 number line (0 … 6, or −6 … 6) with every E2M1 level ticked and labelled."""
    lo = -vmax if neg else 0
    px = lambda v: x0 + (float(v) - lo) / (vmax - lo) * (x1 - x0)  # noqa: E731
    levels = levels if levels is not None else toy.FP4_LEVELS + ([-a for a in toy.FP4_LEVELS if a] if neg else [])
    line = Line([px(lo), y, 0], [px(vmax), y, 0], stroke_color=color, stroke_width=2)
    ticks = VGroup(*[Line([px(v), y - 0.1, 0], [px(v), y + 0.1, 0], stroke_color=SOFT, stroke_width=2) for v in levels])
    labs = VGroup(*[num(fx(v), size, DIM).move_to([px(v), y - 0.32, 0]) for v in levels])
    return VGroup(line, ticks, labs), px
