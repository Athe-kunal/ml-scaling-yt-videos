"""Lesson 22 · 2D (16×16) weight blocks (paper §4.3, blog 'The Chain Rule Problem'): with 1×16 blocks the
forward pass and the backward pass see different quantised weights; one square block makes them identical.
Shown with 4-wide blocks (a toy) so the numbers fit on the slide."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

FLAT = lambda m: [a for r in m for a in r]  # noqa: E731
LX, RX, TOP = -3.6, 3.6, 1.3


class L22_Blocks2D(Lesson):
    NUM, TITLE, SUB = 22, "2D blocks for weights", "forward and backward must see the same W"
    SECTIONS = ["title", "problem", "fix"]
    TOPICS = {"problem": "1×16 blocks: Q(W) in fwd ≠ Q(W) in bwd", "fix": "one 16×16 block: the same both ways"}

    def problem(self):
        eqs = VGroup(M(r"\text{fprop:}\ \ y = Q(x)\, Q(W^\top)", 40, INK), M(r"\text{dgrad:}\ \ \partial x = Q(\partial y)\, Q(W)", 40, INK))
        eqs.arrange(RIGHT, buff=1.2).move_to([0, 3.05, 0])
        src = num("blog 'The Chain Rule Problem' · paper §4.3 — toy: blocks of 4 instead of 16", 22, DIM).move_to([0, 3.6, 0])
        self.play(FadeIn(src), FadeIn(eqs))
        self.say("each GEMM blocks its inputs along its own reduction dim")
        self.beat()

        g1 = Grid16(FLAT(toy.W_ROW), BLUE, x=LX, top=TOP)
        g2 = Grid16(FLAT(toy.W_COL), PINK, x=RX, top=TOP)
        t1 = num("fwd: W in row blocks", 26, BLUE).move_to([LX, TOP + 0.72, 0])
        t2 = num("bwd: W in column blocks", 26, PINK).move_to([RX, TOP + 0.72, 0])
        rows = VGroup(*[SurroundingRectangle(g1.cells[4 * r:4 * r + 4], stroke_color=BLUE, buff=0.03) for r in range(4)])
        cols = VGroup(*[SurroundingRectangle(VGroup(*[g2.cells[4 * r + c] for r in range(4)]), stroke_color=PINK, buff=0.03) for c in range(4)])
        self.play(FadeIn(g1.group), FadeIn(t1), ShowCreation(rows))
        self.say("forward: one scale per row of W", BLUE)
        self.beat()
        self.play(FadeIn(g2.group), FadeIn(t2), ShowCreation(cols))
        self.say("backward: one scale per column → different rounding", PINK)
        self.beat()

        diff = [i for i, (a, b) in enumerate(zip(FLAT(toy.W_ROW), FLAT(toy.W_COL))) if a != b]
        self.play(*[g1.mark(i, GOLD, 0.15) for i in diff], *[g2.mark(i, GOLD, 0.15) for i in diff])
        self.say(f"{len(diff)} of 16 weights differ between fwd and bwd", GOLD)
        self.beat()
        note = num("the gradient we compute belongs to a different W than the one used forward", 28, GOLD).move_to([0, -1.75, 0])
        self.play(FadeIn(note))
        self.say("the chain rule no longer holds exactly", GOLD)
        self.beat()
        self.clear_all()

    def fix(self):
        src = num("paper §4.3 · App. E.5", 22, DIM).move_to([0, 3.6, 0])
        eq = M(r"Q_{2D}(W)^\top = Q_{2D}(W^\top)", 48, ACCENT).move_to([0, 3.0, 0])
        g = Grid16(FLAT(toy.W_2D), ACCENT, x=LX, top=TOP)
        box = SurroundingRectangle(g.cells, stroke_color=ACCENT, buff=0.06)
        t = num("one scale for the whole square", 26, ACCENT).move_to([LX, TOP + 0.72, 0])
        self.play(FadeIn(src), FadeIn(g.group), ShowCreation(box), FadeIn(t))
        self.play(Write(eq))
        self.say("a square block reads the same along rows or columns", ACCENT)
        self.beat()
        rows = VGroup(
            num("weights: 16×16 blocks (fwd and bwd identical)", 28, ACCENT),
            num("activations, gradients: 1×16 (less sensitive)", 28, SOFT),
            num("price: one scale per 256 weights, coarser", 28, PINK),
            num("12B ablation: removing 2D weights hurt loss", 28, SOFT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.3, 0.3, 0])
        for i, r in enumerate(rows):
            self.play(FadeIn(r, shift=0.1 * RIGHT), run_time=0.5)
        self.say("consistency matters more than resolution for weights")
        self.beat()
        self.clear_all()


split_sections(L22_Blocks2D, globals())
