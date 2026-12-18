"""Lesson 23 · Random Hadamard Transform (paper §4.2 + App. C, blog 'Orthogonal mixing'): x' = x·(S·H),
outlier energy spreads (amax 8 → 4.5, RMS kept), cancels inside the GEMM, used only on Wgrad inputs."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

H4 = r"\frac{1}{2}\begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & -1 & 1 & -1 \\ 1 & 1 & -1 & -1 \\ 1 & -1 & -1 & 1 \end{bmatrix}"


def cells4(vals, y, color, x0=-5.8, w=1.2):
    g = VGroup()
    for k, v in enumerate(vals):
        r = RoundedRectangle(width=w, height=0.7, corner_radius=0.08, stroke_color=RULE, stroke_width=2, fill_color=PANEL,
                             fill_opacity=1).move_to([x0 + k * (w + 0.1), y, 0])
        g.add(VGroup(r, num(fx(v), 32, color).move_to(r)))
    return g


class L23_Hadamard(Lesson):
    NUM, TITLE, SUB = 23, "Random Hadamard transform", "spread the outlier before rounding"
    NB = "§7"
    SECTIONS = ["title", "idea", "block", "gemm", "cue"]
    TOPICS = {"cue": "→ notebook §7: the random Hadamard transform", "idea": "4 values: H₄ spreads the outlier 8", "block": "our 16 values: amax 7.2 → 5.67",
              "gemm": "why it is free in the GEMM · where it is used"}

    def idea(self):
        P = Panel(self)
        P.head("orthogonal mixing")
        x = cells4(toy.H4_X, 1.9, INK)
        xl = num("x", 30, SOFT).next_to(x, UP, buff=0.15)
        self.play(FadeIn(x), FadeIn(xl))
        self.play(Indicate(x[0], color=GOLD))
        self.say("one outlier, 8, sets the block scale; the rest round to 0")
        self.beat()

        P.eq(r"H_4 = " + H4, 34)
        self.say("Hadamard: entries ±½, rows orthogonal")
        self.beat()
        P.eq(r"S = \mathrm{diag}(1, -1, 1, 1),\quad H = S H_4", 34)
        self.say("a random sign per row avoids unlucky alignments")
        self.beat()
        P.eq(r"x'_1 = \tfrac{1}{2}(8 - 0.5 - 0.3 + 0.2) = 3.7", 34, t2c={"3.7": ACCENT})
        y = cells4(toy.H4_Y, 0.4, ACCENT)
        yl = num("x' = x · H", 30, ACCENT).next_to(y, UP, buff=0.15)
        self.play(TransformFromCopy(x, y), FadeIn(yl), run_time=1.2)
        self.say("every output mixes all four inputs", ACCENT)
        self.beat()

        stats = VGroup(num(f"amax:  8 → {fx(max(toy.H4_Y))}", 32, GOLD),
                       num(f"RMS:  {toy.rms(toy.H4_X):.2f} → {toy.rms(toy.H4_Y):.2f}  (unchanged)", 32, SOFT),
                       num("amax / RMS:  1.99 → 1.12", 32, ACCENT)).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        stats.move_to([-3.75, -1.6, 0])
        self.play(FadeIn(stats, shift=0.1 * UP))
        self.say("same energy, no spike: FP4's few levels fit much better", ACCENT)
        self.beat()
        self.clear_all()

    def block(self):
        P = Panel(self)
        g = Grid16(toy.NV_BLOCK)
        self.play(FadeIn(g.group), FadeIn(block_title("our block x")))
        P.head("16×16 RHT, as in the paper")
        P.eq(r"x' = x \cdot (S\, H_{16}),\quad (H_{16})_{ij} = \pm\tfrac{1}{4}", 36)
        self.say("same idea with d = 16: one random sign vector, fixed seed")
        self.beat()
        self.play(*g.show(toy.H16_Y, ACCENT))
        self.say("rotated block", ACCENT)
        self.beat()
        top = max(range(16), key=lambda i: abs(toy.H16_Y[i]))
        self.play(g.mark(top, GOLD))
        P.text(f"amax: 7.2 → {fx(max(abs(a) for a in toy.H16_Y))}", 30, GOLD)
        P.text(f"RMS: {toy.rms(toy.NV_BLOCK):.3f} → {toy.rms(toy.H16_Y):.3f} (unchanged)", 30, SOFT)
        self.say("the spike shrinks, the energy stays", GOLD)
        self.beat()
        P.text(f"NVFP4 on x':  scale {fx(toy.NVH.pre, 2)} → E4M3 {fx(toy.NVH.s_b)}", 30, EXP_C)
        P.eq(r"\mathrm{MSE}:\ " + fx(toy.NVX.mse, 4) + r" \;\to\; " + fx(toy.NVH.mse, 4), 40, ACCENT)
        P.text("(scales are computed after rotating)", 26, DIM)
        self.say("quantising the rotated block: 44% less error", ACCENT)
        self.beat()
        self.clear_all()

    def gemm(self):
        src = num("paper Eq. 6 · §4.2", 24, DIM).move_to([0, 3.35, 0])
        eq = M(r"(A H)(H^\top B) = A\,(H H^\top)\,B = A B", 52, INK, t2c={r"H H^\top": ACCENT}).move_to([0, 2.4, 0])
        self.play(FadeIn(src), Write(eq))
        self.say("rotate both GEMM inputs along K: the rotation cancels", ACCENT)
        self.beat()
        rows = VGroup(
            VGroup(num("used on", 30, DIM), num("Wgrad only: ∂W = xᵀ · ∂y (both inputs, along tokens)", 30, ACCENT)),
            VGroup(num("not on", 30, DIM), num("Fprop, Dgrad: it hurt in the 1.2B ablation", 30, PINK)),
            VGroup(num("size", 30, DIM), num("d = 16: d = 4 worse, d = 128 only slightly better (12B)", 30, SOFT)),
            VGroup(num("signs", 30, DIM), num("one random sign vector, fixed seed, every layer", 30, SOFT)),
            VGroup(num("cost", 30, DIM), num("a 16×16 matmul per tile, fused into the quantize kernel", 30, SOFT)),
        )
        for i, r in enumerate(rows):
            r[0].move_to([-4.2, 1.1 - i * 0.68, 0], aligned_edge=RIGHT)
            r[1].move_to([-3.9, 1.1 - i * 0.68, 0], aligned_edge=LEFT)
        for i, r in enumerate(rows):
            self.play(FadeIn(r, shift=0.1 * RIGHT), run_time=0.5)
            if i in (0, 1, 4):
                self.say(["Wgrad is where it helped in the ablations", "rotating Fprop or Dgrad would mean rotating W too",
                          "cheap: memory-bound, fused"][(0, 1, 4).index(i)])
                self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§7", "the random Hadamard transform", ['build_hadamard_matrix', 'get_wgrad_sign_vector', 'apply_rht', 'rht_blocks', 'compute_stats'])


split_sections(L23_Hadamard, globals())
