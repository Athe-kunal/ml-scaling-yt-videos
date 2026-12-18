"""Lesson 26 · the whole NVFP4 training recipe (paper §4, Fig. 5, App. D–E; blog 'Recipe Summary'):
per-GEMM table, what stays in high precision, the late switch to BF16, and the 12B / 10T-token results."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from widgets import *  # noqa: F401,F403
from nvwidgets import *  # noqa: F401,F403
import toy

COLS = [-5.75, -3.45, -1.5, 0.75, 3.6, 6.15]
HEAD = ["GEMM", "computes", "RHT", "blocks", "rounding", "output"]
ROWS = [
    ("Fprop", "y = x · Wᵀ", "no", "x 1×16 · W 16×16", "RNE", "BF16"),
    ("Dgrad", "∂x = ∂y · W", "no", "∂y 1×16 · W 16×16", "∂y SR · W RNE", "BF16"),
    ("Wgrad", "∂W = xᵀ · ∂y", "16×16", "1×16 · 1×16", "x RNE · ∂y SR", "FP32"),
]


class L26_Recipe(Lesson):
    NUM, TITLE, SUB = 26, "The NVFP4 recipe", "all of it, for one linear layer"
    NB = "§9"
    SECTIONS = ["title", "gemms", "layers", "results", "cue", "cue_main"]
    TOPICS = {"cue_main": "→ notebook §10: the main function", "cue": "→ notebook §9: the NVFP4 linear layer", "gemms": "Fprop · Dgrad · Wgrad", "layers": "what stays in BF16 / FP32", "results": "12B model, 10T tokens"}

    def gemms(self):
        src = num("paper Fig. 5", 24, DIM).move_to([0, 3.45, 0])
        head = VGroup(*[num(h, 28, DIM).move_to([x, 2.6, 0]) for h, x in zip(HEAD, COLS)])
        rule = Line([-6.6, 2.3, 0], [6.8, 2.3, 0], stroke_color=RULE)
        self.play(FadeIn(src), FadeIn(head), ShowCreation(rule))
        cols = [INK, SOFT, ACCENT, BLUE, GOLD, SOFT]
        caps = ["forward: no transform, round to nearest", "backward to the input: SR on the gradient",
                "weight gradient: RHT on both inputs, SR on ∂y"]
        for i, r in enumerate(ROWS):
            y = 1.75 - i * 0.85
            row = VGroup(*[num(c, 27, col).move_to([x, y, 0]) for c, x, col in zip(r, COLS, cols)])
            self.play(LaggedStartMap(FadeIn, row, lag_ratio=0.08), run_time=0.8)
            self.say(caps[i])
            self.beat()
        foot = VGroup(num("every GEMM: FP4 × FP4, accumulate FP32, block scales in the K loop", 26, SOFT),
                      num("W is quantised once as 16×16 blocks and reused, transposed, in Dgrad", 26, SOFT)
                      ).arrange(DOWN, buff=0.15).move_to([0, -1.35, 0])
        self.play(FadeIn(foot))
        self.say("lessons 17 · 19 · 20 · 21 · 22, all in one table", ACCENT)
        self.beat()
        self.clear_all()

    def layers(self):
        src = num("paper §4.1", 24, DIM).move_to([0, 3.45, 0])
        groups = VGroup(
            num("kept in BF16", 32, BLUE),
            num("embeddings · output head · norms · softmax · attention QKᵀ and ·V", 28, INK),
            num("≈ 15% of linear layers, mostly the last (12B: first 2 + last 8 blocks = 16%)", 28, INK),
            num("kept in FP32", 32, BLUE),
            num("master weights · weight gradients · optimizer states", 28, INK),
            num("late switch", 32, GOLD),
            num("switch to BF16 at 8.2T of 10T tokens (≈ 18%): matches FP8 loss", 28, INK),
            num("forward only: loss gap 1.5% → 0.5% · backward only: no gain", 28, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([0, 0.35, 0])
        for k in range(3, len(groups)):
            groups[k].shift((0.2 if k < 5 else 0.4) * DOWN)
        groups.shift(0.3 * UP)
        self.play(FadeIn(src))
        for a, b, cap in ((0, 3, "the sensitive parts never go to FP4"), (3, 5, "everything the optimizer touches stays FP32"),
                          (5, 8, "most of the remaining gap comes from the forward pass")):
            self.play(LaggedStartMap(FadeIn, groups[a:b], lag_ratio=0.2))
            self.say(cap)
            self.beat()
        self.clear_all()

    def results(self):
        src = num("paper §3 · §5 · Table 2", 24, DIM).move_to([0, 3.45, 0])
        rows = [("model", "12B hybrid Mamba-Transformer, 10T tokens"),
                ("loss vs FP8", "< 1% worse while stable · ≈ 1.5% after LR decay"),
                ("MMLU-Pro (5-shot)", "62.58 NVFP4  vs  62.62 FP8"),
                ("GSM8k CoT", "92.27 NVFP4  vs  89.08 FP8"),
                ("vs MXFP4 (8B, 1T)", "MXFP4 needs 1.36T tokens to match NVFP4 at 1T"),
                ("throughput", "FP4 math: 2× FP8 on GB200, 3× on GB300")]
        g = VGroup()
        for i, (k, v) in enumerate(rows):
            y = 2.45 - i * 0.78
            g.add(VGroup(num(k, 30, DIM).move_to([-1.6, y, 0], aligned_edge=RIGHT), num(v, 30, INK).move_to([-1.2, y, 0], aligned_edge=LEFT)))
        self.play(FadeIn(src))
        for i, r in enumerate(g):
            self.play(FadeIn(r, shift=0.1 * RIGHT), run_time=0.5)
            if i in (1, 3, 5):
                self.say(["close to FP8 over a 10T-token run", "accuracy matches FP8 within noise", "4 bits, trained end to end"][(1, 3, 5).index(i)],
                         ACCENT if i == 5 else SOFT)
                self.beat()
        self.clear_all()

    def cue(self):
        self.notebook("§9", "the NVFP4 linear layer", ['nvfp4_quant', 'fprop', 'dgrad', 'wgrad_operands', 'wgrad', 'NVFP4LinearFn', 'NVFP4Linear', 'layer_precisions', 'precision_at', 'convert_to_nvfp4', 'set_precision'])

    def cue_main(self):
        self.notebook("§10", "the main function: every step in order", ["nvfp4_end_to_end"], "loss 0.982 → 0.041 · ✓ all steps")


split_sections(L26_Recipe, globals())
