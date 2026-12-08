The recipe is just a table: x gets RHT, W gets 2D, ∂y gets RHT and SR. Build the three `QParams` in `__post_init__` from the `disable_*` flags.
---
The columnwise copy is `x.T.contiguous()`, rotated with `rht_blocks(·, apply_rht())` if the role has RHT, and only then quantised. Its amax is the amax of the rotated tensor.
---
Order matters for SR: rowwise first, then columnwise, from one generator.
---
`update_usage(rowwise_usage=False)` sets data, scale_inv **and** amax of that copy to None.
---
Dgrad is `nvfp4_gemm(qdy.rowwise(), qw.columnwise())`, and Wgrad is `nvfp4_gemm(qdy.columnwise(), qx.columnwise())`.
---
In `_Linear.forward`, `ctx.needs_input_grad[0]` is "x needs a gradient", so Dgrad runs and W needs its columnwise copy. `[1]` is for W: Wgrad runs and x needs its columnwise copy.
---
`autocast`: save a copy of the global state, update it, `yield` inside `try`, restore it in `finally`.
