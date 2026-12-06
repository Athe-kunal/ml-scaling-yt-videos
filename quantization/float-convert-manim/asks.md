
## 3 · Sign · range · offset · offset: halve the window, again and again · beat 4/11
<sub>20261206-055529 · `l3_window.py` → `offset` · frame `slides/asks/20261206-055529_L3_Window_03_offset_b4.png`</sub>

**Q:** here when the yellow line is I don't see what value it is moving on. Precision breaks it into equally spaced lines so I need to see where it is moving

You're right: this bar **zooms**. After each halving the chosen half is stretched to fill the whole bar, so the yellow line seems to jump. It isn't moving: **17.125 stays fixed and the window shrinks around it**.

The same steps, measured on the fixed window $[16, 32)$:

| after $k$ bits | bits | equal slots | slot width $16/2^k$ | slot holding 17.125 |
|---|---|---|---|---|
| 1 | 0 | 2 | 8 | $[16, 24)$ |
| 2 | 00 | 4 | 4 | $[16, 20)$ ← this frame |
| 3 | 000 | 8 | 2 | $[16, 18)$ |
| 4 | 0001 | 16 | 1 | $[17, 18)$ |
| 5 | 00010 | 32 | 0.5 | $[17, 17.5)$ |
| 6 | 000100 | 64 | 0.25 | $[17, 17.25)$ |
| 7 | 0001001 | 128 | 0.125 | $[17.125, 17.25)$ |

So **$k$ bits cut $[16, 32)$ into $2^k$ equal slots, and the bits read as a binary number are the slot index**. After 7 bits: $0001001_2 = 9$, so

$$17.125 = 16 + 9 \times \tfrac{16}{2^7} = 16 + 9 \times 0.125$$

After that, 17.125 sits exactly on the left edge of its slot, so the remaining 16 bits of fp32 are all 0: slot $9 \cdot 2^{16} = 589{,}824$ of $2^{23}$.

The slide should show this fixed ruler, not just the zoom. I'm adding it now (see the chat).
