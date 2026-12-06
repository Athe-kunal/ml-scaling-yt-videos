"""Single source of truth: 17.125 → IEEE-754 fp32 by hand, with exact fractions.

Lessons only draw these rows; tests/test_toy.py checks them against the slide and struct.
"""
from dataclasses import dataclass
from decimal import Decimal, getcontext
from fractions import Fraction as F

getcontext().prec = 60

X = F(137, 8)            # 17.125
INT, FRAC = 17, F(1, 8)  # 17 and 0.125
BIAS, MBITS = 127, 23


# ---------------------------------------------------------------- integer part: ÷ 2, keep remainders
@dataclass
class DivRow:
    n: int   # number divided
    q: int   # quotient (goes to the next row)
    r: int   # remainder = one bit


def int_ladder(n):
    rows = []
    while n > 0:
        rows.append(DivRow(n, n // 2, n % 2))
        n //= 2
    return rows


def read_up(rows):
    """Remainders read bottom-up give the binary digits, most significant first."""
    return "".join(str(r.r) for r in reversed(rows))


# ---------------------------------------------------------------- fraction part: × 2, keep the integer part
@dataclass
class MulRow:
    x: F     # fraction in
    y: F     # x × 2
    bit: int # integer part of y = one bit
    rest: F  # fractional part of y (the next row's input)


def frac_rows(x, max_rows=40):
    """Rows until the fraction is 0 ('zero'), an input repeats ('repeat'), or max_rows ('bits')."""
    rows, seen = [], set()
    while True:
        seen.add(x)
        y = 2 * x
        bit = int(y >= 1)
        rest = y - bit
        rows.append(MulRow(x, y, bit, rest))
        if rest == 0:
            return rows, "zero"
        if rest in seen:
            return rows, "repeat"
        if len(rows) >= max_rows:
            return rows, "bits"
        x = rest


def read_down(rows):
    """Integer parts read top-down give the digits after the point."""
    return "".join(str(r.bit) for r in rows)


def repeat_from(rows):
    """Index of the row whose input comes back as the last row's rest."""
    return next(i for i, r in enumerate(rows) if r.x == rows[-1].rest)


def dec(x, digits=None):
    """Exact decimal of a fraction with a power-of-2 (or 5·2^k) denominator, e.g. 0.125."""
    d = Decimal(x.numerator) / Decimal(x.denominator)
    s = format(d.normalize(), "f")
    return s if digits is None else format(round(d, digits), "f")


# ---------------------------------------------------------------- 17.125
INT_ROWS = int_ladder(INT)
FRAC_ROWS, FRAC_STOP = frac_rows(FRAC)
INT_BITS, FRAC_BITS = read_up(INT_ROWS), read_down(FRAC_ROWS)
FIXED = f"{INT_BITS}.{FRAC_BITS}"                 # 10001.001

# normalise: move the point left until one 1 is in front of it
E = len(INT_BITS) - 1                             # 4 places
LEAD, MANT = INT_BITS[0], (INT_BITS[1:] + FRAC_BITS).rstrip("0") or "0"   # 1 . 0001001
BIASED = E + BIAS                                 # 131
EXP_ROWS = int_ladder(BIASED)
EXP_BITS = read_up(EXP_ROWS).rjust(8, "0")        # 10000011
SIGN_BIT = "0" if X >= 0 else "1"
MANT23 = MANT.ljust(MBITS, "0")
BITS = SIGN_BIT + EXP_BITS + MANT23
NIBBLES = [BITS[i:i + 4] for i in range(0, 32, 4)]
HEX = "0x%08X" % int(BITS, 2)


def decode(sign, exp_bits, mant_bits):
    m = 1 + sum(F(int(b), 2 ** (i + 1)) for i, b in enumerate(mant_bits))
    return (-1) ** int(sign) * m * F(2) ** (int(exp_bits, 2) - BIAS)


# 10001.001 = 16 + 1 + 0.125: the place values of its 1s
PARTS = [F(2) ** (len(INT_BITS) - 1 - i) for i, b in enumerate(INT_BITS) if b == "1"] + \
        [F(1, 2 ** (i + 1)) for i, b in enumerate(FRAC_BITS) if b == "1"]


# ---------------------------------------------------------------- 0.1: never reaches 0 → fill 23 bits, round
@dataclass
class RunOut:
    rows: list       # the ×2 rows until the first repeat
    first: int       # row index the cycle returns to
    bits: str        # fraction bits after the point (enough for normalise + 23 + rounding)
    e: int           # exponent after normalising
    kept: str        # 23 mantissa bits before rounding
    cut: str         # the bits that don't fit (shown in red)
    rounded: str     # 23 bits after round-to-nearest-even
    hex: str
    stored: str      # exact decimal of what fp32 stores


def frac_bits(x, n):
    """First n bits after the point: keep doubling, even through repeats."""
    out = ""
    for _ in range(n):
        x *= 2
        out += str(int(x >= 1))
        x -= int(x >= 1)
    return out


def run_out(x, cut_show=8):
    rows, _ = frac_rows(x, max_rows=12)
    bits = frac_bits(x, 64)
    lead = bits.index("1")
    e = -(lead + 1)
    after = bits[lead + 1:]
    kept, cut = after[:MBITS], after[MBITS:]
    m = int(kept, 2)
    first_cut, rest = cut[0], cut[1:]
    if first_cut == "1" and ("1" in rest or m & 1):   # above half, or exactly half and odd
        m += 1
    rounded = format(m, f"0{MBITS}b")
    exp_bits = format(e + BIAS, "08b")
    word = int("0" + exp_bits + rounded, 2)
    stored = dec(decode("0", exp_bits, rounded))
    return RunOut(rows, repeat_from(rows), bits, e, kept, cut[:cut_show], rounded, "0x%08X" % word, stored)


POINT_ONE = run_out(F(1, 10))


# ---------------------------------------------------------------- subnormals
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sup(n):
    return str(n).translate(SUP)


def fmt_bits(x, ebits=8, mbits=MBITS):
    """Exact encoding of a Fraction in any binary format (round half to even, subnormals, overflow → inf)."""
    bias = 2 ** (ebits - 1) - 1
    sign = "1" if x < 0 else "0"
    a = abs(F(x))
    if a == 0:
        return sign + "0" * (ebits + mbits)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if a < F(2) ** e:
        e -= 1
    q = max(e, 1 - bias) - mbits                  # place value of the last kept bit
    m = a / F(2) ** q
    fl = m.numerator // m.denominator
    rem = m - fl
    if rem > F(1, 2) or (rem == F(1, 2) and fl % 2):
        fl += 1
    if fl == 2 ** (mbits + 1):
        fl, q = fl // 2, q + 1
    if fl >= 2 ** mbits:
        E = q + mbits
        if E > bias:
            return sign + "1" * ebits + "0" * mbits
        return sign + format(E + bias, f"0{ebits}b") + format(fl - 2 ** mbits, f"0{mbits}b")
    return sign + "0" * ebits + format(fl, f"0{mbits}b")


def fp32_bits(x):
    return fmt_bits(x, 8, MBITS)


def decode_sub(mant_bits):
    """Exponent field 0: value = 0.mantissa × 2^-126 (no hidden 1)."""
    return sum(F(int(b), 2 ** (i + 1)) for i, b in enumerate(mant_bits)) * F(1, 2 ** (BIAS - 1))


@dataclass
class Subnormal:
    x: F
    lead: str       # "1" of the normalised form
    frac: str       # bits after the point (normalised)
    e: int          # normalised exponent (−129)
    shift: int      # places the point moves left to reach 2^-126
    shifted: str    # bits after "0." once the exponent is −126
    mant23: str
    bits: str
    hex: str


def subnormal(lead, frac, e):
    x = (1 + sum(F(int(b), 2 ** (i + 1)) for i, b in enumerate(frac))) * F(2) ** e
    shift = (1 - BIAS) - e
    shifted = "0" * (shift - 1) + lead + frac
    mant23 = shifted.ljust(MBITS, "0")[:MBITS]
    bits = "0" + "0" * 8 + mant23
    return Subnormal(x, lead, frac, e, shift, shifted, mant23, bits, "0x%08X" % int(bits, 2))


SUB = subnormal("1", "01", -129)                 # 1.01₂ × 2^-129 ≈ 1.84e-39


@dataclass
class Fade:
    label: str      # 2⁻¹³⁰
    x: F
    bits: str       # all 32 bits
    kind: str       # normal | subnormal | zero
    sig: int        # significant bits left


def fade_row(k):
    x = F(1, 2 ** k)
    bits = fp32_bits(x)
    exp, mant = bits[1:9], bits[9:]
    if exp != "00000000":
        kind, sig = "normal", MBITS + 1
    elif "1" in mant:
        kind, sig = "subnormal", MBITS - mant.index("1")
    else:
        kind, sig = "zero", 0
    return Fade(f"2{sup(-k)}", x, bits, kind, sig)


FADING = [fade_row(k) for k in (126, 127, 130, 149, 150)]


# ---------------------------------------------------------------- fp32 vs fp16 vs bf16
@dataclass
class Fmt:
    name: str
    ebits: int
    mbits: int
    bias: int


FMTS = [Fmt("fp32", 8, 23, 127), Fmt("fp16", 5, 10, 15), Fmt("bf16", 8, 7, 127)]


@dataclass
class Encoded:
    name: str
    ebits: int
    mbits: int
    bias: int
    biased: int      # stored exponent (as an integer)
    exp_bits: str
    mant: str
    bits: str
    hex: str
    value: F         # what the format stores
    exact: bool


def bits_value(bits, ebits, mbits):
    bias = 2 ** (ebits - 1) - 1
    e, m = int(bits[1:1 + ebits], 2), bits[1 + ebits:]
    frac = sum(F(int(b), 2 ** (i + 1)) for i, b in enumerate(m))
    v = (frac * F(2) ** (1 - bias)) if e == 0 else (1 + frac) * F(2) ** (e - bias)
    return -v if bits[0] == "1" else v


def encode_in(x, f):
    bits = fmt_bits(x, f.ebits, f.mbits)
    v = bits_value(bits, f.ebits, f.mbits)
    eb = bits[1:1 + f.ebits]
    return Encoded(f.name, f.ebits, f.mbits, f.bias, int(eb, 2), eb, bits[1 + f.ebits:], bits,
                   "0x%0*X" % (len(bits) // 4, int(bits, 2)), v, v == x)


CMP = [encode_in(X, f) for f in FMTS]            # 17.125: exact in all three
CMP_01 = [encode_in(F(1, 10), f) for f in FMTS]  # 0.1: rounded in all three


# ---------------------------------------------------------------- one rule for every format (fp32 … FP8 … FP4)
# value = (−1)^S × 2^(E − bias) × 1.m   (normal),   bias = 2^(e−1) − 1
# value = (−1)^S × 2^(1 − bias) × 0.m   (E field all 0s: subnormal / zero)
# E field all 1s:  "ieee" → Inf (m = 0) / NaN;  "fn" (FP8 E4M3) → normal, only S.1111.111 = NaN;  "none" (FP4) → normal
@dataclass
class Spec:
    name: str
    ebits: int
    mbits: int
    special: str     # ieee | fn | none

    @property
    def bias(self):
        return 2 ** (self.ebits - 1) - 1

    @property
    def nbits(self):
        return 1 + self.ebits + self.mbits

    @property
    def top(self):               # all-ones exponent field
        return 2 ** self.ebits - 1


SPECS = [Spec("fp32", 8, 23, "ieee"), Spec("fp16", 5, 10, "ieee"), Spec("bf16", 8, 7, "ieee"),
         Spec("E4M3", 4, 3, "fn"), Spec("E5M2", 5, 2, "ieee"), Spec("E2M1", 2, 1, "none")]
SPEC = {s.name: s for s in SPECS}
E4M3, E5M2, E2M1 = SPEC["E4M3"], SPEC["E5M2"], SPEC["E2M1"]


def code_value(bits, s):
    """Decode a bit string of format s. Returns a Fraction, or 'inf' / '-inf' / 'nan'."""
    sign, e, m = bits[0], int(bits[1:1 + s.ebits], 2), bits[1 + s.ebits:]
    frac = sum(F(int(b), 2 ** (i + 1)) for i, b in enumerate(m))
    if e == s.top and s.special == "ieee":
        return "nan" if "1" in m else ("-inf" if sign == "1" else "inf")
    if e == s.top and s.special == "fn" and "0" not in m:
        return "nan"
    v = frac * F(2) ** (1 - s.bias) if e == 0 else (1 + frac) * F(2) ** (e - s.bias)
    return -v if sign == "1" else v


def max_val(s):
    if s.special == "ieee":                                   # top normal binade is E = top − 1
        return (2 - F(1, 2 ** s.mbits)) * F(2) ** (s.top - 1 - s.bias)
    if s.special == "fn":                                     # E = top, mantissa all 1s is NaN
        return (2 - F(2, 2 ** s.mbits)) * F(2) ** (s.top - s.bias)
    return (2 - F(1, 2 ** s.mbits)) * F(2) ** (s.top - s.bias)


def min_sub(s):
    return F(2) ** (1 - s.bias - s.mbits)


def min_normal(s):
    return F(2) ** (1 - s.bias)


def binades(s):
    """Range in powers of two: log2(max / smallest subnormal)."""
    import math
    return math.log2(max_val(s) / min_sub(s))


def small_codes(s):
    """All non-negative finite codes (FP8 / FP4 only): [(bits, value)] in increasing value."""
    out = []
    for c in range(2 ** (s.nbits - 1)):
        b = format(c, f"0{s.nbits}b")
        v = code_value(b, s)
        if not isinstance(v, str):
            out.append((b, v))
    return out


def encode_small(x, s):
    """Round x to the nearest code (ties → even mantissa). Too big: Inf for ieee formats, else clamp to max."""
    x = F(x)
    sign = "1" if x < 0 else "0"
    a = abs(x)
    codes = small_codes(s)
    if a > max_val(s):
        if s.special == "ieee":
            # IEEE: overflow → Inf once a reaches max + half a gap (round-to-nearest)
            half = F(2) ** (s.top - 1 - s.bias - s.mbits - 1)
            if a >= max_val(s) + half:
                return sign + "1" * s.ebits + "0" * s.mbits
        return sign + codes[-1][0][1:]
    best = min(codes, key=lambda bv: (abs(bv[1] - a), bv[0][-1] == "1"))
    return sign + best[0][1:]


@dataclass
class Small:
    spec: Spec
    biased: int
    exp_bits: str
    kept: str        # mantissa bits kept before rounding
    cut: str         # bits that don't fit
    up: bool         # rounded up?
    bits: str
    hex: str
    value: F


def by_hand_small(s):
    """17.125 = 1.0001001 × 2⁴ squeezed into s (normal range): keep m bits, round the rest."""
    kept, cut = MANT.ljust(s.mbits, "0")[:s.mbits], MANT[s.mbits:]
    bits = encode_small(X, s)
    up = bits[1 + s.ebits:] != kept
    v = code_value(bits, s)
    return Small(s, E + s.bias, format(E + s.bias, f"0{s.ebits}b"), kept, cut, up, bits,
                 "0x%0*X" % ((s.nbits + 3) // 4, int(bits, 2)), v)


FP8_X = [by_hand_small(E4M3), by_hand_small(E5M2)]       # 17.125 → 18 (E4M3) · 16 (E5M2)
FP4_CODES = small_codes(E2M1)                            # 0, 0.5, 1, 1.5, 2, 3, 4, 6


# ---------------------------------------------------------------- sign · range · offset
# A float = which side of 0 (sign) · which window [2^e, 2^(e+1)) (range) · which of 2^m equal slots (offset).
# Halving [16, 32) again and again: left half → 0, right half → 1. Those bits ARE the mantissa.
@dataclass
class Halve:
    lo: F
    hi: F
    mid: F
    bit: int


def halvings(x, e, n):
    lo, hi, out = F(2) ** e, F(2) ** (e + 1), []
    for _ in range(n):
        mid = (lo + hi) / 2
        bit = int(x >= mid)
        out.append(Halve(lo, hi, mid, bit))
        lo, hi = (mid, hi) if bit else (lo, mid)
    return out


HALVES = halvings(X, E, len(MANT))                 # 7 halvings → 0001001, then x sits on a tick
OFFSET = X - F(2) ** E                             # 1.125
SLOT32 = int(MANT23, 2)                            # 589,824 of 2²³


def e_range(s):
    """Exponents of the normal windows [2^e, 2^(e+1)) the format has."""
    hi = s.top - 1 - s.bias if s.special == "ieee" else s.top - s.bias
    return 1 - s.bias, hi


@dataclass
class Window:
    spec: Spec
    e: int           # window of x, or the top window when x is past it
    has: bool        # does the format have x's window?
    slots: int       # 2^m slots per window
    width: F         # one slot = 2^(e − m)
    below: int       # slot just below (or at) x
    slot: int        # slot after rounding
    exact: bool
    mant: str        # slot in m bits = the mantissa field
    value: F


def window(x, s):
    bits = encode_small(x, s) if s.nbits <= 8 else None
    lo_e, hi_e = e_range(s)
    has = lo_e <= E <= hi_e
    e = E if has else hi_e
    slots, width = 2 ** s.mbits, F(2) ** (e - s.mbits)
    if bits is None:                               # fp32 / fp16 / bf16: 17.125 is exact
        mant = MANT.ljust(s.mbits, "0")[:s.mbits]
        value = (1 + F(int(mant, 2), slots)) * F(2) ** e
    else:
        mant, value = bits[1 + s.ebits:], code_value(bits, s)
    below = min(int((min(x, F(2) ** (e + 1)) - F(2) ** e) / width), slots - 1)
    return Window(s, e, has, slots, width, below, int(mant, 2), value == x, mant, value)


WINDOWS = [window(X, s) for s in SPECS]            # fp32 … E2M1


# ---------------------------------------------------------------- NVFP4 (lessons 14–23)
# Sources: NVIDIA "Pretraining LLMs with NVFP4" (arXiv 2509.25149, App. B) and the Radical Numerics
# NVFP4 post. All arithmetic is exact (Fractions); the slides only print these numbers.
FP4_MAX, E4M3_MAX = 6, 448
NV_BLOCK = [F(s) for s in ("0.12", "-0.5", "3.1", "0.07", "-1.9", "0", "2.4", "-0.33",
                           "0.9", "-7.2", "0.15", "1.05", "-0.6", "4.4", "0.01", "-2.2")]
NV_AMAX_T = F(20)                                  # the whole tensor's amax (another block holds it)


def e4m3(v):
    """Round a positive scale to E4M3 (RNE, saturate at 448). Returns (value, 8 bits)."""
    bits = encode_small(min(F(v), F(E4M3_MAX)), E4M3)
    return code_value(bits, E4M3), bits


def e2m1(v):
    """RNE to FP4 E2M1 after clamping to ±6. Returns (value, 4 bits); −0 keeps its sign bit."""
    v = max(min(F(v), F(FP4_MAX)), -F(FP4_MAX))
    bits = encode_small(v, E2M1)
    return code_value(bits, E2M1), bits


FP4_LEVELS = [v for _, v in FP4_CODES]             # 0 … 6


def fp4_neighbours(v):
    """The two FP4 levels around |v| (same sign as v)."""
    a, s = abs(F(v)), (1 if v >= 0 else -1)
    lo = max(l for l in FP4_LEVELS if l <= a)
    hi = min((l for l in FP4_LEVELS if l >= a), default=FP4_LEVELS[-1])
    return s * lo, s * hi


@dataclass
class NV:
    x: list
    amax_t: F
    s_enc: F             # 6·448 / amax_t                       (Eq. 1)
    s_dec: F             # 1 / s_enc
    amax_b: F
    s_dec_b: F           # amax_b / 6                            (Eq. 2)
    pre: F               # s_enc · s_dec_b, before E4M3
    s_b: F               # E4M3(pre): the stored byte's value    (Eq. 3)
    s_b_bits: str
    s_enc_b: F           # 1 / (s_b · s_dec)
    v: list              # x · s_enc_b
    clamped: list        # indices where |v| > 6
    q: list              # E2M1 values                           (Eq. 4)
    codes: list          # 4-bit codes
    deq: list            # q · s_b · s_dec
    err: list
    mse: F


def nvfp4(x, amax_t, round_scale=True):
    s_enc = F(FP4_MAX * E4M3_MAX) / amax_t
    s_dec = 1 / s_enc
    amax_b = max(abs(a) for a in x)
    s_dec_b = amax_b / FP4_MAX
    pre = s_enc * s_dec_b
    s_b, s_b_bits = e4m3(pre) if round_scale else (pre, "")
    s_enc_b = 1 / (s_b * s_dec)
    v = [a * s_enc_b for a in x]
    qc = [e2m1(a) for a in v]
    q, codes = [c[0] for c in qc], [c[1] for c in qc]
    deq = [a * s_b * s_dec for a in q]
    err = [d - a for d, a in zip(deq, x)]
    return NV(x, amax_t, s_enc, s_dec, amax_b, s_dec_b, pre, s_b, s_b_bits, s_enc_b, v,
              [i for i, a in enumerate(v) if abs(a) > FP4_MAX], q, codes, deq, err,
              sum(e * e for e in err) / len(err))


NVX = nvfp4(NV_BLOCK, NV_AMAX_T)                  # 161.28 → 160, encode 0.84, MSE 0.0393
NVX_EXACT = nvfp4(NV_BLOCK, NV_AMAX_T, round_scale=False)   # the same with an unrounded scale


def mxfp4(x):
    """MXFP4: one power-of-two scale, rounded up so the block max fits (paper App. B.4)."""
    import math
    amax = max(abs(a) for a in x)
    k = math.ceil(math.log2(amax / FP4_MAX))
    s = F(2) ** k
    q = [e2m1(a / s)[0] for a in x]
    deq = [a * s for a in q]
    return s, k, q, deq, sum((d - a) ** 2 for d, a in zip(deq, x)) / len(x)


MX = mxfp4(NV_BLOCK)                              # scale 2 → max code used is 4, MSE ≈ 0.0996

# the blog's outlier figure: one scale 8/6 for 16 activations
OUTLIER = [F(s) for s in ("0.2484", "-0.0691", "0.3238", "0.7615", "8", "-0.1171", "0.7896", "0.3837",
                          "-4", "0.2713", "-0.2317", "-0.2329", "0.121", "-0.9566", "3", "-0.2811")]
OUT_Q = [e2m1(a * F(6, 8))[0] for a in OUTLIER]
OUT_DEQ = [a * F(8, 6) for a in OUT_Q]

# blockwise GEMM: a second block w (its own tensor amax) · our block x
NV_W = [F(s) for s in ("0.5", "-1.2", "0.3", "2.8", "-0.7", "1.1", "-0.2", "0.9",
                       "-1.5", "0.4", "2.1", "-0.6", "1.3", "-0.1", "0.8", "-2.6")]
NV_W_AMAX_T = F(5)
NVW = nvfp4(NV_W, NV_W_AMAX_T)
DOT_Q = sum(a * b for a, b in zip(NVX.q, NVW.q))                   # FP4 × FP4, accumulated in FP32
DOT_BLOCK = NVX.s_b * NVW.s_b * DOT_Q                              # Eq. 5 for one block
ALPHA = NV_AMAX_T * NV_W_AMAX_T / F(FP4_MAX * E4M3_MAX) ** 2      # tensor decode scales, once
DOT_NV = ALPHA * DOT_BLOCK
DOT_TRUE = sum(a * b for a, b in zip(NV_BLOCK, NV_W))


# Hadamard: H_d entries ±1/√d (d = 4, 16 → exact ¼, ½)
def hadamard(d):
    h = [[F(1)]]
    while len(h) < d:
        h = [r + r for r in h] + [r + [-a for a in r] for r in h]
    import math
    k = F(1, int(math.isqrt(d)))
    return [[a * k for a in r] for r in h]


def rht(x, signs):
    """x · (S·H): flip the signs of H's rows, then multiply the row vector x by it."""
    H = hadamard(len(x))
    SH = [[s * a for a in r] for s, r in zip(signs, H)]
    return [sum(x[i] * SH[i][j] for i in range(len(x))) for j in range(len(x))], SH


def rms(x):
    import math
    return math.sqrt(sum(float(a) ** 2 for a in x) / len(x))


H4_X = [F(8), F(1, 2), F("-0.3"), F("0.2")]
H4_S = [1, -1, 1, 1]
H4_Y, H4_SH = rht(H4_X, H4_S)                      # [3.7, 4.0, 3.8, 4.5]
H16_S = [1, 1, 1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1]
H16_Y, _ = rht(NV_BLOCK, H16_S)                    # amax 7.2 → 5.6675
NVH = nvfp4(H16_Y, NV_AMAX_T)                      # quantise in the rotated space


# stochastic rounding: P(hi) = (v − lo)/(hi − lo)
def sr_probs(v):
    lo, hi = fp4_neighbours(v)
    if lo == hi:
        return lo, hi, F(1)
    return lo, hi, (v - lo) / (hi - lo)


SR_V = NVX.v[2]                                    # 2.604 → 3 w.p. 0.604
SR_SMALL = NVX.v[0]                                # 0.1008 → 0.5 w.p. 0.2016


def sr_running_means(v, ns=(1, 10, 100, 1000, 10000), seed=0):
    import random
    rnd = random.Random(seed)
    lo, hi, p = sr_probs(v)
    out, total, k = [], F(0), 0
    for n in ns:
        while k < n:
            total += hi if rnd.random() < float(p) else lo
            k += 1
        out.append((n, float(total / n)))
    return out


SR_MEANS = sr_running_means(SR_V)

# 2D vs 1D block scaling, scaled down to 4-wide blocks so the numbers fit on a slide (toy, no E4M3 step)
W4 = [[F(s) for s in r] for r in (("0.9", "-0.2", "0.4", "1.8"), ("0.3", "2.4", "-0.5", "0.1"),
                                  ("-1.1", "0.6", "0.2", "-0.4"), ("0.7", "-0.3", "1.5", "0.05"))]


def q_blocks(rows):
    """Quantise each row with its own scale amax/6 → dequantised values."""
    out = []
    for r in rows:
        s = max(abs(a) for a in r) / FP4_MAX
        out.append([e2m1(a / s)[0] * s for a in r])
    return out


def transpose(m):
    return [list(c) for c in zip(*m)]


W_ROW = q_blocks(W4)                               # fprop: blocks along rows (reduction dim of x·Wᵀ)
W_COL = transpose(q_blocks(transpose(W4)))         # dgrad: blocks along columns
_s2d = max(abs(a) for r in W4 for a in r) / FP4_MAX
W_2D = [[e2m1(a / _s2d)[0] * _s2d for a in r] for r in W4]   # one 4×4 block: same either way
