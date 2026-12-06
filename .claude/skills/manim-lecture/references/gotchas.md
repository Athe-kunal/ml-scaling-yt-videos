# ManimGL 1.7 + manim-slides gotchas

Each of these cost real debugging time on an earlier lecture (whisper-manim, soft-mtp-manim,
packing-manim). Read before writing lesson code; re-read when something renders oddly.

## Slides / beats

- **Never call `self.wait()` inside a lesson.** manim-slides cuts slides by counting `play()`
  calls; `wait()` frames go into the video but aren't counted, so every later slide boundary
  drifts one animation early (a beat ends showing the *previous* state). When you need the final
  state rendered (e.g. after resetting mobjects post-animation), play a 0.1 s
  `self.play(Animation(mob), run_time=0.1)` instead.
- `beat()` and `clear_all()` are lazy (they fire when the next animation starts) so section scenes
  join without empty keypresses. Don't `self.add(...)` a stage right after a pending `clear_all()`
  — the add happens before the fade and the fade then removes it. Bring things in with
  `self.play(FadeIn(...))`, which flushes first.
- Don't name a section `setup` (shadows `Scene.setup`, the lesson dies with
  "no attribute _pending_beat"). Avoid other Scene method names too (`construct`, `play`, `wait`, `add`, `remove`).
- `skip_reversing = True` in Lesson: ← replays the previous beat forward (reversed clips only serve V).

## Mobject identity (the one that bites hardest)

- **`scene.remove(x)` where `x` is inside an on-screen group splits that group**: ManimGL
  replaces the parent in `scene.mobjects` with its other children. Anything you add to the
  parent afterwards is never drawn. Symptom: half-transformed glyphs, ghost digits, a widget
  that stops updating. Fix: never swap a child object for a new one — keep the same objects and
  reset them in place with `child.become(fresh)`.
- `Transform(a, b)` / `a.animate...` add `a` to the scene top level if it isn't already in the
  scene's family. Same root cause as above when objects get swapped.
- Mobject subclasses must not define a method called `shift` (or `scale`, `move_to`, …):
  `move_to` calls `self.shift(vector)` internally. Name it `play_shift`, `slide`, etc.
- A `Mobject` you create next to a group (e.g. a pointer triangle) is not moved when the group
  moves — reposition it after layout, or make it a submobject.
- Two animations on the same mobject in one `play()` (e.g. `FadeIn(vars)` + `vars.update_anim()`)
  → "could not broadcast input array" errors. Split into two plays.

## Text / LaTeX

- `Text(color=...)` is ignored → always `.set_color()` (style.T / tag / mono do this).
- `get_fill_opacity()` returns a numpy scalar; `set_fill(opacity=x)` with it can raise
  "len() of unsized object" → wrap in `float()`.
- `set_opacity(o)` on a group also raises the fill of empty (fill 0) cells to o → grey blocks.
  Dim by scaling each part: `sq.set_fill(opacity=float(sq.get_fill_opacity()) * o)`,
  `frame.set_stroke(opacity=o)`, `text.set_opacity(o)`.
- LaTeX: `\|` breaks (tipa) → `\Vert`; no `\!` before `\Big(` / `\left(`; `\div` renders as ∇·;
  indexing Tex by substring needs `isolate=`.
- Menlo glyph width ≈ 0.134 frame units per char at font_size 22 (0.146 at 24). Half the frame
  (~6.7 units) fits ~48 chars at size 22 → wrap code lines, 2-space indent.
- `Text("")` is fine as an empty placeholder.
- Menlo draws "." as a centred dot (looks like •) — render a binary point with the text font, align glyphs on DOWN.

## Live mobjects

- FadeIn on `always_redraw` / DecimalNumber-with-updater crashes (point counts change) → `self.fade_in_live(...)`.
- Call `clear_updaters()` before fading `always_redraw` mobjects (fade_all does this).
- Round live DecimalNumbers (−0.00 flicker changes glyph count).
- Never build per-point `axes.c2p` lists or rebuild Text/DashedLines every frame — vectorise, and rebuild only when a value changes.

## Arrows

- ManimGL `Arrow` is a filled shape: `stroke_color` is ignored → `style.arrow()` (fill_color) / `dashed_arrow()`.

## Environment

- Slides are raster video: size them to the screen. render.py `--quality=auto` (default) renders the
  largest 16:9 frame that fits the main screen's physical pixels (Retina 3456×2234 → 3456×1944,
  4K → 3840×2160). Quality is part of the stamp, so a new screen re-renders once.
- The manim-slides Qt player (QVideoWidget) showed slides offset to the right in fullscreen on a
  Retina Mac. `make <name>` therefore presents the reveal.js page in a fullscreen Chrome app
  window (background-size: contain → fits and centres on any screen); `make <name>-qt` keeps the
  Qt player.
- Own uv venv per app; never let it join a root uv workspace (`uv init` silently adds one — revert).
- `setuptools<81` (manimgl 1.7.2 imports pkg_resources; the warning is harmless).
- Needs `dvisvgm` (brew). Installing it once broke ffmpeg via x265 → `brew upgrade ffmpeg`.
- Plain `manimgl file.py Scene` opens a window and hangs in automation — always go through
  `render.py` / `manim-slides render --GL`.
- Parallel renders need a per-process TMPDIR (Text SVG temp files collide) — render.py does this.
- Scripts that import the app (join_check.py) must run in the app's venv: `uv run --project <app> python …`.

## Browser page plays the wrong lesson (stale clips)
`manim-slides convert` copies clips to `slides/lectures_assets/s<scene#>_<hash>.mp4` and skips names that already exist. The hash repeats across scenes (every scene's first clip shares one), so after you add/reorder lessons an old clip with the same name plays in the new slot (e.g. lesson 3's title shows where lesson 2 should be). `write_html` in render.py deletes `lectures_assets/` before converting — keep that line.

## Unicode superscripts look broken in Text (2⁻¹²⁶ reads "2-12⁶")
In Helvetica Neue, ¹²³ are Latin-1 glyphs (a different design from ⁴–⁹, which fall back to another font) and ⁻ is a tiny hyphen. `MarkupText` is broken in ManimGL 1.7.2 (missing `validate_markup_string`). Fix used in float-convert-manim/style.py `sup_text()`: render the line with plain digits and a real "−", then scale each exponent run to 0.62 and raise it (glyph i ↔ i-th non-space char). Route `T()`/`num()` through it.

## Tex: no `\left…\right`, no `\;` right before `\text{}`
ManimGL 1.7.2's `Tex` re-splits the string to isolate substrings: `\left( x \right)` fails with
"Missing delimiter", and `a \;\text{of}` fails with "Argument of \text@ has an extra }".
Write plain `( … )`, and use `\quad\text{of}`, `\ \text{…}` or `\mathrm{block\ scale}` instead.
