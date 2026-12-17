#!/usr/bin/env python3
"""
Transparency Prep
=================

Batch tone-curve compensation for images destined for transparency film masks.

The litho process does not respond evenly across the tonal range, so the file
is pre-distorted to compensate.  Two curves are on offer:

    linearize   out = S-inverse(in)     the measured process, undone
    gamma       out = in ** gamma       a manual dial

Linearize is the default.  It inverts the response actually measured off
wafers (see plot_reflectance.py and msmts/): the wafer comes out darker than
asked for through the midtones, so the file is lightened by the amount the
process will take back. The full measured inverse maps 50% to 64% and
80% to 75%.

Gamma is the older manual control.  At 2.0 it gives 50% -> 25%, 80% -> 64% -
note this pushes midtones the opposite way from the measurement.

Optional tone centering moves the median of each image's opaque midrange
pixels to the measured response midpoint before printing with Linearize.

Both curves are anchored at both ends, so pure black and pure white are fixed
points. By default, Linearize keeps near-black areas dark, blends into the
correction through the darkest 30% of source tones, and reduces midtone lift.

Transparent areas always print clear.

Run with no arguments for the window.  Run with --folder for the command line.
Each run writes to its own new subfolder; nothing is ever overwritten.

Requires: Pillow      (pip install Pillow)
Optional: numpy       (adds 16-bit support and smoother gradients)
"""

import argparse
import math
import json
import os
import queue
import sys
import threading
import zlib
from functools import lru_cache
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is not installed.  Run:  pip install Pillow")

try:
    import numpy as np
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


APP_NAME = "Transparency Prep"
CONFIG_PATH = Path.home() / ".transparency_prep.json"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PREVIEW_PX = 340
# The histogram is sampled from a bigger decode than the on-screen picture.
# At 340 px a bin holds only ~340 pixels, so counting noise alone puts a 5%
# ripple on the trace and dither looks far worse than it is in the real file.
HIST_PX = 1000

DEFAULTS = {
    "folder": "",
    "advanced": False,
    "exposures": {},
    "curve": "linearize",
    "protect_shadows": True,
    "gamma": 2.0,
    "grayscale": False,
    "invert": False,
    "subfolder": "print-ready",
    "fmt": "PNG",
    "sheet": True,
    "page": "Letter",
    "sheet_dpi": "1200",
    "sheet_fmt": "PDF",
    "sheet_names": True,
    "test_pattern": False,
    "dither": True,
    "depth": 8,
    "mirror": True,
}

# Panel colors set explicitly, so the app reads the same under light or dark
# system themes rather than inheriting a foreground that vanishes.
PANEL_BG = "#1b1f23"
PANEL_FG = "#e6e9ec"
PLOT_BG = "#202020"
ACCENT = "#f0a830"
MUTED = "#8b959e"


# ----------------------------------------------------------------------------
# Curve
# ----------------------------------------------------------------------------

# Measured process response, fitted in plot_reflectance.py from the wedge in
# msmts/.  Normalized wafer reflectance against fraction white u follows
#
#     S(u) = u**a / (u**a + c * (1-u)**a)
#
# with a = 2.93, c = 5.70 over 550-700 nm: RMS residual 0.040 across 11 steps,
# against 0.019 repeatability.  S(0) = 0 and S(1) = 1 for any a and c, so the
# inverse is anchored too.  a is the steepness, c places the half-way point -
# here at 64% white rather than 50%, which is why midtones need lightening.
MEASURED_FIT = (2.931, 5.699)


def fit_params(settings):
    """The (a, c) in force - the measured pair unless overridden."""
    a, c = MEASURED_FIT
    return (float(settings.get("fit_a") or a), float(settings.get("fit_c") or c))


def curve_mode(settings):
    """'linearize' or 'gamma', falling back to the default on anything else."""
    mode = str(settings.get("curve") or DEFAULTS["curve"]).lower()
    return mode if mode in ("linearize", "gamma") else DEFAULTS["curve"]


def inverse_response(y, a, c):
    """Fraction white to print for a wanted normalized output y.  Inverts S."""
    if y <= 0.0:
        return 0.0
    if y >= 1.0:
        return 1.0
    r = (c * y / (1.0 - y)) ** (1.0 / a)
    return r / (1.0 + r)


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def protected_tone(source, corrected):
    """Ease out of near-black and reduce the lift through the middle."""
    # Take up to 4.5 percentage points off the corrected tone. The reduction
    # fades out at black and white, and the mapping remains monotone.
    corrected -= 0.18 * corrected * (1.0 - corrected)
    dark = source * smoothstep(source / 0.10)
    weight = smoothstep((source - 0.03) / (0.30 - 0.03))
    return min(corrected, dark + weight * (corrected - dark))


@lru_cache(maxsize=32)
def linearize_lut(a, c, invert=False, levels=256, pivot=None, protect_shadows=True):
    """Lookup table for the measured response, undone.

    Where the gamma curve is a guess at the process, this is the process read
    back off the wafer and turned round: ask for 50% and the wafer returns 20%,
    so print 64% instead and the wafer returns the 50% that was asked for.

    Near black, the measured inverse lifts even the lowest nonzero codes
    substantially. Shadow protection trades some modeled shadow separation
    for darker print settings in this part of the range.
    """
    top = levels - 1
    if pivot is not None and invert:
        pivot = 1.0 - pivot
    lut = []
    for v in range(levels):
        x = v / top
        if invert:
            x = 1.0 - x
        source = x
        if pivot is not None:
            # Shift the odds so pivot maps to 0.5 and both ends stay fixed.
            x = x * (1.0 - pivot) / (x * (1.0 - pivot) + (1.0 - x) * pivot)
        corrected = inverse_response(x, a, c)
        if protect_shadows:
            corrected = protected_tone(source, corrected)
        lut.append(int(round(corrected * top)))
    return tuple(lut)


@lru_cache(maxsize=32)
def curve_lut(gamma, invert=False, levels=256):
    """Lookup table for out = in ** gamma, anchored at both ends."""
    top = levels - 1
    lut = []
    for v in range(levels):
        x = v / top
        if invert:
            x = 1.0 - x
        lut.append(int(round(min(1.0, max(0.0, x ** gamma)) * top)))
    return tuple(lut)


@lru_cache(maxsize=8)
def points_lut(points, invert=False, levels=256):
    """Monotone cubic through explicit control points, for measured curves.

    Fritsch-Carlson limiting keeps the spline from folding back on itself no
    matter what points are handed to it.  Reachable from the command line via
    --points; the window uses the gamma slider instead.
    """
    seen = {}
    for x, y in points:
        seen[round(max(0.0, min(100.0, float(x))), 4)] = max(0.0, min(100.0, float(y)))
    seen.setdefault(0.0, 0.0)
    seen.setdefault(100.0, 100.0)
    pts = sorted(seen.items())
    xs = [p[0] / 100.0 for p in pts]
    ys = [p[1] / 100.0 for p in pts]

    n = len(xs)
    d = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(n - 1)]
    m = [0.0] * n
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        m[i] = 0.0 if d[i - 1] * d[i] <= 0 else (d[i - 1] + d[i]) / 2.0
    for i in range(n - 1):
        if d[i] == 0:
            m[i] = m[i + 1] = 0.0
        else:
            a, b = m[i] / d[i], m[i + 1] / d[i]
            s = a * a + b * b
            if s > 9.0:
                t = 3.0 / s ** 0.5
                m[i], m[i + 1] = t * a * d[i], t * b * d[i]

    top = levels - 1
    lut = []
    for v in range(levels):
        x = v / top
        if invert:
            x = 1.0 - x
        i = 0
        while i < len(xs) - 2 and x > xs[i + 1]:
            i += 1
        h = xs[i + 1] - xs[i]
        t = (x - xs[i]) / h
        t2, t3 = t * t, t * t * t
        y = ((2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * m[i]
             + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * m[i + 1])
        lut.append(int(round(min(1.0, max(0.0, y)) * top)))
    return tuple(lut)


def make_lut(settings, invert=False, levels=256):
    pts = settings.get("points")
    if pts:
        return points_lut(tuple(tuple(p) for p in pts), invert, levels)
    if curve_mode(settings) == "gamma":
        return curve_lut(float(settings.get("gamma", 2.0)), invert, levels)
    pivot = settings.get("tone_pivot") if tone_center_enabled(settings) else None
    return linearize_lut(*fit_params(settings), invert, levels, pivot,
                         settings.get("protect_shadows", DEFAULTS["protect_shadows"]))


def tone_center_enabled(settings):
    return bool(settings.get("center_tones") and curve_mode(settings) == "linearize"
                and not settings.get("points"))


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------

def split_alpha(img):
    """Return (color image, alpha or None) without compositing yet."""
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info)
    if not has_alpha:
        return img, None
    rgba = img.convert("RGBA")
    return rgba.convert("RGB"), rgba.getchannel("A")


def flatten(img):
    """Composite any transparency onto white."""
    img, alpha = split_alpha(img)
    if alpha is None:
        return img
    return Image.composite(img, Image.new(img.mode, img.size, (255, 255, 255)), alpha)


@lru_cache(maxsize=32)
def exposure_lut(stops, levels):
    """Multiply linear-light values by 2**stops and return sRGB codes."""
    gain = 2.0 ** stops
    top = levels - 1
    lut = []
    for code in range(levels):
        x = code / top
        light = x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
        light = min(1.0, light * gain)
        x = 12.92 * light if light <= 0.0031308 else 1.055 * light ** (1 / 2.4) - 0.055
        lut.append(round(x * top))
    return tuple(lut)


def apply_exposure(img, stops):
    if not stops:
        return img
    if HAVE_NUMPY and img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        values = np.asarray(img, dtype=np.float64)
        levels = 65536 if img.mode.startswith("I;16") or values.max() > 255 else 256
        codes = np.rint(np.clip(values, 0, levels - 1)).astype(np.int32)
        lut = np.asarray(exposure_lut(stops, levels),
                         dtype=np.uint16 if levels == 65536 else np.uint8)
        return Image.fromarray(lut[codes])
    color, alpha = split_alpha(img)
    if color.mode not in ("L", "RGB"):
        color = color.convert("RGB")
    adjusted = color.point(list(exposure_lut(stops, 256)) * len(color.getbands()))
    if alpha is not None:
        adjusted.putalpha(alpha)
    return adjusted


def deep_gray_codes(img):
    values = np.asarray(img, dtype=np.float64)
    peak = 65535.0 if img.mode.startswith("I;16") or values.max() > 255 else 255.0
    return np.rint(np.clip(values / peak, 0, 1) * 255).astype(np.uint8)


def tone_pivot(img):
    """Median grayscale in the 5–95% band, with clear and solid areas excluded."""
    color, alpha = split_alpha(img)
    if HAVE_NUMPY and color.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        codes = deep_gray_codes(color)
        histogram = np.bincount(codes.ravel(), minlength=256)
    else:
        mask = alpha.point([0] * 128 + [255] * 128) if alpha is not None else None
        histogram = color.convert("L").histogram(mask=mask)
    lower, upper = 13, 242
    count = sum(histogram[lower:upper + 1])
    if not count or count < 0.05 * sum(histogram):
        return None
    first, second = (count - 1) // 2, count // 2
    cumulative = 0
    for code in range(lower, upper + 1):
        cumulative += histogram[code]
        if first < cumulative:
            if second < cumulative:
                return code / 255.0
            next_code = next(i for i in range(code + 1, upper + 1) if histogram[i])
            return (code + next_code) / 510.0


def _float_curve(x, settings, invert=False):
    """Evaluate the transfer curve in floating point, x in 0..1."""
    lut = np.asarray(make_lut(settings, invert, 65536), dtype=np.float64) / 65535.0
    idx = np.clip(np.rint(x * 65535.0), 0, 65535).astype(np.int32)
    return lut[idx]


def _quantise(a, levels, dither, rng):
    """Round to `levels` codes, optionally with triangular dither.

    An 8-bit curve whose slope exceeds 1 has to skip output codes: that is the
    comb in the histogram, and no amount of smoothing the curve can remove it.
    Dither of +/-1 LSB decorrelates the rounding error so the skipped codes get
    filled, trading the comb for noise well under one level.

    Values sitting exactly on a rail are pinned rather than dithered, or black
    artwork would pick up stray 1s and clear film stray 254s - visible speckle
    on a mask, and no gain, since neither rail can be part of a gradient.
    """
    top = levels - 1
    v = a * top
    if dither and rng is not None:
        noise = rng.random(v.shape) - rng.random(v.shape)
        interior = (a > 0.0) & (a < 1.0)
        v = v + noise * interior
    return np.clip(np.rint(v), 0, top)


def remap(img, settings, invert=False, grayscale=False, depth=8, dither=False,
          seed=None):
    """Apply the transfer curve.  Transparent areas always come out clear.

    depth is 8 or 16; dither applies only at 8-bit.  Both need numpy, and
    without it the plain 8-bit lookup is used.  16-bit output is grayscale,
    since that is the only 16-bit mode Pillow can store and masks are
    monochrome anyway.
    """
    if tone_center_enabled(settings):
        if "tone_pivot" not in settings:
            settings = dict(settings, tone_pivot=tone_pivot(img))
        if img.mode == "CMYK":
            img = img.convert("RGB")
    img, alpha = split_alpha(img)
    deep = img.mode in ("I;16", "I;16B", "I;16L", "I", "F")
    if not deep and img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    if tone_center_enabled(settings) and not deep and (grayscale or depth == 16):
        img = img.convert("L")

    if HAVE_NUMPY and (deep or depth == 16 or dither):
        arr = np.asarray(img).astype(np.float64)
        peak = 65535.0 if deep and (img.mode.startswith("I;16") or arr.max() > 255) else 255.0
        src = np.clip(arr / peak, 0.0, 1.0)
        out = _float_curve(src, settings, invert)
        if out.ndim == 3 and (grayscale or depth == 16):
            out = out @ np.array([0.299, 0.587, 0.114])
        if alpha is not None:
            # Composite before quantising: partial alpha blends in full
            # precision, and fully transparent pixels land exactly on the rail
            # so they are pinned rather than dithered.
            a = np.asarray(alpha).astype(np.float64) / 255.0
            if out.ndim == 3:
                a = a[..., None]
            out = out * a + (0.0 if invert else 1.0) * (1.0 - a)
        levels = 65536 if depth == 16 else 256
        use_dither = bool(dither) and depth == 8
        rng = np.random.default_rng(seed) if use_dither else None
        q = _quantise(out, levels, use_dither, rng)
        return Image.fromarray(q.astype(np.uint16) if depth == 16
                               else q.astype(np.uint8))

    if deep:
        img = img.convert("L")  # no numpy: drop to 8-bit rather than fail

    if grayscale and img.mode != "L":
        img = img.convert("L")
    elif img.mode not in ("L", "RGB"):
        img = img.convert("RGB")

    out = img.point(list(make_lut(settings, invert)) * len(img.getbands()))

    if alpha is not None:
        # Fully transparent pixels sit at 100%; partial alpha blends smoothly
        # into it, so antialiased edges stay clean.
        clear = 0 if invert else 255
        backing = Image.new(out.mode, out.size,
                            clear if out.mode == "L" else (clear, clear, clear))
        out = Image.composite(out, backing, alpha)
    return out


def mirror_lr(img):
    """Left-right mirror.

    The film is laid toner-side down against the wafer, which reverses it, so
    the file has to be reversed first for the exposure to come out the right
    way round.  Applied only at the point of writing a file, so everything
    upstream stays in reading order.
    """
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def find_images(folder):
    """Images sitting directly in the folder.  Subfolders are left alone."""
    return [p for p in sorted(Path(folder).iterdir())
            if p.is_file() and p.suffix.lower() in EXTENSIONS]


# ----------------------------------------------------------------------------
# Print sheet
# ----------------------------------------------------------------------------

PAGES = {"Letter": (8.5, 11.0), "A4": (8.27, 11.69)}
TILE_IN = 3.0          # the mask square itself
GUTTER_IN = 0.30       # strip left of and below the square, holding the guides
TICK_OFF_IN = 0.045    # crop marks start this far outside the corner
TICK_LEN_IN = 0.13     # ... and run this long
OVERHANG_IN = TICK_OFF_IN + TICK_LEN_IN   # so ink reaches this far past a corner
MARGIN_IN = 0.35       # true ink margin, crop marks included.  Laser printers
                       # cannot image the outer ~0.25", so do not go below this
GAP_MIN_IN = 0.35      # never crowd the squares closer than this
GAP_MAX_IN = 1.00      # past this the separation stops buying anything
COLS = ROWS = 2        # 2 x 2 to a page
MAX_PAGE_BYTES = 700_000_000   # keep one page raster inside sane memory

# Canon imageRUNNER ADVANCE DX C5860i: writing resolution 1200 x 1200 dpi,
# 256 tones, transparency feedable from either cassette or the MP tray.
# Copy margins are 4.0 mm top and 2.5 mm elsewhere, so MARGIN_IN clears them.
ENGINE_DPI = 1200


def sheet_layout(page, dpi, margin=MARGIN_IN, gap=None):
    """Work out the grid geometry in pixels.

    The exterior margin is held at a small fixed value and whatever room is
    left over goes between the squares, rather than being centred away into
    the page edges.  The crop marks overhang each corner, so that overhang is
    reserved too and margin means the real distance from ink to paper edge.
    Pass gap to override.
    """
    px = lambda inches: int(round(inches * dpi))
    pw_in, ph_in = PAGES[page]
    cell_in = GUTTER_IN + TILE_IN
    keep_out = margin + OVERHANG_IN

    if gap is None:
        room_x = (pw_in - 2 * keep_out - COLS * cell_in) / max(1, COLS - 1)
        room_y = (ph_in - 2 * keep_out - ROWS * cell_in) / max(1, ROWS - 1)
        gap = max(GAP_MIN_IN, min(GAP_MAX_IN, min(room_x, room_y)))

    cell_w = cell_h = px(cell_in)
    gap_px = px(gap)
    block_w = COLS * cell_w + (COLS - 1) * gap_px
    block_h = ROWS * cell_h + (ROWS - 1) * gap_px
    page_w, page_h = px(pw_in), px(ph_in)
    left = max(0, (page_w - block_w) // 2)
    top = max(0, (page_h - block_h) // 2)
    # The gutter sits on the left of each square, so a cell's right edge is the
    # square's right edge; rightmost and topmost ink is a corner plus overhang.
    ink_x = (page_w - (left + block_w)) / dpi - OVERHANG_IN
    ink_y = top / dpi - OVERHANG_IN
    return {
        "page_w": page_w, "page_h": page_h,
        "left": left, "top": top,
        "cell_w": cell_w, "cell_h": cell_h, "gap": gap_px,
        "gap_in": gap,
        "clear_in": gap + GUTTER_IN,   # actual square-to-square clearance
        "tile": px(TILE_IN), "gutter": px(GUTTER_IN),
        "margin_x_in": ink_x, "margin_y_in": ink_y,
    }

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
]


def _load_font(px):
    from PIL import ImageFont
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, px)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def _text_tile(text, target_h, rotate=0):
    """Black text on white, scaled to an exact height.

    Rendered then resized rather than trusting the font size, so it comes out
    the same height even when the only font available is a bitmap fallback.
    """
    from PIL import ImageDraw
    font = _load_font(max(8, int(target_h)))
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    box = probe.textbbox((0, 0), text, font=font)
    w, h = max(1, box[2] - box[0]), max(1, box[3] - box[1])
    tile = Image.new("L", (w + 2, h + 2), 255)
    ImageDraw.Draw(tile).text((1 - box[0], 1 - box[1]), text, font=font, fill=0)
    scale = target_h / tile.height
    tile = tile.resize((max(1, round(tile.width * scale)),
                        max(1, round(tile.height * scale))), Image.LANCZOS)
    return tile.rotate(rotate, expand=True) if rotate else tile


def pad_square(img, clear=255):
    """Grow the short side to match the long one.  New pixels are clear."""
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    if img.mode == "I;16":
        fill = clear * 257
    elif img.mode == "L":
        fill = clear
    else:
        fill = (clear,) * len(img.getbands())
    square = Image.new(img.mode, (side, side), fill)
    square.paste(img, ((side - w) // 2, (side - h) // 2))
    return square


def sheet_dpi_for(tiles, requested, page, test_pattern=False):
    """Pick a resolution that neither upsamples the art nor exhausts memory.

    With a test pattern in the run the floor is the engine's native resolution:
    the line-pair blocks are drawn in whole printer pixels, so rendering them
    at 300 dpi would put the finest block at 85um instead of 21um and throw
    away the part of the range worth measuring.
    """
    if requested == "Auto":
        native = max((max(t.size) for _, t in tiles), default=1800)
        dpi = min(1200, max(300, int(round(native / TILE_IN / 100.0) * 100)))
        if test_pattern:
            dpi = max(dpi, ENGINE_DPI)
    else:
        dpi = int(requested)
    # Budget in bytes, not pixels: a grayscale page costs a third of a colour
    # one, and masks are usually grayscale.
    channels = 1 if all(t.mode == "L" for _, t in tiles) else 3
    pw, ph = PAGES[page]
    while dpi > 150 and (pw * dpi) * (ph * dpi) * channels > MAX_PAGE_BYTES:
        dpi -= 50
    return dpi


def sheet_memory_note(tiles, page, dpi):
    """Rough total for all pages held at once, since PDF saving needs them."""
    channels = 1 if all(t.mode == "L" for _, t in tiles) else 3
    pw, ph = PAGES[page]
    pages = -(-len(tiles) // (COLS * ROWS))
    total = (pw * dpi) * (ph * dpi) * channels * pages
    if total > 1_200_000_000:
        return (f"the sheet needs roughly {total / 1e9:.1f} GB while it is being "
                f"assembled; drop the resolution if it struggles")
    return None


# Reference tiles are read on the toner side while setting the job up, so they
# are never mirrored - the same reasoning as the orientation guides.
NO_MIRROR_TILES = {"print-settings.png"}


def build_sheets(tiles, page="Letter", dpi=600, invert=False, show_names=True,
                 margin=MARGIN_IN, gap=None, mirrored=False):
    """Lay square tiles 2x2 on pages, with orientation guides and crop marks.

    tiles is a list of (name, square image).  Returns a list of page images.

    With mirrored, each artwork tile is flipped left to right for toner-side
    down contact. Tile positions stay fixed, and the settings card, guides,
    and filenames remain readable from the toner side.
    """
    from PIL import ImageDraw

    clear = 0 if invert else 255
    ink = 255 - clear
    px = lambda inches: int(round(inches * dpi))

    L = sheet_layout(page, dpi, margin, gap)
    page_w, page_h = L["page_w"], L["page_h"]
    tile_px, gut_px, gap_px = L["tile"], L["gutter"], L["gap"]
    cell_w, cell_h = L["cell_w"], L["cell_h"]
    left, top = L["left"], L["top"]

    guide_h = px(0.105)
    name_h = px(0.075)
    tick_len, tick_off = px(TICK_LEN_IN), px(TICK_OFF_IN)

    # The guide reads the same both ways round, so a rotated sheet is still
    # unambiguous.  Rendered once and reused on every tile.
    guide_flat = _text_tile("THIS SIDE UP", guide_h)
    guide_up = _text_tile("THIS SIDE UP", guide_h, rotate=90)
    if invert:
        from PIL import ImageOps
        guide_flat, guide_up = ImageOps.invert(guide_flat), ImageOps.invert(guide_up)

    mode = "L" if all(t.mode == "L" for _, t in tiles) else "RGB"
    per_page = COLS * ROWS
    pages = []

    for start in range(0, len(tiles), per_page):
        chunk = tiles[start:start + per_page]
        page_img = Image.new(mode, (page_w, page_h),
                             clear if mode == "L" else (clear,) * 3)
        draw = ImageDraw.Draw(page_img)

        for i, (name, tile) in enumerate(chunk):
            r, c = divmod(i, COLS)
            cx = left + c * (cell_w + gap_px)
            cy = top + r * (cell_h + gap_px)
            sx, sy = cx + gut_px, cy                     # square's top-left
            sr, sb = sx + tile_px, sy + tile_px          # right and bottom

            art = tile.convert(mode) if tile.mode != mode else tile
            if art.size != (tile_px, tile_px):
                art = art.resize((tile_px, tile_px), Image.LANCZOS)
            if mirrored and name not in NO_MIRROR_TILES:
                art = mirror_lr(art)
            page_img.paste(art, (sx, sy))

            for x, y, dx, dy in ((sx, sy, -1, -1), (sr, sy, 1, -1),
                                 (sx, sb, -1, 1), (sr, sb, 1, 1)):
                draw.line([(x + dx * tick_off, y), (x + dx * (tick_off + tick_len), y)],
                          fill=ink, width=max(1, px(0.004)))
                draw.line([(x, y + dy * tick_off), (x, y + dy * (tick_off + tick_len))],
                          fill=ink, width=max(1, px(0.004)))

            gf = guide_flat.convert(mode) if mode != "L" else guide_flat
            gu = guide_up.convert(mode) if mode != "L" else guide_up
            page_img.paste(gf, (sx, sb + (gut_px - gf.height) // 2))
            page_img.paste(gu, (sx - gut_px + (gut_px - gu.width) // 2,
                                sb - gu.height))

            if show_names:
                label = name if len(name) <= 34 else name[:31] + "\u2026"
                nt = _text_tile(label, name_h)
                if invert:
                    from PIL import ImageOps
                    nt = ImageOps.invert(nt)
                nt = nt.convert(mode) if mode != "L" else nt
                page_img.paste(nt, (sr - nt.width, sb + (gut_px - nt.height) // 2))

        if mirrored:
            # Guides, filenames and this banner are deliberately NOT mirrored.
            # Reading them the right way round is what tells you the toner side
            # is facing you; once the film is turned over they read reversed,
            # which is the confirmation that it is emulsion-down on the wafer.
            band = _text_tile("ARTWORK MIRRORED \u00b7 GUIDES READ NORMALLY ON "
                              "THE TONER SIDE", px(0.070))
            limit = page_w - 2 * px(0.4)
            if band.width > limit:
                k = limit / band.width
                band = band.resize((int(band.width * k), int(band.height * k)),
                                   Image.LANCZOS)
            if mode != "L":
                band = band.convert(mode)
            page_img.paste(band, (int(page_w / 2 - band.width / 2),
                                  int(page_h - px(0.30))))
        pages.append(page_img)
    return pages


def save_sheets(pages, out_dir, dpi, fmt="PDF"):
    """Write the pages out.  Returns the paths written."""
    if not pages:
        return []
    if fmt == "PDF":
        path = Path(out_dir) / "print-sheet.pdf"
        pages[0].save(path, "PDF", resolution=float(dpi), save_all=True,
                      append_images=pages[1:])
        return [path]
    written = []
    for i, page in enumerate(pages, 1):
        path = Path(out_dir) / (f"print-sheet-{i}.png" if len(pages) > 1
                                else "print-sheet.png")
        page.save(path, dpi=(dpi, dpi))
        written.append(path)
    return written


# ----------------------------------------------------------------------------
# Exposure test pattern
# ----------------------------------------------------------------------------

# The wedge is what gets measured, so it is sized for a reflectance probe
# rather than for how many steps will fit: 11 patches on two rows of six leave
# each one about 9 x 13 mm, where 21 patches on three rows of seven left 8 x 9.
# Ten percent between steps is coarser than the process can resolve at either
# end anyway - see msmts/.
WEDGE_STEPS = 11               # 0, 10, 20 ... 100 percent ink
WEDGE_COLS = 6                 # 6 then 5; a short second row beats small patches
WEDGE_STEP = 100 // (WEDGE_STEPS - 1)
HATCH_PX = (1, 2, 3, 4, 6, 8, 12, 16)   # line widths, in printer pixels
WAFER_INSET_IN = 0.05          # keep ink this far inside the wafer edge


def _circle_span(size_px, y0, y1, inset_px):
    """Widest centred horizontal span that stays inside the wafer circle.

    A band spanning y0..y1 is limited by whichever of its two edges sits
    further from the centre, so the whole band clears the curve.
    """
    c = size_px / 2.0
    r = c - inset_px
    d = max(abs(y0 - c), abs(y1 - c))
    if d >= r:
        return c, 0.0
    half = math.sqrt(r * r - d * d)
    return c - half, 2.0 * half


def _draw_wafer_edge(draw, size_px, dpi, ink=0):
    """The 3-inch wafer boundary, for centring the film on the wafer."""
    w = max(1, int(round(0.0035 * dpi)))
    draw.ellipse([w, w, size_px - 1 - w, size_px - 1 - w], outline=ink, width=w)


def make_test_pattern(size_px, dpi, lut=None, curve_desc=None):
    """A 3-inch exposure target: a linear step wedge plus line-pair blocks.

    Everything sits inside the inscribed circle, because the film is exposed
    against a 3-inch wafer and the square's corners fall off the edge.  Each
    band is sized to the chord available at its own depth, so the block
    narrows towards the top and bottom.

    Built at exactly the final pixel size so nothing is ever resampled - the
    fine hatching only means anything if one printer pixel stays one printer
    pixel all the way to the paper.
    """
    from PIL import ImageDraw

    im = Image.new("L", (size_px, size_px), 255)
    d = ImageDraw.Draw(im)
    px = lambda inches: max(1, int(round(inches * dpi)))
    inset = px(WAFER_INSET_IN)
    _draw_wafer_edge(d, size_px, dpi)

    state = "UNCOMPENSATED" if lut is None else "COMPENSATED"
    tag = state.lower()
    desc = curve_desc or ("gamma 1.00, no curve" if lut is None else "curve applied")

    def span(y0, h):
        return _circle_span(size_px, y0, y0 + h, inset)

    def text(s, height_in, y0, frac=0.5, align="center"):
        """frac positions inside the chord: 0 left, 0.5 centre, 1 right."""
        tile = _text_tile(s, px(height_in))
        x0, w = span(y0, tile.height)
        if tile.width > w and w > 0:
            k = w / tile.width
            tile = tile.resize((max(1, int(tile.width * k)),
                                max(1, int(tile.height * k))), Image.LANCZOS)
        x = x0 + frac * w
        if align == "center":
            x -= tile.width / 2
        elif align == "right":
            x -= tile.width
        im.paste(tile, (int(max(0, min(size_px - tile.width, x))), int(y0)))
        return tile.height

    # Height of everything, so the stack can be centred and get the widest chords.
    wedge_rows = -(-WEDGE_STEPS // WEDGE_COLS)
    ph, plab = px(0.52), px(0.052)
    bh, blab = px(0.20), px(0.050)
    rh = px(0.18)
    total = (px(0.100) + px(0.020) + px(0.068) + px(0.030)
             + px(0.058) + px(0.014) + wedge_rows * (ph + px(0.010) + plab + px(0.010))
             + px(0.020) + px(0.056) + px(0.012) + 2 * (bh + px(0.010) + blab + px(0.010))
             + px(0.020) + px(0.056) + px(0.012) + rh + px(0.012) + px(0.054)
             + px(0.018) + px(0.050))
    y = (size_px - total) // 2

    y += text("EXPOSURE TEST", 0.100, y) + px(0.020)
    y += text(f"{state} \u00b7 {desc}", 0.068, y) + px(0.030)

    # ---- step wedge --------------------------------------------------------
    y += text(f"STEP WEDGE \u00b7 % ink, linear, {tag}", 0.058, y) + px(0.014)
    block_h = wedge_rows * (ph + px(0.010) + plab + px(0.010))
    wx, ww = span(y, block_h)          # one width for every row, so patches match
    pw = int(ww) // WEDGE_COLS
    wx = int(size_px / 2 - pw * WEDGE_COLS / 2)
    for r in range(wedge_rows):
        for c in range(WEDGE_COLS):
            i = r * WEDGE_COLS + c
            if i >= WEDGE_STEPS:
                break
            v = int(round(255 * (1 - i * WEDGE_STEP / 100.0)))
            d.rectangle([wx + c * pw, y, wx + (c + 1) * pw - 1, y + ph - 1],
                        fill=lut[v] if lut is not None else v)
        y += ph + px(0.010)
        for c in range(WEDGE_COLS):
            i = r * WEDGE_COLS + c
            if i >= WEDGE_STEPS:
                break
            tile = _text_tile(f"{i * WEDGE_STEP}", plab)
            im.paste(tile, (int(wx + c * pw + pw / 2 - tile.width / 2), int(y)))
        y += plab + px(0.010)

    # ---- line pairs --------------------------------------------------------
    y += px(0.020)
    y += text("LINE PAIRS \u00b7 \u00b5m \u00b7 rows vertical then horizontal",
              0.056, y) + px(0.012)
    hblock = 2 * (bh + px(0.010) + blab + px(0.010))
    hx, hw = span(y, hblock)
    n = len(HATCH_PX)
    bw = int(hw) // n
    hx = int(size_px / 2 - bw * n / 2)
    inner = bw - px(0.016)
    for orient in ("V", "H"):
        for i, w in enumerate(HATCH_PX):
            bx = hx + i * bw
            span_px = inner if orient == "V" else bh
            for k in range(0, span_px, 2 * w):
                if orient == "V":
                    d.rectangle([bx + k, y, min(bx + k + w - 1, bx + inner - 1),
                                 y + bh - 1], fill=0)
                else:
                    d.rectangle([bx, y + k, bx + inner - 1,
                                 min(y + k + w - 1, y + bh - 1)], fill=0)
        y += bh + px(0.010)
        for i, w in enumerate(HATCH_PX):
            tile = _text_tile(f"{w / dpi * 25400:.0f}", blab)
            im.paste(tile, (int(hx + i * bw + inner / 2 - tile.width / 2), int(y)))
        y += blab + px(0.010)

    # ---- continuous ramp ---------------------------------------------------
    # The discrete patches say what each level does; the smooth ramp shows
    # where gradation collapses into a flat band, which steps can hide.
    y += px(0.020)
    y += text(f"CONTINUOUS RAMP \u00b7 {tag}", 0.056, y) + px(0.012)
    rx, rw = span(y, rh)
    rx, rw = int(rx), int(rw)
    for i in range(rw):
        v = int(round(255 * (1 - i / max(1, rw - 1))))
        d.rectangle([rx + i, y, rx + i, y + rh - 1],
                    fill=lut[v] if lut is not None else v)
    y += rh + px(0.012)
    for frac, lab in ((0.0, "0"), (0.25, "25"), (0.5, "50"), (0.75, "75"),
                      (1.0, "100")):
        tile = _text_tile(lab, px(0.054))
        im.paste(tile, (int(min(max(rx, rx + frac * rw - tile.width / 2),
                                rx + rw - tile.width)), int(y)))
    y += px(0.054) + px(0.018)

    text(f"{dpi} dpi \u00b7 3\u2033 wafer \u00b7 "
         f"{HATCH_PX[0] / dpi * 25400:.0f}\u2013"
         f"{HATCH_PX[-1] / dpi * 25400:.0f}\u00b5m \u00b7 {tag}", 0.050, y)
    return im


def curve_label(settings):
    """Short human description of the curve in force."""
    if settings.get("points"):
        return "curve from points"
    if curve_mode(settings) == "gamma":
        return f"gamma {float(settings.get('gamma', 2.0)):.2f}"
    a, c = fit_params(settings)
    return f"linearized · a {a:.2f}, c {c:.2f}"


def make_combined_pattern(size_px, dpi, settings):
    """Both curves on one 3-inch wafer, mirrored about the centre line.

    The layout is symmetric outward from the middle: the two step wedges meet
    at the centre so patch n of one curve sits directly against patch n of the
    other, the continuous ramps sit outside them, and the line-pair blocks
    flank the whole stack.  A difference between the curves then shows up as a
    break in the symmetry, which the eye finds without measuring anything.

    The hatching is drawn on both flanks even though the curves cannot change
    it - anchored at both ends, neither curve touches pure black or pure white.
    Repeating it puts a resolution check at each end of the wafer instead, and
    keeps the two halves mirror images.  Everything stays inside the inscribed
    circle.
    """
    from PIL import ImageDraw

    im = Image.new("L", (size_px, size_px), 255)
    d = ImageDraw.Draw(im)
    px = lambda inches: max(1, int(round(inches * dpi)))
    inset = px(WAFER_INSET_IN)
    _draw_wafer_edge(d, size_px, dpi)
    cx = size_px / 2.0
    cy = size_px // 2

    def span(y0, h):
        return _circle_span(size_px, y0, y0 + h, inset)

    def text(s, y0, h):
        tile = _text_tile(s, h)
        _, w = span(y0, tile.height)
        if tile.width > w and w > 0:
            k = w / tile.width
            tile = tile.resize((max(1, int(tile.width * k)),
                                max(1, int(tile.height * k))), Image.LANCZOS)
        im.paste(tile, (int(cx - tile.width / 2), int(y0)))

    def wedge(y0, h, lut):
        """The 11 discrete patches.  Returns the geometry so labels can line up."""
        _, ww = span(y0, h)
        pw = int(ww) // WEDGE_STEPS
        x0 = int(cx - pw * WEDGE_STEPS / 2)
        for c in range(WEDGE_STEPS):
            v = int(round(255 * (1 - c * WEDGE_STEP / 100.0)))
            d.rectangle([x0 + c * pw, y0, x0 + (c + 1) * pw - 1, y0 + h - 1],
                        fill=lut[v] if lut is not None else v)
        return x0, pw

    def wedge_labels(y0, h, x0, pw):
        for c in range(WEDGE_STEPS):
            tile = _text_tile(f"{c * WEDGE_STEP}", h)
            im.paste(tile, (int(x0 + c * pw + pw / 2 - tile.width / 2), int(y0)))

    def ramp(y0, h, lut):
        x0, w = span(y0, h)
        x0, w = int(x0), int(w)
        for i in range(w):
            v = int(round(255 * (1 - i / max(1, w - 1))))
            d.rectangle([x0 + i, y0, x0 + i, y0 + h - 1],
                        fill=lut[v] if lut is not None else v)

    def hatch(y0, h, vertical):
        _, hw = span(y0, h)
        n = len(HATCH_PX)
        bw = int(hw) // n
        x0 = int(cx - bw * n / 2)
        inner = bw - px(0.016)
        for i, w in enumerate(HATCH_PX):
            bx = x0 + i * bw
            if vertical:
                for k in range(0, inner, 2 * w):
                    d.rectangle([bx + k, y0, min(bx + k + w - 1, bx + inner - 1),
                                 y0 + h - 1], fill=0)
            else:
                for k in range(0, h, 2 * w):
                    d.rectangle([bx, y0 + k, bx + inner - 1,
                                 min(y0 + k + w - 1, y0 + h - 1)], fill=0)
        return x0, bw, inner

    def hatch_labels(y0, h, x0, bw, inner):
        for i, w in enumerate(HATCH_PX):
            tile = _text_tile(f"{w / dpi * 25400:.0f}", h)
            im.paste(tile, (int(x0 + i * bw + inner / 2 - tile.width / 2), int(y0)))

    # ---- layout, measured outward from the centre line ---------------------
    # One list drives both halves, which is what keeps them mirror images.
    plan = (("wedge", px(0.34), px(0.010)),
            ("plab",  px(0.052), px(0.014)),
            ("head",  px(0.056), px(0.016)),
            ("ramp",  px(0.22), px(0.016)),
            ("blab",  px(0.050), px(0.008)),
            ("hatch", px(0.24), px(0.010)),
            ("hhead", px(0.050), 0))
    at = {}
    dist = px(0.012)                 # clearance from the centre line itself
    for kind, h, gap in plan:
        at[kind] = (dist, h)
        dist += h + gap
    core = dist

    def top(kind):
        off, h = at[kind]
        return int(cy - off - h), h

    def bottom(kind):
        off, h = at[kind]
        return int(cy + off), h

    # ---- the mirror axis ---------------------------------------------------
    rule = max(1, px(0.004))
    ax0, aw = _circle_span(size_px, cy - rule, cy + rule, inset)
    d.rectangle([int(ax0), cy - rule // 2, int(ax0 + aw) - 1,
                 cy - rule // 2 + rule - 1], fill=0)

    # ---- both halves -------------------------------------------------------
    lut_b = list(make_lut(settings))
    for place, lut, heading, vertical in (
            (top, None, "A · UNCOMPENSATED · gamma 1.00", True),
            (bottom, lut_b, f"B · COMPENSATED · {curve_label(settings)}",
             False)):
        y, h = place("wedge")
        wx, pw = wedge(y, h, lut)
        y, h = place("plab")
        wedge_labels(y, h, wx, pw)
        y, h = place("head")
        text(heading, y, h)
        y, h = place("ramp")
        ramp(y, h, lut)
        y, h = place("hatch")
        hx, bw, inner = hatch(y, h, vertical)
        y, h = place("blab")
        hatch_labels(y, h, hx, bw, inner)
        y, h = place("hhead")
        text("LINE PAIRS · µm · "
             + ("vertical" if vertical else "horizontal"), y, h)

    # ---- title and footer, outside the symmetric core ----------------------
    title_h, foot_h = px(0.085), px(0.048)
    text("EXPOSURE TEST · COMBINED",
         cy - core - px(0.050) - title_h, title_h)
    text(f"{dpi} dpi · 3″ wafer · A uncompensated, "
         f"B {curve_label(settings)}", cy + core + px(0.050), foot_h)
    return im


PRINTER_NOTES = [
    ("Media type", "Transparency"),
    ("Color mode", "Black and White (K only)"),
    ("Resolution", "1200 dpi"),
    ("Color adjustment", "None / off"),
    ("Toner save", "Off"),
    ("Scaling", "100%, do not fit to page"),
]


def make_settings_card(size_px, dpi):
    """A 3-inch card of the driver settings, printed with the sheet.

    These are the settings that silently ruin a mask rather than obviously
    failing, so they travel with the film instead of living in someone's head.
    """
    from PIL import ImageDraw

    im = Image.new("L", (size_px, size_px), 255)
    d = ImageDraw.Draw(im)
    px = lambda inches: max(1, int(round(inches * dpi)))
    inset = px(WAFER_INSET_IN)
    _draw_wafer_edge(d, size_px, dpi)

    rows = PRINTER_NOTES
    lh = px(0.105)
    total = px(0.10) + px(0.030) + px(0.058) + px(0.040) + len(rows) * lh \
        + px(0.040) + 3 * px(0.070)
    y = (size_px - total) // 2

    def line(s, h, yy, frac=0.5):
        tile = _text_tile(s, px(h))
        x0, w = _circle_span(size_px, yy, yy + tile.height, inset)
        if tile.width > w and w > 0:
            k = w / tile.width
            tile = tile.resize((max(1, int(tile.width * k)),
                                max(1, int(tile.height * k))), Image.LANCZOS)
        x = x0 + frac * w - (tile.width / 2 if frac == 0.5 else 0)
        im.paste(tile, (int(max(0, min(size_px - tile.width, x))), int(yy)))
        return tile.height

    y += line("PRINT SETTINGS", 0.10, y) + px(0.030)
    y += line("Canon iR-ADV DX C5860i", 0.058, y) + px(0.040)

    x0, w = _circle_span(size_px, y, y + len(rows) * lh, inset)
    for label, value in rows:
        lt = _text_tile(label, px(0.052))
        vt = _text_tile(value, px(0.052))
        im.paste(lt, (int(x0), int(y)))
        im.paste(vt, (int(x0 + w - vt.width), int(y)))
        y += lh
    y += px(0.030)

    for s in ("Colour mode matters most: composite black from",
              "four toners misregisters and blurs every edge.",
              "K only keeps the mask sharp."):
        y += line(s, 0.048, y) + px(0.020)
    return im


def test_pattern_tiles(size_px, dpi, settings):
    """One square carrying both curves, then each curve on its own square.

    The combined square is the one to expose first: a single wafer, a single
    exposure, and the two curves sit next to each other under identical
    conditions, which answers which curve to use.  The separate squares carry
    the same steps at roughly twice the area, so once a curve is chosen its
    patches are big enough to put a reflectance probe on.
    """
    return [
        ("test-pattern-combined.png",
         make_combined_pattern(size_px, dpi, settings)),
        ("test-pattern-uncompensated.png",
         make_test_pattern(size_px, dpi, None)),
        ("test-pattern-compensated.png",
         make_test_pattern(size_px, dpi, list(make_lut(settings)),
                           curve_label(settings))),
        ("print-settings.png", make_settings_card(size_px, dpi)),
    ]


def unique_dir(parent, name):
    """print-ready, then print-ready-2, print-ready-3 ... never an existing one."""
    parent = Path(parent)
    if not (parent / name).exists():
        return parent / name
    n = 2
    while (parent / f"{name}-{n}").exists():
        n += 1
    return parent / f"{name}-{n}"


def process_folder(settings, log=print, progress=None, stop=None):
    """Run the batch into a freshly created subfolder.  Returns (dir, written, skipped)."""
    folder = Path(settings["folder"])
    if not folder.is_dir():
        log("That folder does not exist.")
        return None, 0, 0

    files = find_images(folder)
    want_test = settings.get("test_pattern", False)
    if not files and not want_test:
        log("No images found in that folder.")
        return None, 0, 0

    out_dir = unique_dir(folder, settings["subfolder"])
    out_dir.mkdir(parents=True)

    mirrored = bool(settings.get("mirror", True))
    depth = 16 if int(settings.get("depth", 8)) == 16 else 8
    if depth == 16 and not HAVE_NUMPY:
        log("16-bit needs numpy; falling back to 8-bit.")
        depth = 8
    lut = make_lut(settings)

    log(f"{len(files)} image{'s' if len(files) != 1 else ''} found")
    log(f"{curve_label(settings)}  \u00b7  "
        + "  ".join(f"{x}\u2192{lut[round(x / 100 * 255)] / 255 * 100:.0f}"
                    for x in (25, 50, 80, 100))
        + ("  \u00b7  inverted" if settings.get("invert") else "")
        + (f"  \u00b7  16-bit" if depth == 16
           else ("  \u00b7  dithered" if settings.get("dither", True) else ""))
        + ("  \u00b7  mirrored" if mirrored else "  \u00b7  NOT mirrored"))
    centering_settings = dict(settings, center_tones=True)
    can_center = tone_center_enabled(centering_settings)
    selected_images = set(settings.get("center_images", ()))
    center_all = tone_center_enabled(settings)
    if can_center and (center_all or selected_images):
        target_tone = inverse_response(0.5, *fit_params(settings))
        log(f"Tone centering: {target_tone:.0%} white target, subject to shadow protection.")
    log(f"Writing to {out_dir.name}{os.sep}")
    log("")

    ext = ".png" if settings["fmt"] == "PNG" else ".tif"
    written = skipped = 0
    tiles = []
    want_sheet = settings.get("sheet", True)
    invert = settings.get("invert", False)
    low_res = []

    for i, path in enumerate(files, 1):
        if stop is not None and stop.is_set():
            log("Stopped.")
            break
        try:
            with Image.open(path) as src:
                src.load()
                dpi_tag = src.info.get("dpi")
                exposure = settings.get("exposures", {}).get(str(path.absolute()), 0.0)
                src = apply_exposure(src, exposure)
                # Seed from the filename so dither is reproducible: the same
                # input always yields the same mask, but neighbouring images
                # do not share a noise pattern.
                center_tones = can_center and (center_all or (
                    selected_images and str(path.absolute()) in selected_images))
                pivot = tone_pivot(src) if center_tones else None
                image_settings = (dict(centering_settings, tone_pivot=pivot)
                                  if center_tones else settings)
                out = remap(src, image_settings, invert,
                            settings.get("grayscale", False),
                            depth, settings.get("dither", True),
                            seed=zlib.crc32(path.name.encode()) & 0xFFFFFFFF)
            target = out_dir / (path.stem + "_tx" + ext)
            (mirror_lr(out) if mirrored else out).save(
                target, **({"dpi": dpi_tag} if dpi_tag else {}))
            written += 1
            detail = ""
            if center_tones:
                if pivot is None:
                    detail = "  ·  too few midrange pixels to center"
                else:
                    median_code = make_lut(image_settings, invert)[round(pivot * 255)]
                    detail = f"  ·  median {pivot:.0%} → {median_code / 255:.0%} white on film"
            if exposure:
                detail += f"  ·  exposure {exposure:+.1f} EV"
            log(f"  {path.name}  \u2192  {target.name}{detail}")
        except Exception as exc:
            skipped += 1
            log(f"  {path.name}  skipped: {exc}")
            if progress is not None:
                progress(i, len(files))
            continue

        if want_sheet:
            # A tile failure must not mark a file that was written as skipped.
            try:
                sq = pad_square(out, 0 if invert else 255)
                if sq.mode in ("I;16", "I;16B", "I;16L", "I"):
                    if HAVE_NUMPY:
                        sq = Image.fromarray(
                            (np.asarray(sq).astype(np.uint32) // 257).astype(np.uint8))
                    else:
                        sq = sq.point(lambda v: v * (1.0 / 257), mode="L")
                elif sq.mode not in ("L", "RGB"):
                    sq = sq.convert("RGB")
                if settings.get("sheet_grayscale") and sq.mode != "L":
                    sq = sq.convert("L")
                tiles.append((path.name, sq))
                eff = sq.width / TILE_IN
                if eff < 300:
                    low_res.append((path.name, eff))
            except Exception as exc:
                log(f"  {path.name}  not added to the sheet: {exc}")

        if progress is not None:
            progress(i, len(files))

    if want_sheet and (tiles or settings.get("test_pattern")):
        log("")
        dpi = sheet_dpi_for(tiles, settings.get("sheet_dpi", "Auto"),
                            settings.get("page", "Letter"),
                            settings.get("test_pattern", False))
        if settings.get("test_pattern"):
            size_px = int(round(TILE_IN * dpi))
            targets = test_pattern_tiles(size_px, dpi, settings)
            for fname, timg in targets:
                flip = mirrored and fname not in NO_MIRROR_TILES
                (mirror_lr(timg) if flip else timg).save(
                    out_dir / fname, dpi=(dpi, dpi))
            log(f"  test pattern: combined plus each curve alone, "
                f"{WEDGE_STEPS} steps of {WEDGE_STEP}%, line pairs "
                f"{HATCH_PX[0] / dpi * 25400:.0f}\u2013"
                f"{HATCH_PX[-1] / dpi * 25400:.0f}\u00b5m")
            tiles = targets + tiles
        note = sheet_memory_note(tiles, settings.get("page", "Letter"), dpi)
        if note:
            log(f"  note: {note}")
        page_name = settings.get("page", "Letter")
        margin = float(settings.get("margin", MARGIN_IN))
        gap = settings.get("gap")
        gap = float(gap) if gap else None
        L = sheet_layout(page_name, dpi, margin, gap)
        pages = build_sheets(tiles, page_name, dpi, invert,
                             settings.get("sheet_names", True), margin, gap,
                             mirrored)
        paths = save_sheets(pages, out_dir, dpi, settings.get("sheet_fmt", "PDF"))
        n = len(tiles)
        log(f"Print sheet: {len(pages)} page{'s' if len(pages) != 1 else ''}, "
            f"{n} square{'s' if n != 1 else ''} at {TILE_IN:g}\u2033, "
            f"{page_name} at {dpi} dpi")
        log(f"  {L['clear_in']:.2f}\u2033 between squares  \u00b7  "
            f"margins {L['margin_x_in']:.2f}\u2033 side, "
            f"{L['margin_y_in']:.2f}\u2033 top and bottom")
        if dpi != ENGINE_DPI:
            log(f"  note: {dpi} dpi does not match the {ENGINE_DPI} dpi engine; "
                f"fine detail will be resampled")
        for p in paths:
            log(f"  \u2192  {p.name}")
        for name, eff in low_res:
            log(f"  note: {name} is only {eff:.0f} dpi at {TILE_IN:g}\u2033")

    log("")
    log(f"Done.  {written} written" + (f", {skipped} skipped." if skipped else "."))
    return out_dir, written, skipped


# ----------------------------------------------------------------------------
# Settings file
# ----------------------------------------------------------------------------

def load_settings():
    s = dict(DEFAULTS)
    try:
        stored = json.loads(CONFIG_PATH.read_text())
        for k in DEFAULTS:
            if k in stored:
                s[k] = stored[k]
        s["gamma"] = max(1.0, min(3.0, float(s["gamma"])))
        s["curve"] = curve_mode(s)
    except Exception:
        pass
    return s


def save_settings(s):
    try:
        CONFIG_PATH.write_text(json.dumps(s, indent=2))
    except Exception:
        pass


def parse_points(text):
    """'0:0,50:25,80:65,100:100' -> [[0,0],[50,25],...]"""
    pts = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        a, _, b = chunk.partition(":")
        pts.append([float(a), float(b)])
    if len(pts) < 2:
        raise ValueError("need at least two points")
    return pts


# ----------------------------------------------------------------------------
# Window
# ----------------------------------------------------------------------------

def run_gui():
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import ttk, filedialog, messagebox

    try:
        from PIL import ImageTk
    except ImportError:
        ImageTk = None

    s = load_settings()
    root = tk.Tk()
    root.title(APP_NAME)
    root.minsize(760, 0)
    try:
        root.tk.call("tk", "scaling", 1.2)
    except Exception:
        pass

    style = ttk.Style()
    if sys.platform.startswith("linux") and "clam" in style.theme_names():
        style.theme_use("clam")

    mono = tkfont.nametofont("TkFixedFont").copy()
    mono.configure(size=10)
    pad = {"padx": 14, "pady": 6}

    folder_var = tk.StringVar(value=s["folder"])
    curve_var = tk.StringVar(value=curve_mode(s))
    mode_var = tk.StringVar(value="advanced" if s["advanced"] else "simple")
    exposure_var = tk.DoubleVar(value=0)
    exposure_label = tk.StringVar(value="0.0 EV")
    status_var = tk.StringVar(value="")
    exposures = dict(s["exposures"])
    shadow_var = tk.BooleanVar(value=s["protect_shadows"])
    gamma_var = tk.DoubleVar(value=s["gamma"])
    gray_var = tk.BooleanVar(value=s["grayscale"])
    inv_var = tk.BooleanVar(value=s["invert"])
    sub_var = tk.StringVar(value=s["subfolder"])
    fmt_var = tk.StringVar(value=s["fmt"])
    sheet_var = tk.BooleanVar(value=s["sheet"])
    page_var = tk.StringVar(value=s["page"])
    sdpi_var = tk.StringVar(value=str(s["sheet_dpi"]))
    sfmt_var = tk.StringVar(value=s["sheet_fmt"])
    snames_var = tk.BooleanVar(value=s["sheet_names"])
    test_var = tk.BooleanVar(value=s["test_pattern"])
    dither_var = tk.BooleanVar(value=s.get("dither", True))
    mirror_var = tk.BooleanVar(value=s.get("mirror", True))
    depth_var = tk.StringVar(value="16-bit" if int(s.get("depth", 8)) == 16
                             else "8-bit")
    pick_var = tk.StringVar(value="")
    count_var = tk.StringVar(value="")
    note_var = tk.StringVar(value="")
    gnum_var = tk.StringVar(value="")

    state = {"thumb": None, "hist_src": None, "path": None, "job": None, "ready": False,
             "photos": {}}
    W = {}          # widgets, filled in as they are built
    msgs = queue.Queue()
    stop_flag = threading.Event()

    def active_curve():
        return curve_var.get() if mode_var.get() == "advanced" else "linearize"

    def settings_now():
        return {"curve": active_curve(), "gamma": float(gamma_var.get()),
                "protect_shadows": shadow_var.get(), "invert": inv_var.get(),
                "grayscale": gray_var.get(), "dither": dither_var.get(),
                "mirror": mirror_var.get(), "depth": 16 if depth_var.get() == "16-bit" else 8}

    modes = ttk.Frame(root)
    modes.pack(fill="x", **pad)
    for label in ("Simple", "Advanced"):
        ttk.Radiobutton(modes, text=label, value=label.lower(), variable=mode_var,
                        command=lambda: update_mode()).pack(side="left", padx=(0, 12))

    # ---------------- 1. folder ----------------
    box1 = ttk.LabelFrame(root, text="Folder of images")
    box1.pack(fill="x", **pad)
    frow = ttk.Frame(box1)
    frow.pack(fill="x", padx=10, pady=(10, 2))
    ttk.Entry(frow, textvariable=folder_var).pack(side="left", fill="x", expand=True)

    def choose():
        d = filedialog.askdirectory(title="Choose the folder of images")
        if d:
            folder_var.set(d)

    ttk.Button(frow, text="Choose\u2026", command=choose, width=10).pack(
        side="left", padx=(8, 0))
    ttk.Label(box1, textvariable=count_var, foreground=MUTED).pack(
        anchor="w", padx=10, pady=(0, 8))

    # ---------------- 2. curve ----------------
    box2 = ttk.LabelFrame(root, text="Compensation")
    box2.pack(fill="x", **pad)
    top = ttk.Frame(box2)
    top.pack(fill="x", padx=10, pady=(10, 8))
    top.columnconfigure(0, weight=1)

    left = ttk.Frame(top)
    left.grid(row=0, column=0, sticky="new")

    mrow = ttk.Frame(left)
    mrow.pack(fill="x", pady=(0, 2))
    ttk.Label(mrow, text="Curve").pack(side="left", padx=(0, 12))
    a_fit, c_fit = MEASURED_FIT
    ttk.Radiobutton(mrow, text="Linearize — measured process",
                    variable=curve_var, value="linearize",
                    command=lambda: on_curve()).pack(side="left", padx=(0, 16))
    ttk.Radiobutton(mrow, text="Gamma", variable=curve_var, value="gamma",
                    command=lambda: on_curve()).pack(side="left")
    ttk.Label(left, text=f"measured off wafers · a {a_fit:.2f}, c {c_fit:.2f} "
                         f"· 550–700 nm",
              font=mono, foreground=MUTED).pack(anchor="w", pady=(0, 8))

    srow = ttk.Frame(left)
    srow.pack(fill="x")
    W["strength"] = ttk.Label(srow, text="Strength")
    W["strength"].pack(side="left")
    W["scale"] = ttk.Scale(srow, from_=1.0, to=3.0, variable=gamma_var,
                           orient="horizontal")
    W["scale"].pack(side="left", fill="x", expand=True, padx=10)
    ttk.Label(srow, textvariable=gnum_var, width=5, font=mono).pack(side="left")

    ends = ttk.Frame(left)
    ends.pack(fill="x", pady=(1, 6))
    ttk.Label(ends, text="none", font=mono, foreground=MUTED).pack(side="left")
    ttk.Label(ends, text="strongest", font=mono, foreground=MUTED).pack(side="right")

    W["shadows"] = ttk.Checkbutton(left, text="Protect near-black tones",
                                   variable=shadow_var, command=lambda: refresh_all())
    W["shadows"].pack(anchor="w", pady=(0, 6))

    def on_curve(*_):
        gamma_on = curve_var.get() == "gamma"
        W["scale"].configure(state="normal" if gamma_on else "disabled")
        W["strength"].configure(state="normal" if gamma_on else "disabled")
        W["shadows"].configure(state="disabled" if gamma_on else "normal")
        refresh_all()

    W["ramp"] = tk.Canvas(left, height=22, highlightthickness=1,
                          highlightbackground="#8a8a8a", bg="#000")
    W["ramp"].pack(fill="x")
    ttk.Label(left, textvariable=note_var, font=mono, foreground=MUTED).pack(
        anchor="w", pady=(5, 0))

    crow = ttk.Frame(left)
    crow.pack(fill="x", pady=(8, 0))
    ttk.Checkbutton(crow, text="Convert to grayscale", variable=gray_var,
                    command=lambda: refresh_all()).pack(side="left", padx=(0, 18))
    ttk.Checkbutton(crow, text="Invert", variable=inv_var,
                    command=lambda: refresh_all()).pack(side="left", padx=(0, 18))
    ttk.Checkbutton(crow, text="Mirror", variable=mirror_var,
                    command=lambda: refresh_all()).pack(side="left", padx=(0, 18))
    ttk.Checkbutton(crow, text="Dither", variable=dither_var,
                    command=lambda: on_depth()).pack(side="left", padx=(0, 10))
    W["depth"] = ttk.Combobox(crow, textvariable=depth_var, width=8,
                              state="readonly", values=["8-bit", "16-bit"])
    W["depth"].pack(side="left")

    def on_depth(*_):
        deep = depth_var.get() == "16-bit"
        W["dither_cb"].configure(state="disabled" if deep else "normal")
        refresh_all()

    W["depth"].bind("<<ComboboxSelected>>", on_depth)
    W["dither_cb"] = [c for c in crow.winfo_children()
                      if c.winfo_class() == "TCheckbutton"][-1]

    right = ttk.Frame(top)
    right.grid(row=0, column=1, sticky="ne", padx=(16, 0))
    ttk.Label(right, text="Curve", font=mono, foreground=MUTED).pack(anchor="w")
    W["curve"] = tk.Canvas(right, width=104, height=104, bg=PLOT_BG,
                           highlightthickness=1, highlightbackground="#3a4046")
    W["curve"].pack(pady=(3, 0))

    # ---------------- preview ----------------
    box2b = ttk.LabelFrame(root, text="Preview")
    box2b.pack(fill="both", expand=True, **pad)
    simple_tip = ttk.Label(
        box2b,
        text="Use the color preview to adjust each image like a normal photo.\n"
             "The measured transfer curve handles the print correction.",
        justify="left",
    )
    vrow = ttk.Frame(box2b)
    vrow.pack(fill="x", padx=10, pady=(10, 6))
    ttk.Label(vrow, text="Image").pack(side="left")
    W["picker"] = ttk.Combobox(vrow, textvariable=pick_var, state="disabled")
    W["picker"].pack(side="left", fill="x", expand=True, padx=(10, 0))

    erow = ttk.Frame(box2b)
    erow.pack(fill="x", padx=10, pady=(0, 8))
    ttk.Label(erow, text="Exposure").pack(side="left")
    W["exposure"] = ttk.Scale(erow, from_=-2, to=2, variable=exposure_var,
                              command=lambda _: change_exposure())
    W["exposure"].pack(side="left", fill="x", expand=True, padx=10)
    ttk.Label(erow, textvariable=exposure_label, width=9).pack(side="left")
    W["reset_exposure"] = ttk.Button(erow, text="Reset", command=lambda: set_exposure(0))
    W["reset_exposure"].pack(side="left")

    grid = ttk.Frame(box2b)
    grid.pack(fill="both", expand=True, padx=10, pady=(0, 12))
    grid.columnconfigure(0, weight=1)
    grid.columnconfigure(1, weight=1)
    grid.rowconfigure(0, weight=1)

    def preview_cell(col, title):
        cell = ttk.Frame(grid)
        cell.grid(row=0, column=col, sticky="nsew", padx=(0, 10) if col == 0 else 0)
        ttk.Label(cell, text=title, font=mono, foreground=MUTED).pack(anchor="w")
        img = tk.Canvas(cell, height=150, bg=PLOT_BG, highlightthickness=1,
                        highlightbackground="#3a4046")
        img.pack(fill="both", expand=True, pady=(3, 0))
        hist = tk.Canvas(cell, height=64, bg=PLOT_BG, highlightthickness=1,
                         highlightbackground="#3a4046")
        hist.pack(fill="x", pady=(6, 0))
        return img, hist

    W["img_a"], W["hist_a"] = preview_cell(0, "Color preview")
    W["img_b"], W["hist_b"] = preview_cell(1, "Print preview")
    W["after_label"] = W["img_b"].master.winfo_children()[0]

    # ---------------- 3. output ----------------
    box3 = ttk.LabelFrame(root, text="Output")
    box3.pack(fill="x", **pad)
    orow = ttk.Frame(box3)
    orow.pack(fill="x", padx=10, pady=(10, 2))
    ttk.Label(orow, text="Subfolder").pack(side="left")
    ttk.Entry(orow, textvariable=sub_var, width=18).pack(side="left", padx=(8, 20))
    ttk.Label(orow, text="Format").pack(side="left")
    ttk.Combobox(orow, textvariable=fmt_var, values=["PNG", "TIFF"], width=7,
                 state="readonly").pack(side="left", padx=(8, 0))
    srow = ttk.Frame(box3)
    srow.pack(fill="x", padx=10, pady=(8, 2))
    ttk.Checkbutton(srow, text="Print sheet", variable=sheet_var,
                    command=lambda: sheet_toggle()).pack(side="left", padx=(0, 14))
    W["page"] = ttk.Combobox(srow, textvariable=page_var, values=list(PAGES),
                             width=7, state="readonly")
    W["page"].pack(side="left", padx=(0, 8))
    W["sdpi"] = ttk.Combobox(srow, textvariable=sdpi_var,
                             values=["Auto", "300", "600", "1200"], width=6,
                             state="readonly")
    W["sdpi"].pack(side="left", padx=(0, 8))
    W["sfmt"] = ttk.Combobox(srow, textvariable=sfmt_var, values=["PDF", "PNG"],
                             width=6, state="readonly")
    W["sfmt"].pack(side="left", padx=(0, 14))
    W["snames"] = ttk.Checkbutton(srow, text="filenames", variable=snames_var)
    W["snames"].pack(side="left", padx=(0, 14))
    W["test"] = ttk.Checkbutton(srow, text="exposure test", variable=test_var)
    W["test"].pack(side="left")

    def sheet_toggle():
        on = "readonly" if sheet_var.get() else "disabled"
        for k in ("page", "sdpi", "sfmt"):
            W[k].configure(state=on)
        for k in ("snames", "test"):
            W[k].configure(state="normal" if sheet_var.get() else "disabled")

    ttk.Label(box3, text="Every run makes its own new subfolder \u2014 nothing is "
                         "overwritten.  Squares are padded to 3\u2033 with white "
                         "and laid out 2\u00d72 with orientation guides.",
              font=mono, foreground=MUTED).pack(anchor="w", padx=10, pady=(6, 10))

    # ---------------- run ----------------
    box4 = ttk.Frame(root)
    box4.pack(fill="x", **pad)
    ctrl = ttk.Frame(box4)
    ctrl.pack(fill="x")
    run_btn = ttk.Button(ctrl, text="Export")
    run_btn.pack(side="left")
    bar = ttk.Progressbar(ctrl, mode="determinate")
    bar.pack(side="left", fill="x", expand=True, padx=12)
    ttk.Label(ctrl, textvariable=status_var).pack(side="left")

    log_box = tk.Text(box4, height=6, font=mono, wrap="none", relief="flat",
                      background=PANEL_BG, foreground=PANEL_FG,
                      insertbackground=PANEL_FG, selectbackground="#3d4650",
                      selectforeground=PANEL_FG, highlightthickness=1,
                      highlightbackground="#3a4046", padx=10, pady=8)
    log_box.pack(fill="both", expand=True, pady=(10, 0))
    log_box.tag_configure("dim", foreground=MUTED)
    log_box.configure(state="disabled")

    def log(line="", tag=None):
        msgs.put(("log", (line, tag)))

    # ---------------- drawing ----------------
    def draw_ramp():
        cv = W["ramp"]
        cv.delete("all")
        w = max(cv.winfo_width(), 300)
        lut = make_lut(settings_now(), inv_var.get())
        for x in range(w):
            v = lut[min(255, int(x / max(1, w - 1) * 255))]
            cv.create_rectangle(x, 0, x + 1, 22, fill=f"#{v:02x}{v:02x}{v:02x}",
                                width=0)

    def draw_curve():
        cv = W["curve"]
        cv.delete("all")
        w, h = max(cv.winfo_width(), 60), max(cv.winfo_height(), 60)
        cv.create_line(1, h - 1, w - 1, 1, fill="#3a4046", dash=(2, 3))
        lut = make_lut(settings_now(), inv_var.get())
        pts = []
        for v in range(256):
            pts.append(1 + v / 255 * (w - 2))
            pts.append(h - 1 - lut[v] / 255 * (h - 2))
        cv.create_line(*pts, fill=ACCENT, width=2)

    def draw_hist(canvas, bands):
        canvas.delete("all")
        w, h = max(canvas.winfo_width(), 160), max(canvas.winfo_height(), 40)
        if not bands:
            return

        def smooth(band, k=2):
            n = len(band)
            return [sum(band[max(0, i - k):min(n, i + k + 1)])
                    / (min(n, i + k + 1) - max(0, i - k)) for i in range(n)]

        bands = [smooth(b) for b in bands]
        peak = max((max(b) for b in bands), default=0) or 1
        colors = ["#e15f5f", "#6ec878", "#5f82e1"] if len(bands) == 3 else ["#c9ced3"]
        for band, col in zip(bands, colors):
            pts = []
            for i, c in enumerate(band):
                pts.append(i / 255 * w)
                pts.append(h - (c / peak) ** 0.45 * (h - 4) - 1)
            canvas.create_line(*pts, fill=col, width=1)

    def show_image(canvas, pil, key):
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if pil is None or w < 10 or h < 10:
            if pil is None:
                canvas.create_text(max(w, 60) / 2, max(h, 40) / 2,
                                   text="no image selected", fill="#5a6169",
                                   font=mono)
            return
        if ImageTk is None:
            canvas.create_text(w / 2, h / 2, text="install pillow imagetk\nfor previews",
                               fill="#5a6169", font=mono, justify="center")
            return
        scale = min((w - 8) / pil.width, (h - 8) / pil.height)
        size = (max(1, int(pil.width * scale)), max(1, int(pil.height * scale)))
        photo = ImageTk.PhotoImage(pil.resize(size, Image.LANCZOS))
        state["photos"][key] = photo          # keep a reference or Tk drops it
        canvas.create_image(w / 2, h / 2, image=photo, anchor="center")

    def bands_of(img):
        hist = img.histogram()
        return ([hist[0:256], hist[256:512], hist[512:768]]
                if len(img.getbands()) == 3 else [hist[0:256]])

    def redraw_previews():
        state["job"] = None
        thumb = state["thumb"]
        if thumb is None:
            show_image(W["img_a"], None, "a")
            show_image(W["img_b"], None, "b")
            draw_hist(W["hist_a"], None)
            draw_hist(W["hist_b"], None)
            return
        settings = settings_now()
        deep = settings["depth"] == 16
        kw = dict(invert=settings["invert"], grayscale=settings["grayscale"] or deep,
                  depth=8, dither=(not deep) and settings["dither"], seed=0)
        stops = exposures.get(str(state["path"]), 0.0)
        adjusted = apply_exposure(thumb, stops)
        show_image(W["img_a"], flatten(adjusted), "a")
        pic = remap(adjusted, settings, **kw)
        if (mode_var.get() == "simple" and sheet_var.get()) or pic.mode not in ("L", "RGB"):
            pic = pic.convert("L")
        if settings["mirror"]:
            pic = mirror_lr(pic)
        show_image(W["img_b"], pic, "b")
        if mode_var.get() == "advanced":
            big = apply_exposure(state["hist_src"], stops)
            draw_hist(W["hist_a"], bands_of(flatten(big)))
            draw_hist(W["hist_b"], bands_of(remap(big, settings, **kw)))

    def schedule_preview():
        if state["job"] is not None:
            root.after_cancel(state["job"])
        state["job"] = root.after(55, redraw_previews)

    def change_exposure():
        if state["path"] is None or state["thumb"] is None:
            return
        stops = round(exposure_var.get(), 1)
        key = str(state["path"])
        if stops:
            exposures[key] = stops
        else:
            exposures.pop(key, None)
        exposure_label.set(f"{stops:+.1f} EV" if stops else "0.0 EV")
        schedule_preview()

    def set_exposure(stops):
        exposure_var.set(stops)
        change_exposure()

    def update_mode():
        if mode_var.get() == "advanced":
            simple_tip.pack_forget()
            box2.pack(fill="x", before=box2b, **pad)
            box3.pack(fill="x", before=box4, **pad)
            for key in ("hist_a", "hist_b"):
                W[key].pack(fill="x", pady=(6, 0))
            log_box.pack(fill="x", pady=(10, 0))
        else:
            for widget in (box2, box3, W["hist_a"], W["hist_b"], log_box):
                widget.pack_forget()
            simple_tip.pack(anchor="w", padx=10, pady=(8, 0), before=vrow)
        refresh_all()

    def refresh_all(*_):
        if not state["ready"]:
            return
        preview_state = "normal" if state["thumb"] is not None else "disabled"
        W["exposure"].configure(state=preview_state)
        W["reset_exposure"].configure(state=preview_state)
        advanced = mode_var.get() == "advanced"
        if advanced:
            gnum_var.set(f"{float(gamma_var.get()):.2f}"
                         if curve_var.get() == "gamma" else "—")
            lut = make_lut(settings_now(), inv_var.get())
            note_var.set(
                f"50% prints at {lut[128] / 255 * 100:.0f}%"
                f"   \u00b7   80% at {lut[204] / 255 * 100:.0f}%"
                f"   \u00b7   white 255 \u2192 {lut[255]}"
                f"   \u00b7   254 \u2192 {lut[254]}"
                f"   \u00b7   largest step "
                f"{max(abs(lut[i + 1] - lut[i]) for i in range(255))} levels")
            draw_ramp()
            draw_curve()
        W["after_label"].configure(text="Print preview" + (
            " (mirrored)" if mirror_var.get() else ""))
        schedule_preview()

    gamma_var.trace_add("write", refresh_all)

    # ---------------- preview loading ----------------
    def load_preview(name):
        path = (Path(folder_var.get().strip()) / name).absolute() if name else None
        state["path"] = path
        state["thumb"] = state["hist_src"] = None
        stops = exposures.get(str(path), 0.0)
        exposure_var.set(stops)
        exposure_label.set(f"{stops:+.1f} EV" if stops else "0.0 EV")
        refresh_all()
        if path is None:
            return

        def work():
            try:
                with Image.open(path) as im:
                    im.load()
                    t = im
                    if t.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
                        t = Image.fromarray(deep_gray_codes(t)) if HAVE_NUMPY else t.convert("L")
                    elif t.mode == "P":
                        t = t.convert("RGBA" if "transparency" in t.info else "RGB")
                    elif t.mode not in ("L", "RGB", "RGBA", "LA"):
                        t = t.convert("RGB")
                    big = t.copy()
                    big.thumbnail((HIST_PX, HIST_PX), Image.LANCZOS)
                    t = t.copy()
                    t.thumbnail((PREVIEW_PX, PREVIEW_PX), Image.LANCZOS)
                msgs.put(("preview", (path, t, big)))
            except Exception as exc:
                msgs.put(("preview_failed", (path, str(exc))))

        threading.Thread(target=work, daemon=True).start()

    W["picker"].bind("<<ComboboxSelected>>", lambda e: load_preview(pick_var.get()))

    def refresh_folder(*_):
        p = folder_var.get().strip()
        names = []
        if p and Path(p).is_dir():
            try:
                names = [f.name for f in find_images(p)]
            except Exception:
                names = []
        count_var.set(f"{len(names)} image{'s' if len(names) != 1 else ''} ready"
                      if names else ("No images in this folder" if p else ""))
        W["picker"].configure(values=names,
                              state="readonly" if names else "disabled")
        if names:
            if pick_var.get() not in names:
                pick_var.set(names[0])
            if (Path(p) / pick_var.get()).absolute() != state["path"]:
                load_preview(pick_var.get())
        else:
            pick_var.set("")
            load_preview("")

    folder_var.trace_add("write", refresh_folder)

    # ---------------- run ----------------
    def open_folder(path):
        if sys.platform == "darwin":
            os.system(f'open "{path}"')
        elif os.name == "nt":
            os.startfile(path)  # noqa
        else:
            os.system(f'xdg-open "{path}" >/dev/null 2>&1 &')

    def drain():
        try:
            while True:
                kind, payload = msgs.get_nowait()
                if kind == "log":
                    line, tag = payload
                    log_box.configure(state="normal")
                    log_box.insert("end", line + "\n", tag or ())
                    log_box.see("end")
                    log_box.configure(state="disabled")
                elif kind == "progress":
                    done, total = payload
                    bar["maximum"], bar["value"] = total, done
                elif kind == "preview":
                    path, thumb, big = payload
                    if path == state["path"]:
                        state["thumb"] = thumb
                        state["hist_src"] = big
                        refresh_all()
                elif kind == "preview_failed":
                    path, err = payload
                    if path == state["path"]:
                        state["thumb"] = state["hist_src"] = None
                        refresh_all()
                        log(f"Could not preview {path.name}: {err}", "dim")
                elif kind == "finished":
                    run_btn.config(text="Export", state="normal")
                    bar["value"] = bar["maximum"]
                    status_var.set("Export complete" if payload else "No images exported")
                    if payload:
                        try:
                            open_folder(payload)
                        except Exception:
                            pass
        except queue.Empty:
            pass
        root.after(80, drain)

    def current():
        return {
            "folder": folder_var.get().strip(),
            "curve": curve_var.get(),
            "advanced": mode_var.get() == "advanced",
            "exposures": dict(exposures),
            "protect_shadows": bool(shadow_var.get()),
            "gamma": round(float(gamma_var.get()), 3),
            "grayscale": bool(gray_var.get()),
            "invert": bool(inv_var.get()),
            "subfolder": (sub_var.get().strip() or "print-ready").strip("/\\"),
            "fmt": fmt_var.get(),
            "sheet": bool(sheet_var.get()),
            "page": page_var.get(),
            "sheet_dpi": sdpi_var.get(),
            "sheet_fmt": sfmt_var.get(),
            "sheet_names": bool(snames_var.get()),
            "test_pattern": bool(test_var.get()),
            "dither": bool(dither_var.get()),
            "mirror": bool(mirror_var.get()),
            "depth": 16 if depth_var.get() == "16-bit" else 8,
        }

    def start():
        cfg = current()
        if not cfg["folder"] or not Path(cfg["folder"]).is_dir():
            messagebox.showwarning(APP_NAME, "Choose a folder of images first.")
            return
        save_settings(cfg)
        cfg["curve"] = active_curve()
        cfg["sheet_grayscale"] = not cfg["advanced"]
        log_box.configure(state="normal")
        log_box.delete("1.0", "end")
        log_box.configure(state="disabled")
        bar["value"] = 0
        stop_flag.clear()
        run_btn.config(text="Working\u2026", state="disabled")
        status_var.set("Exporting…")

        def worker():
            out_dir, written, _ = process_folder(
                cfg, log=log,
                progress=lambda d, t: msgs.put(("progress", (d, t))),
                stop=stop_flag)
            msgs.put(("finished", str(out_dir) if (out_dir and written) else ""))

        threading.Thread(target=worker, daemon=True).start()

    run_btn.config(command=start)

    for key, fn in (("ramp", draw_ramp), ("curve", draw_curve),
                    ("img_a", schedule_preview), ("hist_a", schedule_preview),
                    ("img_b", schedule_preview), ("hist_b", schedule_preview)):
        W[key].bind("<Configure>", lambda e, f=fn: f())

    log("Choose a folder, select any image to adjust exposure, then export.")
    log("")
    log("Canon iR-ADV DX C5860i \u2014 driver settings:", "dim")
    log("  media Transparency \u00b7 Black and White (K only) \u00b7 1200 dpi", "dim")
    log("  colour adjustment off \u00b7 toner save off \u00b7 scaling 100%", "dim")
    if not HAVE_NUMPY:
        log("", "dim")
        log("numpy not installed \u2014 16-bit files drop to 8-bit.", "dim")

    def on_close():
        stop_flag.set()
        save_settings(current())
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(80, drain)
    state["ready"] = True
    sheet_toggle()
    on_curve()
    update_mode()
    refresh_folder()
    root.after(60, refresh_all)
    root.mainloop()


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--folder", help="folder of images; omit to open the window")
    ap.add_argument("--curve", choices=["linearize", "gamma"],
                    default=DEFAULTS["curve"],
                    help="linearize inverts the measured process response "
                         "(default); gamma uses --gamma instead")
    ap.add_argument("--gamma", type=float, default=DEFAULTS["gamma"],
                    help="compensation strength for --curve gamma (default 2.0)")
    ap.add_argument("--center-tones", action="store_true",
                    help="with Linearize, center each image's midrange median "
                         "on the measured response midpoint")
    ap.add_argument("--no-shadow-protection", action="store_true",
                    help="apply the full Linearize correction near black")
    ap.add_argument("--fit", nargs=2, type=float, metavar=("A", "C"),
                    help=f"override the measured fit for --curve linearize "
                         f"(default {MEASURED_FIT[0]:.3f} {MEASURED_FIT[1]:.3f})")
    ap.add_argument("--points", help="curve as in:out pairs, e.g. "
                                     "'0:0,50:25,80:65,100:100'; overrides --curve")
    ap.add_argument("--grayscale", action="store_true")
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--subfolder", default=DEFAULTS["subfolder"])
    ap.add_argument("--format", choices=["PNG", "TIFF"], default=DEFAULTS["fmt"])
    ap.add_argument("--no-sheet", action="store_true", help="skip the print sheet")
    ap.add_argument("--page", choices=list(PAGES), default="Letter")
    ap.add_argument("--sheet-dpi", default="1200",
                    choices=["Auto", "300", "600", "1200"],
                    help="sheet resolution; 1200 matches the engine natively")
    ap.add_argument("--sheet-format", choices=["PDF", "PNG"], default="PDF")
    ap.add_argument("--no-sheet-names", action="store_true",
                    help="leave filenames off the sheet")
    ap.add_argument("--no-mirror", action="store_true",
                    help="do not reverse; only for contact toner-side up")
    ap.add_argument("--no-dither", action="store_true",
                    help="skip dither; leaves a comb in the histogram")
    ap.add_argument("--16-bit", dest="deep", action="store_true",
                    help="write 16-bit grayscale, no quantisation at all")
    ap.add_argument("--test-pattern", action="store_true",
                    help="add the exposure target to the sheet, raw and curved")
    ap.add_argument("--margin", type=float, default=MARGIN_IN,
                    help=f"page-edge margin in inches (default {MARGIN_IN})")
    ap.add_argument("--gap", type=float,
                    help="fixed gap between squares in inches; default fills "
                         "whatever the margin leaves over")
    args = ap.parse_args()

    if not args.folder:
        run_gui()
        return

    try:
        _, written, _ = process_folder({
            "folder": args.folder, "curve": args.curve, "gamma": args.gamma,
            "center_tones": args.center_tones,
            "protect_shadows": not args.no_shadow_protection,
            "fit_a": args.fit[0] if args.fit else None,
            "fit_c": args.fit[1] if args.fit else None,
            "points": parse_points(args.points) if args.points else None,
            "grayscale": args.grayscale, "invert": args.invert,
            "subfolder": args.subfolder, "fmt": args.format,
            "sheet": not args.no_sheet, "page": args.page,
            "sheet_dpi": args.sheet_dpi, "sheet_fmt": args.sheet_format,
            "sheet_names": not args.no_sheet_names,
            "margin": args.margin, "gap": args.gap,
            "test_pattern": args.test_pattern,
            "dither": not args.no_dither, "depth": 16 if args.deep else 8,
            "mirror": not args.no_mirror,
        })
    except BrokenPipeError:
        # output was piped into something that stopped reading, e.g. `| head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
    sys.exit(0 if written else 1)


if __name__ == "__main__":
    main()
