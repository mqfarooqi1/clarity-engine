"""Draw the site's logo (site/logo.svg) and its link-preview card (site/og.png).

Both come from the one shape list below, so they can't drift apart. Social
platforms don't show SVG link previews, so the card is a PNG, drawn at four
times the size and scaled down for clean edges: no SVG rasteriser needed.

    python tools/make_site_images.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SITE = Path(__file__).resolve().parent.parent / "site"

# ---- this project ----------------------------------------------------------
NAME = "clarity-engine"
HI, LO = "#c4861e", "#6e3f00"  # ochre, top-left to bottom-right
TITLE = "clarity-engine"
TAGLINE = ["Cleaning wrong labels out of a text dataset", "before training anything."]
FOOT = "Label accuracy from 58% to about 89%, over 30 runs."
# 64 x 64 logo space: a label tag, ticked.
SHAPES = [
    {"kind": "poly", "points": [(11, 32), (23.5, 17), (53, 17), (53, 47), (23.5, 47)],
     "fill": "white"},
    {"kind": "circle", "c": (22.5, 32), "r": 3.4, "fill": "lo"},
    {"kind": "line", "points": [(31, 32.5), (36.5, 38), (46.5, 26.5)], "stroke": "lo",
     "width": 3.8},
]
# ----------------------------------------------------------------------------

W, H, SS = 1200, 630, 4  # card size, and the supersampling factor


def hexcolor(color: str) -> str:
    return {"white": "#ffffff", "hi": HI, "lo": LO}.get(color, color)


def rgb(color: str) -> tuple[int, int, int]:
    c = hexcolor(color)
    return (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16))


def mix(a: str, b: str, t: float) -> tuple[int, int, int]:
    return tuple(round(x + (y - x) * t) for x, y in zip(rgb(a), rgb(b), strict=True))


def num(v: float) -> str:
    return f"{v:g}"


def path_points(segments, steps: int = 24) -> list[tuple[float, float]]:
    """Flatten M/L/C path segments into a polygon."""
    pts: list[tuple[float, float]] = []
    for op, *v in segments:
        if op in ("M", "L"):
            pts.append((v[0], v[1]))
        else:  # "C": a cubic Bezier from the previous point
            (x0, y0), (x1, y1, x2, y2, x3, y3) = pts[-1], v
            for i in range(1, steps + 1):
                t = i / steps
                a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t**2, t**3
                pts.append((a * x0 + b * x1 + c * x2 + d * x3, a * y0 + b * y1 + c * y2 + d * y3))
    return pts


def svg_shape(s: dict) -> str:
    op = f' opacity="{num(s["opacity"])}"' if s.get("opacity", 1) != 1 else ""
    kind = s["kind"]
    if kind == "line":
        pts = " ".join(f"{num(x)},{num(y)}" for x, y in s["points"])
        return (f'<polyline points="{pts}" fill="none" stroke="{hexcolor(s["stroke"])}" '
                f'stroke-width="{num(s["width"])}" stroke-linecap="round" '
                f'stroke-linejoin="round"{op}/>')
    fill = f' fill="{hexcolor(s["fill"])}"'
    if kind == "path":
        d = " ".join(op_ + " ".join(num(v) for v in vals) for op_, *vals in s["d"])
        return f'<path d="{d} Z"{fill}{op}/>'
    if kind == "poly":
        pts = " ".join(f"{num(x)},{num(y)}" for x, y in s["points"])
        return f'<polygon points="{pts}"{fill}{op}/>'
    if kind == "circle":
        (cx, cy), r = s["c"], s["r"]
        return f'<circle cx="{num(cx)}" cy="{num(cy)}" r="{num(r)}"{fill}{op}/>'
    x, y, w, h = s["box"]  # "rect"
    rx = f' rx="{num(s["r"])}"' if s.get("r") else ""
    return f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}"{rx}{fill}{op}/>'


def write_logo() -> None:
    body = "\n".join("  " + svg_shape(s) for s in SHAPES)
    head = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" '
            f'aria-label="{NAME}">')
    svg = f"""{head}
  <title>{NAME}</title>
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="{HI}"/>
      <stop offset="1" stop-color="{LO}"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="14" fill="url(#bg)"/>
{body}
</svg>
"""
    (SITE / "logo.svg").write_text(svg, encoding="utf-8", newline="\n")


def draw_shapes(img: Image.Image, ox: float, oy: float, scale: float) -> None:
    """Draw SHAPES (a 64 x 64 box) onto img. Each shape gets its own layer, so a
    translucent one blends the way it does in the SVG."""

    def p(x: float, y: float) -> tuple[float, float]:
        return (ox + x * scale, oy + y * scale)

    for s in SHAPES:
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        alpha = round(255 * s.get("opacity", 1))
        kind = s["kind"]
        if kind == "line":
            color = (*rgb(s["stroke"]), alpha)
            pts = [p(*q) for q in s["points"]]
            width = s["width"] * scale
            d.line(pts, fill=color, width=round(width), joint="curve")
            for cx, cy in pts:  # round caps
                d.ellipse([cx - width / 2, cy - width / 2, cx + width / 2, cy + width / 2],
                          fill=color)
        else:
            color = (*rgb(s["fill"]), alpha)
            if kind == "path":
                d.polygon([p(*q) for q in path_points(s["d"])], fill=color)
            elif kind == "poly":
                d.polygon([p(*q) for q in s["points"]], fill=color)
            elif kind == "circle":
                (cx, cy), r = p(*s["c"]), s["r"] * scale
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
            else:  # "rect"
                x, y, w, h = s["box"]
                d.rounded_rectangle([p(x, y), p(x + w, y + h)], radius=s.get("r", 0) * scale,
                                    fill=color)
        img.alpha_composite(layer)


def gradient(w: int, h: int) -> Image.Image:
    """The diagonal brand gradient, built small and scaled up for smoothness."""
    small = Image.new("RGB", (64, 64))
    px = small.load()
    for y in range(64):
        for x in range(64):
            px[x, y] = mix(HI, LO, (x + y) / 126)
    return small.resize((w, h), Image.BICUBIC).convert("RGBA")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"])
    folders = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"),
               Path("/Library/Fonts")]
    for name in names:
        for folder in folders:
            if (folder / name).exists():
                return ImageFont.truetype(str(folder / name), size)
    return ImageFont.load_default(size)


def write_card() -> None:
    img = gradient(W * SS, H * SS)
    mark = 232 * SS
    draw_shapes(img, 96 * SS, (H * SS - mark) / 2, mark / 64)
    img = img.resize((W, H), Image.LANCZOS).convert("RGB")

    d = ImageDraw.Draw(img)
    x, room = 392, W - 392 - 56
    size = 76
    while d.textlength(TITLE, font=font(size, bold=True)) > room:
        size -= 2
    d.text((x, 208 + (76 - size) * 0.7), TITLE, font=font(size, bold=True), fill=(255, 255, 255))
    for i, line in enumerate(TAGLINE):
        d.text((x, 314 + 42 * i), line, font=font(33), fill=mix("#ffffff", HI, 0.08))
    d.text((x, 426), FOOT, font=font(25), fill=mix("#ffffff", HI, 0.2))
    img.save(SITE / "og.png", "PNG", optimize=True)


if __name__ == "__main__":
    write_logo()
    write_card()
    print("wrote", SITE / "logo.svg", "and", SITE / "og.png")
