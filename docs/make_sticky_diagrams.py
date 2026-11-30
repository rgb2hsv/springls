#!/usr/bin/env python3
"""Generates the sticky springls figures of the documentation (section 3.16):

- docs/sticky-welding.svg: welding (steps 1-6). (a) Two quad springls with a gap: their facing edges run against
  each other, and each projects onto the other over more than minOverlap of the longer edge, so they pair.
  (b) The stitch welds a with d and b with c at their midpoints: one shared edge, one region. (c) The same pair
  slid along each other: their projections overlap by less than minOverlap, so they do not weld.
- docs/sticky-snapping.svg: snapping open edges (step 7). (a) An open edge e and the nearest open edge f facing it
  give the average line: the mean of their directions through the mean of their midpoints. (b) Every vertex moves
  straight onto it, from both sides. (c) A corner with two open edges, paired with two neighbors, goes to where
  their lines cross. (d) A thin springl over its neighbor: the full move would turn it over, so it is halved.
- docs/sticky-zipper.svg: zippering (step 8). (a) A T-junction after snapping: B1 and B2 meet at v on A's long
  edge, which is still one edge. (b) A's triangle is split at v, so each half of A's edge matches one edge of B1
  or B2. (c) The far ends of edges leaving v alongside each other are merged: the seam is shared edges and the
  three springls are one region.
- docs/sticky-holes.svg: filling and patching holes (step 9). (a) A planar hole: a constrained Delaunay triangulation
  with interior points relaxed toward a centroidal Voronoi layout. (b) The exposure check on a thin sheet, in cross
  section: a sample is covered where a triangle facing its way crosses its normal line within the reach, so the far
  side does not cover the gap. (c) A hole with a piece of mesh in it, which is not filled: the iso-surface triangles
  under exposed samples are copied over it.

The panels are computed, not drawn by hand: the projections, average lines, crossings, splits, merges, hole
triangulation, samples and patches follow StickySpringls3D.cpp and IsoCoverage3D.cpp on small examples. Colors are the toybox palette, as in the other figures.
Run from anywhere: python3 docs/make_sticky_diagrams.py
"""
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent

BACKGROUND = "#1E1F24"
PANEL = "#15161A"
TEXT = "#E6E6E6"
DIM_TEXT = "#A8A8B0"
WIRE = "#8A93A6"
SPRINGL_A = "#3E6F94"
SPRINGL_B = "#7D5AA6"
SPRINGL_C = "#3F8F7A"
OPEN = "#F2EBD3"
LINE = "#3FC1C9"
MOVE = "#F5C542"
NEW = "#7BD88F"
MARKED = "#D23A48"
FONT = "Inter, Helvetica, Arial, sans-serif"


def sub(a, b): return (a[0] - b[0], a[1] - b[1])
def add(a, b): return (a[0] + b[0], a[1] + b[1])
def mul(a, s): return (a[0] * s, a[1] * s)
def dot(a, b): return a[0] * b[0] + a[1] * b[1]
def norm(a): return math.hypot(a[0], a[1])
def unit(a): return mul(a, 1.0 / norm(a))
def mid(a, b): return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
def cross(a, b): return a[0] * b[1] - a[1] * b[0]


def shrink(quad, s):
    c = mul(add(add(quad[0], quad[1]), add(quad[2], quad[3])), 0.25)
    return [add(c, mul(sub(p, c), s)) for p in quad]


def projected_overlap(a, b, c, d):
    """Length of segment [a, b] projected onto [c, d], within [c, d] (as StickySpringls3D's ProjectedOverlap)."""
    u = sub(d, c)
    l2 = dot(u, u)
    sa, sb = dot(sub(a, c), u) / l2, dot(sub(b, c), u) / l2
    lo, hi = max(0.0, min(sa, sb)), min(1.0, max(sa, sb))
    return max(0.0, hi - lo) * math.sqrt(l2)


def average_line(a, b, c, d):
    """The average line of edges a->b and c->d running against each other: direction, point."""
    direction = unit(sub(unit(sub(b, a)), unit(sub(d, c))))
    origin = mul(add(add(a, b), add(c, d)), 0.25)
    return direction, origin


def project(p, line):
    direction, origin = line
    return add(origin, mul(direction, dot(sub(p, origin), direction)))


def crossing(l1, l2):
    """Where two lines cross (the least-squares point of two lines in the plane)."""
    (d1, o1), (d2, o2) = l1, l2
    t = cross(sub(o2, o1), d2) / cross(d1, d2)
    return add(o1, mul(d1, t))


class Svg:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.parts = [f'<rect width="{width}" height="{height}" fill="{BACKGROUND}"/>']
        self.parts.append('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
                          f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MOVE}"/></marker>'
                          '<marker id="dir" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                          f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{OPEN}"/></marker></defs>')

    def add(self, s):
        self.parts.append(s)

    def panel(self, x, y, w, h, title):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{PANEL}"/>')
        self.text(x + 14, y + 26, title, size=15, weight=600)

    def text(self, x, y, s, size=13, color=TEXT, anchor="start", weight=400):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}" stroke="{PANEL}" stroke-width="3.5" '
                 f'stroke-linejoin="round" paint-order="stroke">{s}</text>')

    def line(self, a, b, color, width=1.5, dash=None, marker=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<line x1="{a[0]:.2f}" y1="{a[1]:.2f}" x2="{b[0]:.2f}" y2="{b[1]:.2f}" stroke="{color}" '
                 f'stroke-width="{width}" stroke-linecap="round"{d}{m}/>')

    def poly(self, pts, fill, stroke=WIRE, width=1.2, opacity=1.0, dash=None):
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<polygon points="{p}" fill="{fill}" fill-opacity="{opacity}" stroke="{stroke}" stroke-width="{width}" '
                 f'stroke-linejoin="round"{d}/>')

    def dot(self, p, color, r=4.0):
        self.add(f'<circle cx="{p[0]:.2f}" cy="{p[1]:.2f}" r="{r}" fill="{color}" stroke="{PANEL}" stroke-width="1.5"/>')

    def save(self, name):
        body = "\n".join(self.parts)
        (OUT / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
                                f'width="{self.width}" height="{self.height}">\n{body}\n</svg>\n')


def mapper(x0, y0, scale, ox, oy):
    """World (y up) to panel pixels (y down): world (ox, oy) lands at pixel (x0, y0)."""
    return lambda p: (x0 + (p[0] - ox) * scale, y0 - (p[1] - oy) * scale)


def open_edge(svg, f, a, b, arrow=True):
    pa, pb = f(a), f(b)
    tip = add(pa, mul(sub(pb, pa), 0.62)) if arrow else pb
    svg.line(pa, pb, OPEN, 3)
    if arrow:
        svg.line(pa, tip, OPEN, 3, marker="dir")


def move(svg, f, p, q):
    pp, pq = f(p), f(q)
    if norm(sub(pq, pp)) < 6:
        return
    svg.line(pp, add(pp, mul(sub(pq, pp), 0.82)), MOVE, 1.8, marker="arrow")


# --------------------------------------------------------------------------------------------- welding

def figure_welding():
    W, H = 1140, 400
    svg = Svg(W, H)
    pw, gap = 364, 14
    # Two unit quads side by side, shrunk to 0.9 about their particles: a gap of 0.1 between x = 0.95 and 1.05.
    A = shrink([(0, 0), (1, 0), (1, 1), (0, 1)], 0.9)
    B = shrink([(1, 0), (2, 0), (2, 1), (1, 1)], 0.9)
    a, b = A[1], A[2]          # A's edge e = a -> b (up)
    c, d = B[3], B[0]          # B's edge f = c -> d (down)
    longer = max(norm(sub(b, a)), norm(sub(d, c)))
    overlap = min(projected_overlap(a, b, c, d), projected_overlap(c, d, a, b)) / longer

    def panel(i, title):
        x = 10 + i * (pw + gap)
        svg.panel(x, 10, pw, H - 20, title)
        return mapper(x + 42, H - 82, 140, 0, 0), x

    # (a) the pair.
    f, x = panel(0, "(a) a candidate pair")
    svg.poly([f(p) for p in A], SPRINGL_A)
    svg.poly([f(p) for p in B], SPRINGL_B)
    open_edge(svg, f, a, b)
    open_edge(svg, f, c, d)
    for p, name, dx in ((a, "a", -14), (b, "b", -14), (c, "c", 8), (d, "d", 8)):
        svg.dot(f(p), TEXT, 3.5)
        svg.text(f(p)[0] + dx, f(p)[1] + 4, name, size=13, color=DIM_TEXT)
    svg.text(f(mid(a, b))[0] - 10, f(mid(a, b))[1] - 34, "e", size=14, anchor="end")
    svg.text(f(mid(c, d))[0] + 10, f(mid(c, d))[1] - 34, "f", size=14)
    svg.text(f((0.5, 0.5))[0], f((0.5, 0.5))[1], "A", size=15, anchor="middle")
    svg.text(f((1.5, 0.5))[0], f((1.5, 0.5))[1], "B", size=15, anchor="middle")
    svg.text(x + 14, H - 46, f"run against each other, gap {norm(sub(c, b)):.2f} &lt; 2 r", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 28, f"overlap {overlap:.2f} of the longer edge &gt; minOverlap 0.3", size=12, color=DIM_TEXT)

    # (b) welded at the midpoints.
    f, x = panel(1, "(b) welded")
    wa, wb = mid(a, d), mid(b, c)
    A2 = [A[0], wa, wb, A[3]]
    B2 = [wa, B[1], B[2], wb]
    svg.poly([f(p) for p in A2], SPRINGL_A)
    svg.poly([f(p) for p in B2], SPRINGL_B)
    for p, q in ((a, wa), (d, wa), (b, wb), (c, wb)):
        move(svg, f, p, q)
    svg.line(f(wa), f(wb), NEW, 3)
    svg.dot(f(wa), NEW, 4.5)
    svg.dot(f(wb), NEW, 4.5)
    svg.text(f(wa)[0] + 10, f(wa)[1] + 18, "a + d", size=12, color=NEW)
    svg.text(f(wb)[0] + 10, f(wb)[1] - 10, "b + c", size=12, color=NEW)
    svg.text(f((0.5, 0.5))[0], f((0.5, 0.5))[1], "A", size=15, anchor="middle")
    svg.text(f((1.5, 0.5))[0], f((1.5, 0.5))[1], "B", size=15, anchor="middle")
    svg.text(x + 14, H - 46, "each weld moves to the mean of its corners:", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 28, "one shared edge, one region", size=12, color=DIM_TEXT)

    # (c) slid along: too little overlap.
    f, x = panel(2, "(c) too little overlap")
    slide = 0.75
    Bs = [(p[0], p[1] + slide) for p in B]
    cs, ds = Bs[3], Bs[0]
    overlap_s = min(projected_overlap(a, b, cs, ds), projected_overlap(cs, ds, a, b)) / longer
    f = mapper(x + 60, H - 116, 125, 0, 0.0)
    svg.poly([f(p) for p in A], SPRINGL_A)
    svg.poly([f(p) for p in Bs], SPRINGL_B)
    open_edge(svg, f, a, b)
    open_edge(svg, f, cs, ds)
    lo, hi = max(a[1], ds[1]), min(b[1], cs[1])
    svg.line(f((1.0, lo)), f((1.0, hi)), MARKED, 5)
    svg.text(f((1.0, hi))[0] + 10, f((1.0, (lo + hi) / 2))[1] + 4, f"overlap {overlap_s:.2f}", size=12, color=MARKED)
    svg.text(f((0.5, 0.5))[0], f((0.5, 0.5))[1], "A", size=15, anchor="middle")
    svg.text(f((1.5, 0.5 + slide))[0], f((1.5, 0.5 + slide))[1], "B", size=15, anchor="middle")
    svg.text(x + 14, H - 46, "below minOverlap: no weld; left to", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 28, "snapping (step 7) and zippering (step 8)", size=12, color=DIM_TEXT)
    svg.save("sticky-welding.svg")


# --------------------------------------------------------------------------------------------- snapping

def figure_snapping():
    W, H = 1140, 420
    svg = Svg(W, H)
    pw, gap = 272, 10
    # Two springls with a slanted gap between their facing open edges.
    A = [(0.0, 0.0), (1.0, 0.05), (1.08, 1.05), (0.0, 1.0)]
    B = [(1.25, -0.05), (2.2, 0.0), (2.2, 1.0), (1.32, 1.08)]
    a, b = A[1], A[2]   # e = a -> b
    c, d = B[3], B[0]   # f = c -> d
    line = average_line(a, b, c, d)

    def panel(i, title):
        x = 10 + i * (pw + gap)
        svg.panel(x, 10, pw, H - 20, title)
        return mapper(x + 30, H - 96, 104, 0, 0), x

    def draw_line(f, l, color=LINE):
        direction, origin = l
        p, q = add(origin, mul(direction, -0.75)), add(origin, mul(direction, 0.75))
        svg.line(f(p), f(q), color, 2, dash="7 5")

    # (a) pair and average line.
    f, x = panel(0, "(a) pair, average line")
    svg.poly([f(p) for p in A], SPRINGL_A)
    svg.poly([f(p) for p in B], SPRINGL_B)
    open_edge(svg, f, a, b)
    open_edge(svg, f, c, d)
    draw_line(f, line)
    svg.dot(f(line[1]), LINE, 4.5)
    svg.text(f(line[1])[0] + 8, f(line[1])[1] + 18, "o", size=13, color=LINE)
    svg.text(f(mid(a, b))[0] - 8, f(mid(a, b))[1] - 30, "e", size=14, anchor="end")
    svg.text(f(mid(c, d))[0] + 8, f(mid(c, d))[1] - 30, "f", size=14)
    svg.text(x + 14, H - 64, "direction: mean of e and reversed f", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 46, "through o, the mean of their midpoints", size=12, color=DIM_TEXT)

    # (b) project both sides.
    f, x = panel(1, "(b) project, both sides")
    moved = {p: project(p, line) for p in (a, b, c, d)}
    svg.poly([f(A[0]), f(moved[a]), f(moved[b]), f(A[3])], SPRINGL_A)
    svg.poly([f(moved[d]), f(B[1]), f(B[2]), f(moved[c])], SPRINGL_B)
    draw_line(f, line)
    for p in (a, b, c, d):
        move(svg, f, p, moved[p])
        svg.dot(f(moved[p]), MOVE, 3.5)
    svg.text(x + 14, H - 64, "each vertex moves perpendicularly", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 46, "onto the line: the gap closes between", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 28, "them, nothing is welded", size=12, color=DIM_TEXT)

    # (c) a corner: two lines, their crossing.
    f, x = panel(2, "(c) a corner")
    f = mapper(x + 34, H - 92, 96, 0, 0)
    Q = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    R = [(1.12, 0.0), (2.2, 0.0), (2.2, 1.0), (1.12, 1.0)]
    U = [(0.0, 1.12), (1.0, 1.12), (1.0, 2.2), (0.0, 2.2)]
    l1 = average_line(Q[1], Q[2], R[3], R[0])
    l2 = average_line(Q[2], Q[3], U[0], U[1])
    x_point = crossing(l1, l2)
    svg.poly([f(p) for p in Q], SPRINGL_A)
    svg.poly([f(p) for p in R], SPRINGL_B)
    svg.poly([f(p) for p in U], SPRINGL_C)
    for l in (l1, l2):
        direction, origin = l
        svg.line(f(add(x_point, mul(direction, -1.0))), f(add(x_point, mul(direction, 1.0))), LINE, 2, dash="7 5")
    for p in (Q[2], R[3], U[1]):
        move(svg, f, p, x_point)
        svg.dot(f(p), TEXT, 3)
    svg.dot(f(x_point), MOVE, 5)
    svg.text(x + 14, H - 64, "two open edges, two partners, two lines:", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 46, "the three corners meet where they cross", size=12, color=DIM_TEXT)

    # (d) cut back a fold.
    f, x = panel(3, "(d) cut back a fold")
    f = mapper(x + 18, H - 132, 140, 0.0, 0.0)
    Aw = [(0.0, -0.1), (1.6, -0.1), (1.6, 1.35), (0.0, 1.35)]   # neighbor, its open edge at x = 1.6
    C = [(0.55, 0.3), (0.9, 0.3), (0.9, 0.9), (0.55, 0.9)]      # thin springl over it, open edge at x = 0.55
    lc = average_line(C[3], C[0], Aw[1], Aw[2])
    full_x = project(C[0], lc)[0]
    half_x = C[0][0] + 0.5 * (full_x - C[0][0])
    svg.poly([f(p) for p in Aw], SPRINGL_B, opacity=0.65)
    open_edge(svg, f, Aw[1], Aw[2], arrow=False)
    svg.poly([f(p) for p in C], SPRINGL_A)
    svg.line(f((full_x, -0.05)), f((full_x, 1.3)), LINE, 2, dash="7 5")
    svg.poly([f((C[1][0], 0.45)), f((full_x, 0.45)), f((full_x, 0.75)), f((C[1][0], 0.75))], MARKED, MARKED, 2, opacity=0.35)
    svg.poly([f((half_x, 0.3)), f(C[1]), f(C[2]), f((half_x, 0.9))], NEW, NEW, 2, opacity=0.25)
    move(svg, f, (C[0][0], 0.6), (half_x, 0.6))
    svg.text(f((full_x, 1.3))[0] + 6, f((full_x, 1.3))[1] + 12, "average line", size=12, color=LINE)
    svg.text(f((0.08, 0.0))[0], f((0, 1.12))[1], "full: past C's edge, turned over", size=12, color=MARKED)
    svg.text(f((0.55, 0.0))[0], f((0, 0.12))[1], "half: kept", size=12, color=NEW)
    svg.text(f((0.25, 0.6))[0], f((0.25, 0.6))[1] + 4, "A", size=15, anchor="middle")
    svg.text(f((0.62, 0.95))[0], f((0.62, 0.95))[1], "C", size=15, anchor="middle")
    svg.text(x + 14, H - 64, "a move that folds is halved, then", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 46, "quartered, then undone; overlaps", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 28, "are allowed", size=12, color=DIM_TEXT)
    svg.save("sticky-snapping.svg")


# --------------------------------------------------------------------------------------------- zippering

def figure_zipper():
    W, H = 1140, 420
    svg = Svg(W, H)
    pw, gap = 364, 14
    # After snapping: A's right edge at x = 1, from y = 0 to 2; B1 and B2 stacked on its right, welded to each other.
    a, b, c = (1.0, 0.0), (1.0, 2.0), (0.0, 1.0)          # A as two triangles: (a, b, c) holds the long edge a -> b
    A_left = [(0.0, 0.0), a, c]
    top = (0.0, 2.0)
    v = (1.0, 1.0)                                         # where B1 and B2 meet, on A's edge
    B1 = [(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), v]
    B2 = [v, (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]

    def panel(i, title):
        x = 10 + i * (pw + gap)
        svg.panel(x, 10, pw, H - 20, title)
        return mapper(x + 60, H - 86, 118, 0, 0), x

    def draw_A(f, split):
        svg.poly([f(p) for p in A_left], SPRINGL_A)
        svg.poly([f(c), f(b), f(top)], SPRINGL_A)
        if split:
            svg.poly([f(a), f(v), f(c)], SPRINGL_A)
            svg.poly([f(v), f(b), f(c)], SPRINGL_A)
            svg.line(f(v), f(c), NEW, 2.2)
        else:
            svg.poly([f(a), f(b), f(c)], SPRINGL_A)

    def draw_B(f, offset):
        for Q in (B1, B2):
            svg.poly([f((p[0] + offset, p[1])) for p in Q], SPRINGL_B)

    # (a) T-junction.
    f, x = panel(0, "(a) T-junction after snapping")
    off = 0.07  # drawn apart a little so both sides of the seam show
    draw_A(f, False)
    draw_B(f, off)
    open_edge(svg, f, a, b)
    open_edge(svg, f, (1.0 + off, 2.0), (1.0 + off, 1.0))
    open_edge(svg, f, (1.0 + off, 1.0), (1.0 + off, 0.0))
    svg.dot(f((1.0 + off, 1.0)), MOVE, 5)
    svg.text(f((1.0 + off, 1.0))[0] + 10, f(v)[1] - 8, "v", size=14, color=MOVE)
    for p, name, dx, dy in ((a, "a", -16, 14), (b, "b", -16, -6), (c, "c", -16, 4)):
        svg.text(f(p)[0] + dx, f(p)[1] + dy, name, size=13, color=DIM_TEXT)
    svg.text(f((0.45, 1.0))[0], f((0.45, 1.0))[1] + 4, "A", size=15, anchor="middle")
    svg.text(f((1.55, 0.5))[0], f((1.55, 0.5))[1], "B1", size=15, anchor="middle")
    svg.text(f((1.55, 1.5))[0], f((1.55, 1.5))[1], "B2", size=15, anchor="middle")
    svg.text(x + 14, H - 46, "A's edge a b has no single partner:", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 28, "B1 and B2 each cover half of it", size=12, color=DIM_TEXT)

    # (b) split at v.
    f, x = panel(1, "(b) split a b at v")
    draw_A(f, True)
    draw_B(f, off)
    svg.line(f(a), f(v), NEW, 3)
    svg.line(f(v), f(b), NEW, 3)
    svg.dot(f(v), MOVE, 5)
    move(svg, f, (1.0 + off, 1.0), v)
    svg.text(f(v)[0] - 12, f(v)[1] - 10, "v", size=14, color=MOVE, anchor="end")
    svg.text(x + 14, H - 64, "(a, b, c) becomes (a, v, c) and (v, b, c);", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 46, "v moves halfway onto the edge and is now", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 28, "a corner of A, B1 and B2", size=12, color=DIM_TEXT)

    # (c) zip the far ends.
    f, x = panel(2, "(c) zip the far ends")
    draw_A(f, True)
    draw_B(f, 0.0)
    for p in (a, b):
        move(svg, f, (1.0 + off, p[1]), p)
    svg.line(f(a), f(v), NEW, 3)
    svg.line(f(v), f(b), NEW, 3)
    for p in (a, v, b):
        svg.dot(f(p), NEW, 4.5)
    svg.text(f((0.3, 1.45))[0], f((0.3, 1.45))[1] + 4, "A", size=15, anchor="middle")
    svg.text(f((1.55, 0.5))[0], f((1.55, 0.5))[1], "B1", size=15, anchor="middle")
    svg.text(f((1.55, 1.5))[0], f((1.55, 1.5))[1], "B2", size=15, anchor="middle")
    svg.text(x + 14, H - 64, "edges leaving v alongside each other", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 46, "have their far ends merged: the seam is", size=12, color=DIM_TEXT)
    svg.text(x + 14, H - 28, "shared edges, one region", size=12, color=DIM_TEXT)
    svg.save("sticky-zipper.svg")


# --------------------------------------------------------------------------------------------- holes

def inside_polygon(poly, p):
    result = False
    for i, a in enumerate(poly):
        b = poly[i - 1]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            result = not result
    return result


def segment_distance(p, a, b):
    ab = sub(b, a)
    t = max(0.0, min(1.0, dot(sub(p, a), ab) / dot(ab, ab)))
    return norm(sub(add(a, mul(ab, t)), p))


def triangulate_hole(ring, lloyd=4):
    """The fill of a counterclockwise hole, as FillHoles and TriangulatePolygon: points and triangles."""
    n = len(ring)
    edges = [(ring[i], ring[(i + 1) % n]) for i in range(n)]
    L = sum(norm(sub(b, a)) for a, b in edges) / n
    gap = lambda q: min(segment_distance(q, a, b) for a, b in edges)
    pts = list(ring)
    orient = lambda i, j, k: cross(sub(pts[j], pts[i]), sub(pts[k], pts[i]))
    if 0.5 * sum(cross(a, b) for a, b in edges) > 2.0 * (math.sqrt(3.0) / 4.0) * L * L:  # interior points, hexagonal
        lo, hi = [min(q[k] for q in ring) for k in (0, 1)], [max(q[k] for q in ring) for k in (0, 1)]
        dy, row = L * math.sqrt(3.0) / 2.0, 0
        y = lo[1] + 0.5 * dy
        while y < hi[1]:
            x = lo[0] + (0.5 * L if row % 2 else 0.0)
            while x < hi[0]:
                if inside_polygon(ring, (x, y)) and gap((x, y)) >= 0.5 * L:
                    pts.append((x, y))
                x += L
            y, row = y + dy, row + 1
    # Ear clipping, then each interior point splits the triangle that holds it.
    left, tris = list(range(n)), []
    while len(left) > 3:
        for i in range(len(left)):
            a, b, c = left[i - 1], left[i], left[(i + 1) % len(left)]
            if orient(a, b, c) > 1e-14 and not any(
                    orient(a, b, q) >= 0 and orient(b, c, q) >= 0 and orient(c, a, q) >= 0 for q in left if q not in (a, b, c)):
                tris.append((a, b, c))
                left.pop(i)
                break
        else:
            raise ValueError("not a simple polygon")
    tris.append(tuple(left))
    for i in range(n, len(pts)):
        t = next(t for t, (a, b, c) in enumerate(tris) if min(orient(a, b, i), orient(b, c, i), orient(c, a, i)) > 1e-9)
        a, b, c = tris[t]
        tris[t] = (a, b, i)
        tris += [(b, c, i), (c, a, i)]

    def in_circle(a, b, c, d):
        m = [(pts[q][0] - pts[d][0], pts[q][1] - pts[d][1]) for q in (a, b, c)]
        return sum(dot(m[i], m[i]) * cross(m[(i + 1) % 3], m[(i + 2) % 3]) for i in range(3)) > 1e-12

    def flip_all():
        changed = True
        while changed:
            changed, across = False, {}
            for t, tri in enumerate(tris):
                for k in range(3):
                    across[(tri[k], tri[(k + 1) % 3])] = (t, tri[(k + 2) % 3])
            for (x, y), (t1, c) in across.items():
                if x > y or (y, x) not in across:
                    continue
                t2, d = across[(y, x)]
                if in_circle(x, y, c, d) and orient(x, d, c) > 1e-14 and orient(d, y, c) > 1e-14:
                    tris[t1], tris[t2], changed = (x, d, c), (d, y, c), True
                    break

    flip_all()
    for _ in range(lloyd):  # interior points move to the area-weighted centroid of their triangles
        moved = {}
        for i in range(n, len(pts)):
            total, area = (0.0, 0.0), 0.0
            for a, b, c in (t for t in tris if i in t):
                A = 0.5 * orient(a, b, c)
                total, area = add(total, mul(add(add(pts[a], pts[b]), pts[c]), A / 3.0)), area + A
            q = mul(total, 1.0 / area)
            if inside_polygon(ring, q) and gap(q) >= 0.35 * L:
                moved[i] = q
        for i, q in moved.items():
            pts[i] = q
        assert all(orient(*t) > 1e-14 for t in tris)
        flip_all()
    return pts, tris


def triangle_samples(a, b, c, spacing):
    """One sample in the middle of each of S^2 equal triangles, as IsoCoverage3D::sample."""
    S = max(1, math.ceil(max(norm(sub(a, b)), norm(sub(b, c)), norm(sub(c, a))) / spacing))
    for i in range(S):
        for j in range(S - i):
            for third in ((1 / 3, 2 / 3) if i + j + 1 < S else (1 / 3,)):
                yield add(a, add(mul(sub(b, a), (i + third) / S), mul(sub(c, a), (j + third) / S)))


def figure_holes():
    W, H = 1140, 440
    svg = Svg(W, H)
    pw, gap = 364, 14

    def panel(i, title):
        x = 10 + i * (pw + gap)
        svg.panel(x, 10, pw, H - 20, title)
        return x

    def notes(x, lines):
        for i, s in enumerate(lines):
            svg.text(x + 14, H - 28 - 18 * (len(lines) - 1 - i), s, size=12, color=DIM_TEXT)

    # (a) A planar hole filled.
    x = panel(0, "(a) planar hole: fill it")
    f = mapper(x + pw / 2, 198, 78, 0, 0)
    radii = (1.40, 1.55, 1.42, 1.30, 1.48, 1.58, 1.45, 1.35, 1.52, 1.40, 1.33, 1.50, 1.56, 1.38)
    ring = [(r * math.cos(2 * math.pi * k / len(radii)), r * math.sin(2 * math.pi * k / len(radii))) for k, r in enumerate(radii)]
    outer = [mul(p, 1.95 / norm(p)) for p in ring]
    for k in range(len(ring)):
        j = (k + 1) % len(ring)
        svg.poly([f(ring[k]), f(outer[k]), f(outer[j])], SPRINGL_A)
        svg.poly([f(ring[k]), f(outer[j]), f(ring[j])], SPRINGL_A)
    pts, tris = triangulate_hole(ring)
    for t in tris:
        svg.poly([f(pts[i]) for i in t], NEW, stroke=NEW, width=1.6, opacity=0.22)
    for k in range(len(ring)):  # the mesh lies to the left of its open edges, so they run clockwise around the hole
        open_edge(svg, f, ring[(k + 1) % len(ring)], ring[k])
    for q in pts[len(ring):]:
        svg.dot(f(q), NEW, 5)
    notes(x, ("constrained Delaunay; interior points relaxed", "toward a centroidal Voronoi layout; the fill", "shares the rim's vertexes"))

    # (b) The exposure check, in cross section: a sheet thinner than the reach.
    x = panel(1, "(b) what still shows?")
    reach, half, width = 1.0, 0.3, 4.4
    scale = 72
    f = mapper(x + (pw - width * scale) / 2, 200, scale, 0, 0)
    svg.poly([f((0, half)), f((width, half)), f((width, -half)), f((0, -half))], WIRE, stroke=WIRE, opacity=0.18, dash="5 4")
    top = [((0.0, half + 0.10), (1.65, half + 0.05)), ((2.75, half - 0.06), (width, half + 0.08))]  # facing up
    bottom = [((0.0, -half - 0.06), (2.1, -half + 0.05)), ((2.1, -half + 0.05), (width, -half - 0.08))]  # facing down
    for a, b in top:
        svg.line(f(a), f(b), SPRINGL_A, 6)
    for a, b in bottom:
        svg.line(f(a), f(b), SPRINGL_B, 6)

    def crosses(p, seg):
        (a, b) = seg
        if not min(a[0], b[0]) <= p[0] <= max(a[0], b[0]):
            return False
        y = a[1] + (b[1] - a[1]) * (p[0] - a[0]) / (b[0] - a[0])
        return abs(y - p[1]) <= reach

    samples = [((k + 0.5) * 0.25, half) for k in range(int(width / 0.25))]
    exposed = [p for p in samples if not any(crosses(p, s) for s in top)]
    assert exposed and all(any(crosses(p, s) for s in bottom) for p in exposed)  # only the facing rule exposes them
    covered = [p for p in samples if p not in exposed]
    shown = (covered[2], exposed[len(exposed) // 2])
    for p in shown:
        color = NEW if p in covered else MARKED
        svg.line(f((p[0], p[1] - reach)), f((p[0], p[1] + reach)), color, 1.6, dash="4 4")
    for p in samples:
        svg.dot(f(p), MARKED if p in exposed else NEW, 4.5)
    svg.text(f((shown[0][0], 0))[0], f((0, half + reach))[1] - 10, "covered", size=13, color=NEW, anchor="middle")
    svg.text(f((shown[1][0], 0))[0], f((0, half + reach))[1] - 10, "exposed", size=13, color=MARKED, anchor="middle")
    svg.text(f((width, 0))[0], f((0, half + 0.08))[1] - 14, "mesh, facing up", size=12, color=DIM_TEXT, anchor="end")
    svg.text(f((width, 0))[0], f((0, -half - 0.08))[1] + 24, "mesh, facing down", size=12, color=DIM_TEXT, anchor="end")
    svg.text(f((width, 0))[0] - 6, f((0, 0))[1] + 4, "inside", size=12, color=DIM_TEXT, anchor="end")
    notes(x, ("a triangle facing the sample's way must cross", "its normal line within the reach (dashed): the far", "side of the sheet does not count"))

    # (c) A hole that cannot be filled, patched.
    x = panel(2, "(c) anything left: patch it")
    size, cell = 4.0, 0.5
    f = mapper(x + (pw - size * 70) / 2, 336, 70, 0, 0)
    hole = [(0.85, 1.0), (2.1, 0.75), (3.2, 1.1), (3.3, 2.7), (2.2, 3.25), (0.95, 2.95)]
    island = [(1.6, 1.65), (2.45, 1.55), (2.6, 2.3), (1.75, 2.4)]
    svg.poly([f((0, 0)), f((size, 0)), f((size, size)), f((0, size))], SPRINGL_A)
    svg.poly([f(p) for p in hole], PANEL, stroke=OPEN, width=3)
    iso = []
    count = int(size / cell)
    for j in range(count):
        for i in range(count):
            a, b = (i * cell, j * cell), ((i + 1) * cell, j * cell)
            c, d = (b[0], b[1] + cell), (a[0], a[1] + cell)
            iso += [(a, b, c), (a, c, d)]
    is_exposed = lambda p: inside_polygon(hole, p) and not inside_polygon(island, p)
    svg.poly([f(p) for p in island], SPRINGL_B, stroke=OPEN, width=3)
    patch = [t for t in iso if any(is_exposed(p) for p in triangle_samples(*t, 0.25))]
    for t in patch:
        svg.poly([f(p) for p in t], NEW, stroke=NEW, width=1.4, opacity=0.22)
    for t in patch:
        for p in triangle_samples(*t, 0.25):
            if is_exposed(p):
                svg.dot(f(p), MARKED, 2.8)
    svg.poly([f(p) for p in hole], "none", stroke=OPEN, width=3)
    svg.poly([f(p) for p in island], "none", stroke=OPEN, width=3)
    notes(x, ("iso-surface triangles under exposed samples (red)", "are copied (green); they overlap the mesh"))
    svg.save("sticky-holes.svg")


if __name__ == "__main__":
    figure_welding()
    figure_snapping()
    figure_zipper()
    figure_holes()
