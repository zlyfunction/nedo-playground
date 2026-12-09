"""Procedural geometry for the NeDO demo scenes.

* glyph_tets():    a Google Sans glyph -> cleaned outline -> quality 2D triangulation -> extruded,
                   conforming tet mesh (3 tets per prism, diagonals ordered by vertex id)
* g_logo_pieces(): the four-colour Google "G" mark as 2D pieces
* extrude_shape(): a 2D piece -> closed, outward-oriented triangle surface (kinematic collider)
"""

import numpy as np
import triangle
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont


# ----------------------------------------------------------------------------- 2D outlines
class _FlattenPen(BasePen):
    """Collect glyph contours as polylines, flattening quadratic/cubic curves."""

    def __init__(self, glyphset, steps=10):
        super().__init__(glyphset)
        self.steps = steps
        self.contours = []
        self.current = []

    def _moveTo(self, p):
        self.current = [p]

    def _lineTo(self, p):
        self.current.append(p)

    def _curveToOne(self, p1, p2, p3):
        p0 = self.current[-1]
        for i in range(1, self.steps + 1):
            t = i / self.steps
            mt = 1 - t
            self.current.append(tuple(
                mt**3 * a + 3 * mt * mt * t * b + 3 * mt * t * t * c + t**3 * d
                for a, b, c, d in zip(p0, p1, p2, p3)))

    def _qCurveToOne(self, p1, p2):
        p0 = self.current[-1]
        for i in range(1, self.steps + 1):
            t = i / self.steps
            mt = 1 - t
            self.current.append(tuple(mt * mt * a + 2 * mt * t * b + t * t * c for a, b, c in zip(p0, p1, p2)))

    def _closePath(self):
        pts = self.current
        if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        if len(pts) >= 3:
            self.contours.append(np.array(pts, dtype=np.float64))
        self.current = []

    _endPath = _closePath


def glyph_contours(font_path, char, steps=10):
    font = TTFont(font_path)
    glyphset = font.getGlyphSet()
    name = font.getBestCmap()[ord(char)]
    pen = _FlattenPen(glyphset, steps)
    glyphset[name].draw(pen)
    advance = font["hmtx"][name][0]
    return pen.contours, advance, font["head"].unitsPerEm


def _resample(contour, spacing):
    """Resample a closed polyline at ~uniform spacing (keeps sharp corners roughly)."""
    closed = np.vstack([contour, contour[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    length = seg.sum()
    n = max(8, int(round(length / spacing)))
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, length, n, endpoint=False)
    x = np.interp(t, s, closed[:, 0])
    y = np.interp(t, s, closed[:, 1])
    return np.stack([x, y], 1)


def clean_outline(contours, feature):
    """Even-odd glyph contours -> shapely (Multi)Polygon with notches closed and spikes removed.

    A morphological close+open at the mesh feature size keeps the elements well shaped: thin
    slits (the "e" terminal nearly touching its bar) and needle tips become proper solid."""
    from shapely.geometry import Polygon
    shape = None
    for c in contours:
        p = Polygon(c).buffer(0)
        shape = p if shape is None else shape.symmetric_difference(p)
    g = feature * 0.35
    shape = shape.buffer(g, join_style="round").buffer(-2 * g, join_style="round").buffer(g, join_style="round")
    return shape


def triangulate_contours(contours, max_area, spacing):
    from shapely.geometry import Polygon
    shape = clean_outline(contours, spacing)
    polys = list(shape.geoms) if hasattr(shape, "geoms") else [shape]
    verts, segs, holes, off = [], [], [], 0
    for poly in polys:
        rings = [np.asarray(poly.exterior.coords)[:-1]]
        for ring in poly.interiors:
            pts = np.asarray(ring.coords)[:-1]
            rings.append(pts)
            holes.append(np.asarray(Polygon(pts).representative_point().coords)[0])
        for ring in rings:
            r = _resample(ring, spacing)
            n = len(r)
            verts.append(r)
            segs.append(np.stack([np.arange(n), (np.arange(n) + 1) % n], 1) + off)
            off += n
    data = {"vertices": np.vstack(verts), "segments": np.vstack(segs)}
    if holes:
        data["holes"] = np.array(holes)
    tri = triangle.triangulate(data, f"pq30a{max_area:.10f}")
    return tri["vertices"], tri["triangles"]


# ----------------------------------------------------------------------------- 3D tets
def extrude_tets(v2, t2, depth, layers):
    """Extrude a 2D triangulation into conforming tets (3 per prism, index-ordered diagonals)."""
    n = len(v2)
    zs = np.linspace(-depth / 2, depth / 2, layers + 1)
    verts = np.concatenate([np.column_stack([v2, np.full(n, z)]) for z in zs])
    tets = []
    tri = np.sort(t2, axis=1)  # a < b < c: diagonals run from lower id (bottom) to higher id (top)
    a, b, c = tri.T
    for k in range(layers):
        lo, hi = k * n, (k + 1) * n
        A, B, C = a + lo, b + lo, c + lo
        A2, B2, C2 = a + hi, b + hi, c + hi
        tets += [np.stack([A, B, C, C2], 1), np.stack([A, B, B2, C2], 1), np.stack([A, A2, B2, C2], 1)]
    tets = np.concatenate(tets)
    return verts, fix_orientation(verts, tets)


def fix_orientation(verts, tets):
    e = verts[tets[:, 1:]] - verts[tets[:, :1]]
    flip = np.linalg.det(e) < 0
    tets = tets.copy()
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return tets


def glyph_tets(font_path, char, height, depth, layers=3, resolution=14):
    """Tet mesh of one glyph, scaled so the font's cap height ~= `height` metres, centred."""
    contours, advance, upm = glyph_contours(font_path, char)
    scale = height / (0.72 * upm)
    contours = [c * scale for c in contours]
    spacing = height / resolution
    v2, t2 = triangulate_contours(contours, max_area=0.6 * spacing * spacing, spacing=spacing)
    verts, tets = extrude_tets(v2, t2, depth, layers)
    centre = (verts.min(0) + verts.max(0)) / 2
    return verts - centre, tets, advance * scale


# ----------------------------------------------------------------------------- Google G mark
G_COLORS = {"blue": "#4285F4", "red": "#EA4335", "yellow": "#FBBC05", "green": "#34A853"}


def g_logo_pieces(radius=1.0, thickness=0.34):
    """The four-colour Google G as shapely polygons: [(colour, polygon)], centred at the origin."""
    from shapely.geometry import Point, Polygon, box

    ring = Point(0, 0).buffer(radius, 128).difference(Point(0, 0).buffer(radius - thickness, 128))

    def sector(a0, a1):
        ang = np.radians(np.linspace(a0, a1, 64))
        pts = np.vstack([[0, 0], np.stack([np.cos(ang), np.sin(ang)], 1) * radius * 1.5])
        return Polygon(pts)

    half = thickness / 2
    bar = box(-0.02 * radius, -half * 0.98, radius, half * 0.98)
    return [
        (G_COLORS["red"], ring.intersection(sector(44, 140))),
        (G_COLORS["yellow"], ring.intersection(sector(140, 218))),
        (G_COLORS["green"], ring.intersection(sector(218, 316))),
        (G_COLORS["blue"], ring.intersection(sector(316, 360)).union(bar.intersection(Point(0, 0).buffer(radius, 128)))),
    ]


def extrude_shape(poly, depth, max_area):
    """Closed, outward-oriented triangle surface of an extruded shapely polygon (no holes)."""
    ext = np.asarray(poly.exterior.coords)[:-1]
    if _signed_area(ext) < 0:
        ext = ext[::-1]
    n = len(ext)
    segs = np.stack([np.arange(n), (np.arange(n) + 1) % n], 1)
    tri = triangle.triangulate({"vertices": ext, "segments": segs}, f"pqa{max_area:.8f}")
    v2, t2 = tri["vertices"], tri["triangles"]
    m = len(v2)
    verts = np.vstack([np.column_stack([v2, np.full(m, depth / 2)]), np.column_stack([v2, np.full(m, -depth / 2)])])
    # boundary loop of the triangulation (triangle may split the input segments)
    e = np.sort(np.concatenate([t2[:, [0, 1]], t2[:, [1, 2]], t2[:, [2, 0]]]), 1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    border = set(map(tuple, uniq[cnt == 1]))
    walls = []
    for f in t2:  # keep the triangles' CCW winding for each border edge -> outward walls
        for i, j in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if (min(i, j), max(i, j)) in border:
                walls += [[i, j + m, j], [i, i + m, j + m]]
    faces = np.vstack([t2, t2[:, ::-1] + m, np.array(walls)])
    return verts, faces


def _signed_area(p):
    return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
