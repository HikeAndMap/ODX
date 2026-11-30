"""
[PATCH17] Where the pieces of a dense point cloud made in pieces ([PATCH16], pc-tile-from-photos, or after running out of
memory) meet: odm_report/pc_pieces.gpkg, with two layers that open in QGIS with their own style:

    joins   red lines where two pieces meet - where a join may show in the point cloud, the mesh and the orthophoto
    pieces  the outline of each piece (the ground its points cover), thin dark red, no fill

The outline of a piece is traced from its own points (scene_NNNN_dense_dense_filtered.ply in the openmvs folder) on a grid
of CELL metres, so a piece that holds no points somewhere (water, a gap in the photos) shows that too. The point clouds are
read in chunks: a piece of hundreds of millions of points needs only a few hundred MB here.

Also runs on its own, for a task that was made in pieces before this patch (its piece files are still in the node's task
folder unless optimize-disk-space was on), inside the node container:

    cd /code && python3 -m modules.pc_pieces /var/www/data/<task uuid>
"""
import glob
import os
import re
import sqlite3

import numpy as np

PIECES_FILE = "pc_pieces.gpkg"
PIECE_GLOB = "scene_[0-9][0-9][0-9][0-9]_dense_dense_filtered.ply"
CELL = 0.5               # metres per grid cell of the outlines
CLOSE_CELLS = 5          # gaps up to this many cells between points are closed (2.5 m)
MIN_PART_M2 = 25.0       # smaller loose bits of a piece are left out
MIN_HOLE_M2 = 100.0      # smaller holes in a piece are filled
MIN_JOIN_M = 2.0         # shorter bits of join line are left out
MAX_CELLS = 400_000_000  # the grid grows its cells beyond this (a stray point far away)
CHUNK = 10_000_000       # points read at a time

PLY_TYPES = {
    'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
    'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
    'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
    'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
}


def piece_number(path):
    m = re.search(r"scene_(\d{4})_dense", os.path.basename(path))
    return int(m.group(1)) if m else -1


def read_ply_header(path):
    """(vertex count, numpy dtype of a vertex, byte offset of the vertex data) of a binary little-endian PLY whose first
    element is the vertices. Raises ValueError for anything else."""
    with open(path, "rb") as f:
        head = f.read(65536)
    end = head.find(b"end_header")
    if end < 0:
        raise ValueError("no end_header in %s" % path)
    offset = head.index(b"\n", end) + 1
    lines = head[:end].decode("ascii", "replace").splitlines()
    if not any(l.strip() == "format binary_little_endian 1.0" for l in lines):
        raise ValueError("%s is not a binary little-endian PLY" % path)
    count, fields, element = None, [], None
    for l in lines:
        p = l.split()
        if not p:
            continue
        if p[0] == "element":
            element = p[1]
            if element == "vertex":
                count = int(p[2])
            elif count is None:
                raise ValueError("%s: the vertices are not the first element" % path)
        elif p[0] == "property" and element == "vertex":
            if p[1] == "list":
                raise ValueError("%s: a list property in the vertices" % path)
            fields.append((p[2], "<" + PLY_TYPES[p[1]]))
    if count is None or "x" not in dict(fields) or "y" not in dict(fields):
        raise ValueError("%s has no x/y vertices" % path)
    return count, np.dtype(fields), offset


def _vertices(path):
    count, dtype, offset = read_ply_header(path)
    if count == 0:
        return None
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(count,))


def bounds_of(path):
    """(points, x0, y0, x1, y1) of a piece in scene coordinates; points 0 when it is empty."""
    v = _vertices(path)
    if v is None:
        return 0, 0.0, 0.0, 0.0, 0.0
    x0 = y0 = np.inf
    x1 = y1 = -np.inf
    for i in range(0, len(v), CHUNK):
        c = v[i:i + CHUNK]
        x, y = c["x"], c["y"]
        x0, x1 = min(x0, float(x.min())), max(x1, float(x.max()))
        y0, y1 = min(y0, float(y.min())), max(y1, float(y.max()))
    return len(v), x0, y0, x1, y1


def occupancy(path, x0, y1, nx, ny, cell):
    """Grid (row 0 = north) of the cells a piece's points fall in."""
    grid = np.zeros((ny, nx), dtype=np.uint8)
    v = _vertices(path)
    if v is None:
        return grid
    for i in range(0, len(v), CHUNK):
        c = v[i:i + CHUNK]
        col = np.clip(((c["x"].astype(np.float64) - x0) / cell).astype(np.int64), 0, nx - 1)
        row = np.clip(((y1 - c["y"].astype(np.float64)) / cell).astype(np.int64), 0, ny - 1)
        grid[row, col] = 1
    return grid


def outline(grid, x0, y1, cell, off_x=0.0, off_y=0.0):
    """The ground a piece covers, as a shapely (Multi)Polygon in scene coordinates plus the offset."""
    import cv2
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_CELLS, CLOSE_CELLS))
    closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, k)
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None

    def ring(c):
        pts = c.reshape(-1, 2).astype(np.float64)
        # cell centres; the half cell is given back by the buffer below
        return [(x0 + off_x + (px + 0.5) * cell, y1 + off_y - (py + 0.5) * cell) for px, py in pts]

    polys = []
    h = hierarchy[0]
    for i, c in enumerate(contours):
        if h[i][3] != -1 or len(c) < 3:
            continue  # holes are taken with their outer ring
        holes = []
        j = h[i][2]
        while j != -1:
            if len(contours[j]) >= 3:
                hole = Polygon(ring(contours[j]))
                if hole.area >= MIN_HOLE_M2:
                    holes.append(hole.exterior.coords)
            j = h[j][0]
        p = Polygon(ring(c), holes)
        if not p.is_valid:
            p = p.buffer(0)
        if p.area >= MIN_PART_M2:
            polys.append(p)
    if not polys:
        return None
    return unary_union(polys).buffer(cell / 2.0, join_style=2).simplify(cell / 2.0)


def joins(pieces, cell):
    """[(a, b, line)]: where piece a's outline runs along piece b."""
    from shapely.ops import linemerge
    from shapely.geometry import LineString, MultiLineString

    out = []
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            (na, pa), (nb, pb) = pieces[i], pieces[j]
            if not pa.buffer(2 * cell).intersects(pb):
                continue
            seam = pa.boundary.intersection(pb.buffer(2 * cell))
            lines = [g for g in getattr(seam, "geoms", [seam]) if isinstance(g, (LineString, MultiLineString))]
            parts = []
            for g in lines:
                parts.extend(getattr(g, "geoms", [g]))
            if not parts:
                continue
            merged = linemerge(parts)
            merged = [g for g in getattr(merged, "geoms", [merged]) if g.length >= MIN_JOIN_M]
            if merged:
                out.append((na, nb, MultiLineString(merged)))
    return out


def compute(ply_files, off_x=0.0, off_y=0.0, cell=CELL):
    """([(piece, points, outline)], [(a, b, join line)]) of the given piece files, in scene coordinates plus the offset."""
    files = sorted(ply_files, key=piece_number)
    info = [(f, bounds_of(f)) for f in files]
    info = [(f, b) for f, b in info if b[0] > 0]
    if not info:
        return [], []
    x0 = min(b[1] for _, b in info) - 3 * cell
    y0 = min(b[2] for _, b in info) - 3 * cell
    x1 = max(b[3] for _, b in info) + 3 * cell
    y1 = max(b[4] for _, b in info) + 3 * cell
    while ((x1 - x0) / cell) * ((y1 - y0) / cell) > MAX_CELLS:
        cell *= 2
    nx = int(np.ceil((x1 - x0) / cell)) + 1
    ny = int(np.ceil((y1 - y0) / cell)) + 1

    pieces = []
    for f, b in info:
        shape = outline(occupancy(f, x0, y1, nx, ny, cell), x0, y1, cell, off_x, off_y)
        if shape is not None and not shape.is_empty:
            pieces.append((piece_number(f), b[0], shape))
    return pieces, joins([(n, s) for n, _, s in pieces], cell)


QML_JOINS = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28.0" styleCategories="Symbology">
 <renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0" forceraster="0">
  <symbols>
   <symbol type="line" name="0" alpha="1" clip_to_extent="1" force_rhr="0">
    <layer class="SimpleLine" enabled="1" locked="0" pass="0">
     <Option type="Map">
      <Option name="line_color" type="QString" value="255,0,0,255"/>
      <Option name="line_style" type="QString" value="solid"/>
      <Option name="line_width" type="QString" value="0.8"/>
      <Option name="line_width_unit" type="QString" value="MM"/>
      <Option name="capstyle" type="QString" value="round"/>
      <Option name="joinstyle" type="QString" value="round"/>
     </Option>
     <prop k="line_color" v="255,0,0,255"/>
     <prop k="line_style" v="solid"/>
     <prop k="line_width" v="0.8"/>
     <prop k="line_width_unit" v="MM"/>
    </layer>
   </symbol>
  </symbols>
 </renderer-v2>
</qgis>
"""

QML_PIECES = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28.0" styleCategories="Symbology">
 <renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0" forceraster="0">
  <symbols>
   <symbol type="fill" name="0" alpha="1" clip_to_extent="1" force_rhr="0">
    <layer class="SimpleFill" enabled="1" locked="0" pass="0">
     <Option type="Map">
      <Option name="color" type="QString" value="0,0,0,0"/>
      <Option name="style" type="QString" value="no"/>
      <Option name="outline_color" type="QString" value="140,0,0,255"/>
      <Option name="outline_style" type="QString" value="dash"/>
      <Option name="outline_width" type="QString" value="0.3"/>
      <Option name="outline_width_unit" type="QString" value="MM"/>
     </Option>
     <prop k="color" v="0,0,0,0"/>
     <prop k="style" v="no"/>
     <prop k="outline_color" v="140,0,0,255"/>
     <prop k="outline_style" v="dash"/>
     <prop k="outline_width" v="0.3"/>
     <prop k="outline_width_unit" v="MM"/>
    </layer>
   </symbol>
  </symbols>
 </renderer-v2>
</qgis>
"""


def add_qgis_styles(gpkg, styles):
    """Default QGIS styles in the GeoPackage (the layer_styles table QGIS itself writes): {layer: qml}."""
    con = sqlite3.connect(gpkg)
    try:
        con.execute("""CREATE TABLE IF NOT EXISTS layer_styles (
            id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT(256), f_table_schema TEXT(256),
            f_table_name TEXT(256), f_geometry_column TEXT(256), styleName TEXT(30), styleQML TEXT, styleSLD TEXT,
            useAsDefault BOOLEAN, description TEXT, owner TEXT(30), ui TEXT(30),
            update_time DATETIME DEFAULT CURRENT_TIMESTAMP)""")
        con.execute("INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier) VALUES "
                    "('layer_styles', 'attributes', 'layer_styles')")
        for layer, qml in styles.items():
            row = con.execute("SELECT column_name FROM gpkg_geometry_columns WHERE table_name = ?", (layer,)).fetchone()
            geom = row[0] if row else "geom"
            con.execute("DELETE FROM layer_styles WHERE f_table_name = ?", (layer,))
            con.execute("INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name, f_geometry_column, "
                        "styleName, styleQML, styleSLD, useAsDefault, description, owner, ui) "
                        "VALUES ('', '', ?, ?, ?, ?, '', 1, '[PATCH17]', '', NULL)", (layer, geom, layer, qml))
        con.commit()
    finally:
        con.close()


def write_gpkg(output_file, pieces, seams, proj4):
    import fiona
    import fiona.crs
    from shapely.geometry import mapping

    if os.path.exists(output_file):
        os.remove(output_file)
    crs = fiona.crs.from_string(proj4)
    with fiona.open(output_file, "w", driver="GPKG", layer="joins", crs=crs,
                    schema={"geometry": "MultiLineString", "properties": {"pieces": "str", "length_m": "float"}}) as out:
        for a, b, line in seams:
            out.write({"geometry": mapping(line), "properties": {"pieces": "%d | %d" % (a, b), "length_m": round(line.length, 1)}})
    with fiona.open(output_file, "w", driver="GPKG", layer="pieces", crs=crs,
                    schema={"geometry": "MultiPolygon", "properties": {"piece": "int", "points": "int", "area_ha": "float"}}) as out:
        for n, points, shape in pieces:
            geom = mapping(shape)
            if geom["type"] == "Polygon":
                geom = {"type": "MultiPolygon", "coordinates": [geom["coordinates"]]}
            out.write({"geometry": geom, "properties": {"piece": n, "points": int(points), "area_ha": round(shape.area / 10000.0, 3)}})
    add_qgis_styles(output_file, {"joins": QML_JOINS, "pieces": QML_PIECES})


def write_pieces(ply_files, output_file, georef, log):
    """Writes odm_report/pc_pieces.gpkg for the piece files of the dense point cloud. :return the number of pieces"""
    import time
    started = time.time()
    if georef is None:
        log.WARNING("[PATCH17] The task has no coordinate system: the outlines of the point cloud pieces are not written")
        return 0
    pieces, seams = compute(ply_files, georef.utm_east_offset, georef.utm_north_offset)
    if not pieces:
        log.WARNING("[PATCH17] No piece of the point cloud has points: no outlines written")
        return 0
    folder = os.path.dirname(output_file)
    if folder and not os.path.isdir(folder):
        os.makedirs(folder)
    write_gpkg(output_file, pieces, seams, georef.proj4())
    log.INFO("[PATCH17] Point cloud pieces: %d, %d joins of %.0f m together (red lines), written to %s, took %.0f s"
             % (len(pieces), len(seams), sum(l.length for _, _, l in seams), output_file, time.time() - started))
    return len(pieces)


def main(argv):
    import sys
    if len(argv) != 2:
        print("Usage: python3 -m modules.pc_pieces <task folder, e.g. /var/www/data/<uuid>>")
        return 1
    task = argv[1]
    from modules import log
    from modules.types import ODM_GeoRef
    files = glob.glob(os.path.join(task, "openmvs", PIECE_GLOB))
    if not files:
        print("No piece files (%s) in %s: this task was made in one piece, or its files were removed" % (PIECE_GLOB, os.path.join(task, "openmvs")))
        return 1
    georef = ODM_GeoRef.FromCoordsFile(os.path.join(task, "odm_georeferencing", "coords.txt"))
    n = write_pieces(files, os.path.join(task, "odm_report", PIECES_FILE), georef, log)
    return 0 if n else 1


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv))
