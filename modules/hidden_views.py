# [PATCH19] A roof is not painted on the road: in the orthophoto's texturing (texrecon in nadir mode) a photo in which a
# roof or a wall stands between a face of the 2.5D mesh and the camera is left out of that face, wherever a photo that
# sees the face is left (HikeAndMap/mvs-texturing, PATCH19 v6).
#
# texrecon's own visibility test kept such a photo with a tiny weight; once the vehicle filter (PATCH7) and the wire
# filter (PATCH8) had left out the photos that see the road, it could still paint it: on Alfonso Tabora a corrugated roof
# on a road across a drainage grate, a red roof on a kerb. texrecon now follows the ray from the face to the camera
# through every crossing with the mesh; the photo counts as hidden when a crossing lies 1.5 m or more above the face, and
# it leaves out those photos before the survey, vehicle and wire filters choose. Only faces within 1 m of the ground are
# tried - roads, yards, kerbs, the foot of a wall: tried everywhere (v5), the crowns of trees hid each other and the
# texture patches of Pityer more than doubled; on the ground only (v6) they rose 42 %, and on Alfonso the roofs left the
# road and the kerb.
#
# The ground comes from here: the ground grid PATCH8 makes with PDAL's simple morphological filter
# (wire_ground.ground_grid, wire_masks_ground.tif next to the NVM), its gaps under buildings filled from around them, as a
# HAMGRD01 grid texrecon reads with --ground_grid: "HAMGRD01", int32 nx, int32 ny, float64 west, float64 north,
# float64 cell, then nx * ny float32 heights, the northern row first, in the mesh's coordinates. Without it texrecon tries
# only the faces within 30 deg of level.

import os
import struct

import numpy as np

from modules import wire_ground

GRID_FILE = "patch19_ground_grid.bin"
MAGIC = b"HAMGRD01"


def filled_grid(tif):
    """(heights, west, north, cell) of a ground grid GeoTIFF written by wire_ground.ground_grid, its gaps filled the same
    way; None when it holds fewer than 4 cells with ground."""
    import rasterio
    from rasterio.fill import fillnodata
    with rasterio.open(tif) as src:
        z = src.read(1).astype(np.float32)
        t = src.transform
        nodata = src.nodata if src.nodata is not None else wire_ground.NODATA
    valid = (z != nodata) & np.isfinite(z)
    if valid.sum() < 4:
        return None
    filled = fillnodata(z, mask=valid.astype(np.uint8), max_search_distance=wire_ground.GROUND_FILL / abs(t.a),
                        smoothing_iterations=0)
    filled[~np.isfinite(filled) | (filled == nodata)] = float(np.median(z[valid]))
    return filled.astype(np.float32), float(t.c), float(t.f), float(t.a)


def write_ground_grid(out_file, point_cloud, ground_tif, smrf, log):
    """Write the HAMGRD01 ground grid for texrecon (out_file). Uses PATCH8's ground_tif when it is newer than the point
    cloud, else makes it with PDAL. Returns True when written."""
    if not (os.path.isfile(ground_tif) and os.path.isfile(point_cloud) and os.path.getmtime(ground_tif) >= os.path.getmtime(point_cloud)):
        made = wire_ground.ground_grid(point_cloud, ground_tif, smrf, log)
        if made is None:
            log.WARNING("[PATCH19] No ground found in %s: only faces within 30 deg of level lose the photos a roof hides" % point_cloud)
            return False
    grid = filled_grid(ground_tif)
    if grid is None:
        log.WARNING("[PATCH19] The ground grid %s holds no ground: only faces within 30 deg of level lose the photos a roof hides" % ground_tif)
        return False
    z, west, north, cell = grid
    with open(out_file, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<iiddd", z.shape[1], z.shape[0], west, north, cell))
        f.write(np.ascontiguousarray(z, dtype="<f4").tobytes())
    log.INFO("[PATCH19] Ground grid for the photos a roof hides: %d x %d cells of %.1f m (%s)" % (z.shape[1], z.shape[0], cell, out_file))
    return True
