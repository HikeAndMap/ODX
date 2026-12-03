#!/usr/bin/env bash
# PATCH19 test on the server, before a node is built with it: in nadir mode a view in which the mesh hides a face (a roof
# between a road and a slanted camera) is left out where a view that sees the face is left (HikeAndMap/mvs-texturing).
# The same runs also report, for PATCH18, where the colour values lie that keep a texture patch float (inside a face, in
# the ring of one pixel around the faces, or elsewhere). Two steps:
#
#   patch19-test.sh build [commit]        builds texrecon of HikeAndMap/mvs-texturing (default: main) in a throwaway
#                                          Ubuntu 24.04 container - the system of our node image - into /root/patch19
#                                          (15 to 20 minutes; the running nodes are not touched)
#   patch19-test.sh ab <node> <task uuid> textures a finished task of that node with it, in /tmp of the node: without
#                                          PATCH19 (--no_patch19), with it, and without it once more - the yardstick of
#                                          how much texrecon's own photo choice differs between two identical runs (its
#                                          optimisation runs on 16 threads). Prints the PATCH19 and PATCH18 lines, the time
#                                          and memory of every step, how many faces changed photo, and writes the faces
#                                          that changed (with and without PATCH19) to /tmp/patch19-changes.json.gz on the
#                                          server, to look at them next to the photos.
#   patch19-test.sh area <node> <task uuid> <E,N,half> [<E,N,half> ...] [--variant "NAME=texrecon options" ...]
#                                          the same on small squares of a large task (UTM centre and half side in metres):
#                                          its 2.5D mesh cut to the squares plus a margin (so the roofs that hide a road
#                                          stay in), only the photos taken within 120 m of them, textured without and with
#                                          PATCH19 - minutes instead of hours - and once more for every --variant (PATCH19
#                                          on plus those options, e.g. "level45=--patch19_level_angle=45"). Every square is
#                                          drawn from above from every textured model and packed with the photo choice of
#                                          every run (labeling), the cut mesh and the console into /tmp/patch19-area.tar
#                                          on the server.
#
# The task must have run its texturing stage on that node (its files are still there for 14 days). The nodes and their
# tasks are not changed: the test binary and the results stay in /tmp of the node (removed with "ab ... clean" or
# "area <node> <uuid> clean").
set -euo pipefail

OUT=/root/patch19
REPO=https://github.com/HikeAndMap/mvs-texturing.git
MVE_REPO=https://github.com/WebODM/mve.git
MVE_COMMIT=066ff646837ef3f95905af45406391f76d4b266d   # the MVE of ODX's SuperBuild

build() {
    local commit=${1:-main}
    mkdir -p "$OUT"
    rm -f "$OUT/texrecon" "$OUT/commit"
    echo "Building texrecon of mvs-texturing $commit (log: $OUT/build.log)"
    # --network host: on our server a container on Docker's own network cannot reach the Ubuntu package server (port 80
    # times out, 1 Dec 2026); with the server's network it can
    docker run --rm --network host -v "$OUT:/out" ubuntu:24.04 bash -c "
        set -euo pipefail
        export DEBIAN_FRONTEND=noninteractive
        apt-get update -qq
        apt-get install -y -qq build-essential cmake git libpng-dev libjpeg-dev libtiff-dev libtbb-dev > /dev/null
        git clone -q $MVE_REPO /src/mve
        cd /src/mve && git checkout -q $MVE_COMMIT
        cmake -DCMAKE_BUILD_TYPE=Release . > /dev/null && make -j\$(nproc) > /dev/null
        git clone -q $REPO /src/mvstexturing
        cd /src/mvstexturing && git checkout -q $commit && git log -1 --format='mvs-texturing %h %s'
        mkdir -p build && cd build
        cmake -DRESEARCH=OFF -DCMAKE_BUILD_TYPE=RELWITHDEBINFO -DMVE_ROOT=/src/mve .. > /dev/null
        make -j\$(nproc) texrecon
        cp apps/texrecon/texrecon /out/texrecon
        cd /src/mvstexturing && git log -1 --format='%H' > /out/commit
    " 2>&1 | tee "$OUT/build.log"
    test -x "$OUT/texrecon" || { echo "No texrecon was built: see $OUT/build.log"; exit 1; }
    echo "Built $OUT/texrecon (mvs-texturing $(cat "$OUT/commit"))"
}

ab() {
    local node=$1 uuid=$2
    local task=/var/www/data/$uuid
    if [ "${3:-}" = "clean" ]; then
        docker exec "$node" rm -rf /tmp/patch19
        rm -f /tmp/patch19-changes.json.gz
        echo "Removed /tmp/patch19 from $node and /tmp/patch19-changes.json.gz"
        return
    fi
    test -x "$OUT/texrecon" || { echo "Build it first: $0 build"; exit 1; }
    docker exec "$node" test -f "$task/odm_meshing/odm_25dmesh.ply" || { echo "$node has no 2.5D mesh for $uuid"; exit 1; }

    docker exec "$node" rm -rf /tmp/patch19
    docker exec "$node" mkdir -p /tmp/patch19
    docker cp "$OUT/texrecon" "$node:/tmp/patch19/texrecon"

    # the texrecon command of the task's own run: from its console (task_output.txt), else from its known inputs
    docker exec -i "$node" python3 - "$task" <<'PY'
import os, re, shlex, subprocess, sys, time
task = sys.argv[1]
cmd = None
log = os.path.join(task, "task_output.txt")
if os.path.exists(log):
    for line in open(log, errors="replace"):
        m = re.search(r'running ("?[^"]*texrecon"?\s.*)$', line)
        if m and "odm_25dmesh.ply" in m.group(1):
            cmd = shlex.split(m.group(1))
if cmd is None:
    und = os.path.join(task, "opensfm", "undistorted")
    tx = os.path.join(task, "odm_texturing_25d")
    cmd = ["texrecon", os.path.join(und, "reconstruction.nvm"), os.path.join(task, "odm_meshing", "odm_25dmesh.ply"),
           os.path.join(tx, "odm_textured_model_geo"), "-d", "gmi", "-o", "gauss_clamping", "-t", "none",
           "--no_intermediate_results", "--nadir_mode", "--num_threads=16", "--max_texture_size=24576"]
    for opt, path in (("--forced_views", os.path.join(tx, "gcp_forced_views.txt")),
                      ("--masked_boxes", os.path.join(und, "vehicle_boxes.txt")),
                      ("--masked_ground", os.path.join(und, "wire_masks_ground.bin")),
                      ("--view_surveys", os.path.join(tx, "view_surveys.txt"))):
        if os.path.exists(path):
            cmd.append("%s=%s" % (opt, path))
    print("No texrecon line in task_output.txt: the command is put together from the task's files")
if "--write_labeling" not in cmd:
    cmd.append("--write_labeling")

# PATCH19 v6: the ground grid PATCH8 left in the task, gaps filled, as texrecon's HAMGRD01 grid (as ODX will write it)
tif = os.path.join(task, "opensfm", "undistorted", "wire_masks_ground.tif")
if os.path.exists(tif):
    import struct
    import numpy as np
    import rasterio
    from rasterio.fill import fillnodata
    with rasterio.open(tif) as src:
        z = src.read(1).astype(np.float32)
        t = src.transform
        nodata = src.nodata if src.nodata is not None else -9999.0
    valid = (z != nodata) & np.isfinite(z)
    if valid.sum() >= 4:
        filled = fillnodata(z, mask=valid.astype(np.uint8), max_search_distance=300.0 / abs(t.a), smoothing_iterations=0)
        filled[~np.isfinite(filled) | (filled == nodata)] = float(np.median(z[valid]))
        with open("/tmp/patch19/ground_grid.bin", "wb") as f:
            f.write(b"HAMGRD01")
            f.write(struct.pack("<iiddd", filled.shape[1], filled.shape[0], float(t.c), float(t.f), float(t.a)))
            f.write(np.ascontiguousarray(filled, dtype="<f4").tobytes())
        cmd.append("--ground_grid=/tmp/patch19/ground_grid.bin")
        print("ground grid for PATCH19 from the task's wire_masks_ground.tif")
else:
    print("no ground grid in the task (opensfm/undistorted/wire_masks_ground.tif): PATCH19 tries the faces within 30 deg of level")

# the markers written in two parts: update-node.sh reads the patch level from the highest bracketed marker in the ODX code,
# scripts included, and this test must not raise it (the node gets PATCH18 / PATCH19 only with the new texrecon)
markers = ("[PATCH" + "18]", "[PATCH" + "19]", "[PATCH9] Step:", "Whole texturing")
for mode in ("off", "on", "off2"):
    out = "/tmp/patch19/" + mode
    os.makedirs(out, exist_ok=True)
    c = ["/tmp/patch19/texrecon"] + cmd[1:3] + [os.path.join(out, "odm_textured_model_geo")] + cmd[4:]
    if mode in ("off", "off2"):
        c.append("--no_patch19")
    print("\n=== %s ===\n%s" % ({"off": "PATCH19 off", "on": "PATCH19 on",
                                  "off2": "PATCH19 off, once more (the yardstick)"}[mode],
                                 " ".join(shlex.quote(x) for x in c)), flush=True)
    t = time.time()
    with open(os.path.join(out, "texrecon.log"), "w") as f:
        r = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH="/code/SuperBuild/install/lib"))
    print("exit %d after %.0f s" % (r.returncode, time.time() - t))
    if mode != "off2":
        for line in open(os.path.join(out, "texrecon.log"), errors="replace"):
            if any(m in line for m in markers):
                print("  " + line.strip())
    else:
        for line in open(os.path.join(out, "texrecon.log"), errors="replace"):
            if ("[PATCH" + "19]") in line:
                print("  " + line.strip())
    if r.returncode != 0:
        print("texrecon failed: see " + os.path.join(out, "texrecon.log")); sys.exit(1)
PY

    # the comparison: which photo paints every face, with and without PATCH19, against two identical runs
    docker exec -i "$node" python3 - "$task" <<'PY'
import gzip, json, os, sys
import numpy as np
task = sys.argv[1]

def labeling(mode):
    prefix = "/tmp/patch19/%s/odm_textured_model_geo" % mode
    with open(prefix + "_labeling_faces.bin", "rb") as f:
        if f.read(8) != b"HAMLAB01":
            sys.exit("not a labeling faces file: " + prefix)
        n = int(np.frombuffer(f.read(8), dtype=np.int64)[0])
    rec = np.dtype([("xy", np.float32, (6,)), ("label", np.uint32)])
    faces = np.fromfile(prefix + "_labeling_faces.bin", dtype=rec, offset=16, count=n)
    views = [os.path.basename(l.rstrip("\n")) for l in open(prefix + "_labeling_views.txt")]
    return faces, views

off, views = labeling("off")
on, _ = labeling("on")
off2, _ = labeling("off2")
if not (len(off) == len(on) == len(off2)) or not np.array_equal(off["xy"], on["xy"]):
    sys.exit("the runs have different faces - not comparable")
n = len(off)
def area(f):
    xy = f["xy"].astype(np.float64)
    return 0.5 * np.abs((xy[:, 2] - xy[:, 0]) * (xy[:, 5] - xy[:, 1]) - (xy[:, 4] - xy[:, 0]) * (xy[:, 3] - xy[:, 1]))
a = area(off)
ch_on = off["label"] != on["label"]
ch_noise = off["label"] != off2["label"]
print("\n=== Photo choice: faces %d, %.0f m2 ===" % (n, a.sum()))
print("yardstick (off against off once more): %d faces (%.3f %%, %.1f m2) changed photo" % (ch_noise.sum(), 100.0 * ch_noise.mean(), a[ch_noise].sum()))
print("PATCH19 on against off:                 %d faces (%.3f %%, %.1f m2) changed photo" % (ch_on.sum(), 100.0 * ch_on.mean(), a[ch_on].sum()))

# the places where PATCH19 changed the photo: 2 m cells, largest first (mesh coordinates + the task's offset = UTM)
offset = [0.0, 0.0]
for p in ("odm_georeferencing/coords.txt", "odm_georeferencing/odm_georeferencing_model_geo.txt"):
    path = os.path.join(task, p)
    if os.path.exists(path):
        lines = open(path).read().split("\n")
        offset = [float(v) for v in lines[1].split()[:2]]
        print("UTM: %s, offset %.0f %.0f" % (lines[0].strip(), offset[0], offset[1]))
        break
cx = (on["xy"][:, 0] + on["xy"][:, 2] + on["xy"][:, 4]) / 3.0
cy = (on["xy"][:, 1] + on["xy"][:, 3] + on["xy"][:, 5]) / 3.0
cells = {}
for i in np.nonzero(ch_on & ~ch_noise)[0]:
    k = (int(cx[i] // 2), int(cy[i] // 2))
    cells[k] = cells.get(k, 0.0) + a[i]
top = sorted(cells.items(), key=lambda kv: -kv[1])[:15]
print("largest places where PATCH19 changed the photo (and the yardstick did not), 2 m cells:")
for (kx, ky), m2 in top:
    sel = (cx // 2 == kx) & (cy // 2 == ky) & ch_on
    lo = np.bincount(off["label"][sel]).argmax()
    ln = np.bincount(on["label"][sel]).argmax()
    print("  E %.1f N %.1f: %.1f m2, without %s, with %s" % (kx * 2 + 1 + offset[0], ky * 2 + 1 + offset[1], m2,
          views[lo - 1] if lo else "(none)", views[ln - 1] if ln else "(none)"))

sel = ch_on
out = {"offset": offset, "views": views,
       "tris": np.round(on["xy"][sel], 3).tolist(), "off": off["label"][sel].tolist(), "on": on["label"][sel].tolist(),
       "noise": ch_noise[sel].tolist()}
with gzip.open("/tmp/patch19/changes.json.gz", "wt") as f:
    json.dump(out, f)
print("faces that changed photo written to /tmp/patch19/changes.json.gz (%d faces)" % int(sel.sum()))
PY
    docker cp "$node:/tmp/patch19/changes.json.gz" /tmp/patch19-changes.json.gz
    chmod 644 /tmp/patch19-changes.json.gz
    echo
    echo "Copied to /tmp/patch19-changes.json.gz on the server."
    echo "The results stay in $node:/tmp/patch19 (off, on, off2); remove them with: $0 ab $node $uuid clean"
}

area() {
    local node=$1 uuid=$2
    shift 2
    local task=/var/www/data/$uuid
    if [ "${1:-}" = "clean" ]; then
        docker exec "$node" rm -rf /tmp/patch19area
        rm -rf /tmp/patch19-area /tmp/patch19-area.tar
        echo "Removed /tmp/patch19area from $node and /tmp/patch19-area.tar"
        return
    fi
    [ $# -ge 1 ] || { echo "Usage: $0 area <node> <task uuid> <E,N,half> [<E,N,half> ...] [--variant \"NAME=options\" ...]"; exit 1; }
    test -x "$OUT/texrecon" || { echo "Build it first: $0 build"; exit 1; }
    docker exec "$node" test -f "$task/odm_meshing/odm_25dmesh.ply" || { echo "$node has no 2.5D mesh for $uuid"; exit 1; }

    docker exec "$node" rm -rf /tmp/patch19area
    docker exec "$node" mkdir -p /tmp/patch19area
    docker cp "$OUT/texrecon" "$node:/tmp/patch19area/texrecon"
    # the tool: cuts the mesh and the photo list to the squares, textures them without and with PATCH19, draws them
    docker exec -i "$node" sh -c 'cat > /tmp/patch19area/area_tool.py' <<'PY'
import os, re, shlex, shutil, subprocess, sys, time
import numpy as np

MARGIN = 15.0       # metres of mesh kept around a square: the roofs that hide its ground from a slanted photo
CAMERA_REACH = 120.0  # metres: photos taken farther from a square are left out
RES = 0.01          # metres per pixel of the drawings


def task_offset(task):
    for p in ("odm_georeferencing/coords.txt", "odm_georeferencing/odm_georeferencing_model_geo.txt"):
        path = os.path.join(task, p)
        if os.path.exists(path):
            lines = open(path).read().split("\n")
            return [float(v) for v in lines[1].split()[:2]]
    sys.exit("no coords.txt in the task: its offset is not known")


def read_ply(path):
    """Binary little-endian PLY: vertices (any float/double/int properties) and triangles (list uchar/int)."""
    types = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "<i2", "ushort": "<u2", "int": "<i4", "int32": "<i4",
             "uint": "<u4", "uint32": "<u4"}
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                sys.exit("not a PLY file: " + path)
            line = line.decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        body = f.read()
    if "format binary_little_endian 1.0" not in header:
        sys.exit("only binary little-endian PLY is handled: " + path)
    elements, current = [], None
    for line in header:
        p = line.split()
        if p[0] == "element":
            current = {"name": p[1], "count": int(p[2]), "props": []}
            elements.append(current)
        elif p[0] == "property" and current is not None:
            current["props"].append(p[1:])
    vert = next(e for e in elements if e["name"] == "vertex")
    face = next(e for e in elements if e["name"] == "face")
    if elements.index(vert) != 0 or elements.index(face) != 1 or len(elements) != 2:
        sys.exit("unexpected PLY layout (vertex then face expected): " + path)
    vdtype = np.dtype([(p[1], types[p[0]]) for p in vert["props"]])
    if len(face["props"]) != 1 or face["props"][0][0] != "list":
        sys.exit("unexpected face properties: %s" % face["props"])
    _, ctype, itype, _ = face["props"][0]
    fdtype = np.dtype([("n", types[ctype]), ("v", types[itype], (3,))])
    verts = np.frombuffer(body, dtype=vdtype, count=vert["count"])
    faces = np.frombuffer(body, dtype=fdtype, count=face["count"], offset=vert["count"] * vdtype.itemsize)
    if not np.all(faces["n"] == 3):
        sys.exit("only triangles are handled")
    return header, vdtype, fdtype, verts, faces


def write_ply(path, header, vdtype, fdtype, verts, faces):
    out = []
    for line in header:
        if line.startswith("element vertex"):
            line = "element vertex %d" % len(verts)
        elif line.startswith("element face"):
            line = "element face %d" % len(faces)
        out.append(line)
    with open(path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))
        f.write(np.ascontiguousarray(verts, dtype=vdtype).tobytes())
        f.write(np.ascontiguousarray(faces, dtype=fdtype).tobytes())


def crop_mesh(src, dst, boxes):
    """Keep the triangles whose centre lies within a square plus MARGIN (mesh coordinates)."""
    header, vdtype, fdtype, verts, faces = read_ply(src)
    xy = np.stack([verts["x"], verts["y"]], 1).astype(np.float64)
    c = xy[faces["v"]].mean(1)
    keep = np.zeros(len(faces), bool)
    for x, y, h in boxes:
        keep |= (np.abs(c[:, 0] - x) <= h + MARGIN) & (np.abs(c[:, 1] - y) <= h + MARGIN)
    kept = faces[keep]
    used = np.unique(kept["v"].ravel())
    remap = np.full(len(verts), -1, np.int64)
    remap[used] = np.arange(len(used))
    new_faces = np.zeros(len(kept), dtype=fdtype)
    new_faces["n"] = 3
    new_faces["v"] = remap[kept["v"]]
    write_ply(dst, header, vdtype, fdtype, verts[used], new_faces)
    return len(kept), len(faces)


def crop_nvm(src, dst, boxes):
    """Only the photos taken within CAMERA_REACH of a square (camera centre, mesh coordinates), no points."""
    lines = open(src).read().split("\n")
    i = 0
    while not lines[i].strip():
        i += 1
    head = lines[i]
    i += 1
    while not lines[i].strip():
        i += 1
    n = int(lines[i].split()[0])
    cams = lines[i + 1:i + 1 + n]
    keep = []
    folder = os.path.dirname(os.path.abspath(src))
    for cam in cams:
        p = cam.split()
        cx, cy = float(p[6]), float(p[7])
        for x, y, h in boxes:
            if abs(cx - x) <= h + CAMERA_REACH and abs(cy - y) <= h + CAMERA_REACH:
                # the photo paths are relative to the NVM's folder (images/...tif): written in full, as the cut NVM
                # lies elsewhere
                if not os.path.isabs(p[0]):
                    p[0] = os.path.join(folder, p[0])
                keep.append(" ".join(p))
                break
    with open(dst, "w") as f:
        f.write(head + "\n\n%d\n" % len(keep))
        f.write("\n".join(keep) + "\n\n0\n")
    return len(keep), n


def draw(prefix, box, png):
    """The textured model (obj + mtl + atlases) drawn from above over the square, higher faces over lower ones."""
    import cv2
    x0, y0, h = box
    size = int(round(2 * h / RES))
    folder = os.path.dirname(prefix)
    maps, name = {}, None
    for line in open(prefix + ".mtl"):
        if line.startswith("newmtl "):
            name = line.split()[1]
        elif line.startswith("map_Kd ") and name:
            maps[name] = os.path.join(folder, line.split(None, 1)[1].strip())
    v, vt, faces, current = [], [], [], None
    for line in open(prefix + ".obj"):
        if line.startswith("v "):
            v.append([float(a) for a in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(a) for a in line.split()[1:3]])
        elif line.startswith("usemtl "):
            current = line.split()[1]
        elif line.startswith("f "):
            a = [p.split("/") for p in line.split()[1:4]]
            faces.append((current, [int(q[0]) - 1 for q in a], [int(q[1]) - 1 for q in a]))
    v = np.array(v)
    vt = np.array(vt)
    out = np.zeros((size, size, 3), np.uint8)
    atlases = {}
    order = sorted(range(len(faces)), key=lambda k: v[faces[k][1], 2].mean())
    for k in order:
        mat, vi, ti = faces[k]
        p = v[vi]
        dst = np.stack([(p[:, 0] - (x0 - h)) / RES, ((y0 + h) - p[:, 1]) / RES], 1).astype(np.float32)
        if dst[:, 0].max() < 0 or dst[:, 1].max() < 0 or dst[:, 0].min() >= size or dst[:, 1].min() >= size:
            continue
        if mat not in atlases:
            atlases[mat] = cv2.imread(maps[mat], cv2.IMREAD_COLOR)
        img = atlases[mat]
        ah, aw = img.shape[:2]
        src = np.stack([vt[ti, 0] * aw, (1.0 - vt[ti, 1]) * ah], 1).astype(np.float32)
        bx0 = max(0, int(np.floor(dst[:, 0].min())))
        by0 = max(0, int(np.floor(dst[:, 1].min())))
        bx1 = min(size, int(np.ceil(dst[:, 0].max())) + 1)
        by1 = min(size, int(np.ceil(dst[:, 1].max())) + 1)
        if bx1 <= bx0 or by1 <= by0:
            continue
        local = dst - np.array([bx0, by0], np.float32)
        try:
            m = cv2.getAffineTransform(src, local)
        except cv2.error:
            continue
        patch = cv2.warpAffine(img, m, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillConvexPoly(mask, np.round(local * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
        sel = mask.astype(bool)
        out[by0:by1, bx0:bx1][sel] = patch[sel]
    cv2.imwrite(png, out)


def ground_grid_bin(task, dst):
    """PATCH19 v6: the ground grid PATCH8 left in the task (opensfm/undistorted/wire_masks_ground.tif, PDAL's ground points,
    1 m cells), its gaps filled as wire_ground.ground_grid does, written as texrecon's HAMGRD01 grid. None if missing."""
    import struct
    tif = os.path.join(task, "opensfm", "undistorted", "wire_masks_ground.tif")
    if not os.path.exists(tif):
        return None
    import rasterio
    from rasterio.fill import fillnodata
    with rasterio.open(tif) as src:
        z = src.read(1).astype(np.float32)
        t = src.transform
        nodata = src.nodata if src.nodata is not None else -9999.0
    valid = (z != nodata) & np.isfinite(z)
    if valid.sum() < 4:
        return None
    filled = fillnodata(z, mask=valid.astype(np.uint8), max_search_distance=300.0 / abs(t.a), smoothing_iterations=0)
    filled[~np.isfinite(filled) | (filled == nodata)] = float(np.median(z[valid]))
    with open(dst, "wb") as f:
        f.write(b"HAMGRD01")
        f.write(struct.pack("<iiddd", filled.shape[1], filled.shape[0], float(t.c), float(t.f), float(t.a)))
        f.write(np.ascontiguousarray(filled, dtype="<f4").tobytes())
    return dst


def run_area(task, texrecon, work, args):
    """args: squares "E,N,half" and any number of "--variant NAME=texrecon options" (PATCH19 on plus those options).
    Every run writes its labeling; the drawings, the labelings and the cut mesh go to work/out."""
    specs, variants = [], []
    i = 0
    while i < len(args):
        if args[i] == "--variant" and i + 1 < len(args):
            name, _, opts = args[i + 1].partition("=")
            if not re.match(r"^[A-Za-z0-9_-]+$", name):
                sys.exit("a variant name may only hold letters, digits, - and _: " + name)
            variants.append((name, shlex.split(opts)))
            i += 2
        else:
            specs.append(args[i])
            i += 1
    offset = task_offset(task)
    boxes_utm = [tuple(float(a) for a in s.split(",")) for s in specs]
    boxes = [(e - offset[0], n - offset[1], h) for e, n, h in boxes_utm]
    os.makedirs(work, exist_ok=True)
    outdir = os.path.join(work, "out")
    os.makedirs(outdir, exist_ok=True)
    cmd = None
    log = os.path.join(task, "task_output.txt")
    for line in open(log, errors="replace"):
        m = re.search(r'running ("?[^"]*texrecon"?\s.*)$', line)
        if m and "odm_25dmesh.ply" in m.group(1):
            cmd = shlex.split(m.group(1))
    if cmd is None:
        sys.exit("no texrecon line in " + log)
    t = time.time()
    nf, total = crop_mesh(cmd[2], os.path.join(work, "mesh.ply"), boxes)
    print("mesh cut to the squares and %.0f m around them: %d of %d triangles (%.0f s)" % (MARGIN, nf, total, time.time() - t))
    nc, ntotal = crop_nvm(cmd[1], os.path.join(work, "scene.nvm"), boxes)
    print("photos taken within %.0f m of the squares: %d of %d" % (CAMERA_REACH, nc, ntotal))
    if os.path.getsize(os.path.join(work, "mesh.ply")) < 60 * 1024 * 1024:
        shutil.copy(os.path.join(work, "mesh.ply"), os.path.join(outdir, "mesh.ply"))
    open(os.path.join(outdir, "offset.txt"), "w").write("%.3f %.3f\n" % tuple(offset))
    rest = [a for a in cmd[4:] if not a.startswith("--write_labeling")] + ["--write_labeling"]
    grid = ground_grid_bin(task, os.path.join(work, "ground_grid.bin"))
    if grid:
        rest.append("--ground_grid=" + grid)
        print("ground grid for PATCH19 from the task's wire_masks_ground.tif: " + grid)
    else:
        print("no ground grid in the task (opensfm/undistorted/wire_masks_ground.tif): PATCH19 tries the faces within 30 deg of level")
    markers = ("[PATCH" + "19]", "Whole texturing", "texture patches")
    runs = [("off", ["--no_patch19"]), ("on", [])] + variants
    for mode, extra in runs:
        out = os.path.join(work, mode)
        os.makedirs(out, exist_ok=True)
        prefix = os.path.join(out, "odm_textured_model_geo")
        c = [texrecon, os.path.join(work, "scene.nvm"), os.path.join(work, "mesh.ply"), prefix] + rest + extra
        print("\n=== %s ===\n%s" % (mode, " ".join(shlex.quote(x) for x in c)), flush=True)
        t = time.time()
        with open(os.path.join(out, "texrecon.log"), "w") as f:
            r = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH="/code/SuperBuild/install/lib"))
        print("exit %d after %.0f s" % (r.returncode, time.time() - t))
        for line in open(os.path.join(out, "texrecon.log"), errors="replace"):
            if any(m in line for m in markers):
                print("  " + line.strip())
        if r.returncode != 0:
            sys.exit("texrecon failed: see " + os.path.join(out, "texrecon.log"))
        for suffix in ("_labeling_faces.bin", "_labeling_views.txt"):
            if os.path.exists(prefix + suffix):
                shutil.copy(prefix + suffix, os.path.join(outdir, mode + suffix))
        for k, (box, utm) in enumerate(zip(boxes, boxes_utm)):
            png = os.path.join(outdir, "square%d_E%.0f_N%.0f_%s.png" % (k + 1, utm[0], utm[1], mode))
            t = time.time()
            draw(prefix, box, png)
            print("drawn %s (%.0f s)" % (os.path.basename(png), time.time() - t))

if __name__ == "__main__":
    run_area(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
PY
    docker exec "$node" python3 /tmp/patch19area/area_tool.py "$task" /tmp/patch19area/texrecon /tmp/patch19area/work "$@"         | tee /tmp/patch19-area.log
    rm -rf /tmp/patch19-area
    docker cp "$node:/tmp/patch19area/work/out" /tmp/patch19-area
    cp /tmp/patch19-area.log /tmp/patch19-area/
    tar -cf /tmp/patch19-area.tar -C /tmp patch19-area
    chmod 644 /tmp/patch19-area.tar
    echo
    echo "The drawings, the photo choice of every run, the cut mesh and this console are in /tmp/patch19-area.tar on the server."
    echo "The results stay in $node:/tmp/patch19area; remove them with: $0 area $node $uuid clean"
}

case "${1:-}" in
    build) build "${2:-}" ;;
    ab) [ $# -ge 3 ] || { echo "Usage: $0 ab <node> <task uuid> [clean]"; exit 1; }; ab "$2" "$3" "${4:-}" ;;
    area) [ $# -ge 4 ] || { echo "Usage: $0 area <node> <task uuid> <E,N,half> [<E,N,half> ...] | clean"; exit 1; }; shift; area "$@" ;;
    *) echo "Usage: $0 build [commit] | ab <node> <task uuid> [clean] | area <node> <task uuid> <E,N,half> ... | clean"; exit 1 ;;
esac
