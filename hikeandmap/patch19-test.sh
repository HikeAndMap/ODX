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
#
# The task must have run its texturing stage on that node (its files are still there for 14 days). The nodes and their
# tasks are not changed: the test binary and the results stay in /tmp of the node (removed with "ab ... clean").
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

case "${1:-}" in
    build) build "${2:-}" ;;
    ab) [ $# -ge 3 ] || { echo "Usage: $0 ab <node> <task uuid> [clean]"; exit 1; }; ab "$2" "$3" "${4:-}" ;;
    *) echo "Usage: $0 build [commit] | ab <node> <task uuid> [clean]"; exit 1 ;;
esac
