#!/usr/bin/env bash
# PATCH18 test on the server, before a node is built with it: texture patches packed as 16-bit and texture atlases written
# as soon as each is full (HikeAndMap/mvs-texturing). Two steps:
#
#   patch18-test.sh build [commit]        builds texrecon of HikeAndMap/mvs-texturing (default: main) in a throwaway
#                                          Ubuntu 24.04 container - the system of our node image - into /root/patch18
#                                          (15 to 20 minutes; the running nodes are not touched)
#   patch18-test.sh ab <node> <task uuid> textures a finished task of that node with it, in /tmp of the node: once to choose
#                                          the photo of every face, then without PATCH18 (--no_patch18) and with it, both
#                                          with that same choice (-L) - texrecon's own choice differs a little from run to
#                                          run (its optimisation runs on 16 threads), which would hide what PATCH18 does;
#                                          and once more without PATCH18, as the yardstick of what two identical runs differ by.
#                                          Then it compares the colour of every face (at its centre, in the atlas the
#                                          model gives it), the time and the memory of every step.
#   patch18-test.sh run <node> <task uuid> [clean]
#                                          textures a finished task once with it, PATCH18 on, as the task's own run did
#                                          (its texrecon command from the console, PATCH19 switched off with --no_patch19
#                                          so the run matches a task made before PATCH19), in /tmp/patch18/run of the node,
#                                          and prints the time and the memory of every step and the PATCH18 lines - to
#                                          compare with the memory lines of the task's own texturing (a large task such as
#                                          Alfonso Tabora: about 4 to 5 hours and up to about 180 GiB, so start it when no
#                                          other large task runs on the server).
#
# The task must have run its texturing stage on that node (its files are still there for 14 days). The nodes and their
# tasks are not changed: the test binary and the results stay in /tmp of the node (removed with "ab ... clean").
set -euo pipefail

OUT=/root/patch18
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
        docker exec "$node" rm -rf /tmp/patch18
        echo "Removed /tmp/patch18 from $node"
        return
    fi
    test -x "$OUT/texrecon" || { echo "Build it first: $0 build"; exit 1; }
    docker exec "$node" test -f "$task/odm_meshing/odm_25dmesh.ply" || { echo "$node has no 2.5D mesh for $uuid"; exit 1; }

    docker exec "$node" rm -rf /tmp/patch18
    docker exec "$node" mkdir -p /tmp/patch18
    docker cp "$OUT/texrecon" "$node:/tmp/patch18/texrecon"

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
           "--no_intermediate_results", "--nadir_mode", "--write_labeling", "--num_threads=16", "--max_texture_size=24576"]
    for opt, path in (("--forced_views", os.path.join(tx, "gcp_forced_views.txt")),
                      ("--masked_boxes", os.path.join(und, "vehicle_boxes.txt")),
                      ("--masked_ground", os.path.join(und, "wire_masks_ground.bin")),
                      ("--view_surveys", os.path.join(tx, "view_surveys.txt"))):
        if os.path.exists(path):
            cmd.append("%s=%s" % (opt, path))
    print("No texrecon line in task_output.txt: the command is put together from the task's files")
if "--write_labeling" not in cmd:
    cmd.append("--write_labeling")

labeling = "/tmp/patch18/choice/odm_textured_model_geo_labeling.vec"
# choice: the photo of every face, used by the runs after it; off / on: the same choice, without and with PATCH18; off2: off once
# more - what two identical runs differ by (part of the colour levelling runs on 16 threads), the yardstick for on against off
for mode in ("choice", "off", "on", "off2"):
    out = "/tmp/patch18/" + mode
    os.makedirs(out, exist_ok=True)
    c = ["/tmp/patch18/texrecon"] + cmd[1:3] + [os.path.join(out, "odm_textured_model_geo")] + cmd[4:]
    if mode != "choice":
        c = [x for x in c if x != "--write_labeling"] + ["-L", labeling]
    if mode in ("off", "off2"):
        c.append("--no_patch18")
    print("\n=== %s ===\n%s" % ({"choice": "the photo choice (with PATCH18)", "off": "PATCH18 off", "on": "PATCH18 on",
                                  "off2": "PATCH18 off, once more (the yardstick)"}[mode],
                                 " ".join(shlex.quote(x) for x in c)), flush=True)
    t = time.time()
    with open(os.path.join(out, "texrecon.log"), "w") as f:
        r = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH="/code/SuperBuild/install/lib"))
    print("exit %d after %.0f s" % (r.returncode, time.time() - t))
    if mode in ("off", "on"):
        # the marker written in two parts: update-node.sh reads the patch level from the highest bracketed marker in the
        # ODX code, scripts included, and this test must not raise it (the node gets PATCH18 only with the new texrecon)
        for line in open(os.path.join(out, "texrecon.log"), errors="replace"):
            if ("[PATCH" + "18]") in line or "[PATCH9] Step:" in line or "Whole texturing" in line or "Loading labeling" in line:
                print("  " + line.strip())
    if r.returncode != 0:
        print("texrecon failed: see " + os.path.join(out, "texrecon.log")); sys.exit(1)
    if mode == "choice" and not os.path.exists(labeling):
        print("No photo choice was written (" + labeling + ")"); sys.exit(1)
PY

    # the comparison: the colour of every face, at its centre in its atlas
    docker exec -i "$node" python3 - <<'PY'
import os
from collections import defaultdict
import cv2, numpy as np

def face_colours(prefix):
    """{(v1, v2, v3): (b, g, r)} - each face's colour at the centre of its texture coordinates, in the atlas of its material."""
    folder = os.path.dirname(prefix)
    maps = {}
    name = None
    for line in open(prefix + ".mtl"):
        if line.startswith("newmtl "):
            name = line.split()[1]
        elif line.startswith("map_Kd ") and name:
            maps[name] = os.path.join(folder, line.split(None, 1)[1].strip())
    vt = []
    by_material = defaultdict(list)
    current = None
    for line in open(prefix + ".obj"):
        if line.startswith("vt "):
            _, u, v = line.split()[:3]
            vt.append((float(u), float(v)))
        elif line.startswith("usemtl "):
            current = line.split()[1]
        elif line.startswith("f "):
            vs, ts = [], []
            for p in line.split()[1:4]:
                a = p.split("/")
                vs.append(int(a[0])); ts.append(int(a[1]))
            u = (vt[ts[0] - 1][0] + vt[ts[1] - 1][0] + vt[ts[2] - 1][0]) / 3.0
            v = (vt[ts[0] - 1][1] + vt[ts[1] - 1][1] + vt[ts[2] - 1][1]) / 3.0
            by_material[current].append((tuple(vs), u, v))
    colours = {}
    for material, faces in by_material.items():
        img = cv2.imread(maps[material], cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        for key, u, v in faces:
            x = min(w - 1, max(0, int(u * w)))
            y = min(h - 1, max(0, int((1.0 - v) * h)))
            colours[key] = img[y, x].astype(np.int16)
    return colours

def compare(title, a_name, b_name):
    a = face_colours("/tmp/patch18/%s/odm_textured_model_geo" % a_name)
    b = face_colours("/tmp/patch18/%s/odm_textured_model_geo" % b_name)
    common = [k for k in a if k in b]
    print("\n=== %s ===" % title)
    print("faces: %d and %d, %d in both" % (len(a), len(b), len(common)))
    diffs = np.array([int(np.abs(a[k] - b[k]).max()) for k in common])
    hist = np.bincount(diffs, minlength=256)
    n = len(diffs)
    print("largest channel difference per face: equal %.3f %%, 1 step %.3f %%, 2 steps %.4f %%, 3 or more %.5f %% (%d faces); largest %d" % (
        100.0 * hist[0] / n, 100.0 * hist[1] / n, 100.0 * hist[2] / n, 100.0 * hist[3:].sum() / n, int(hist[3:].sum()), int(diffs.max())))

compare("Yardstick: PATCH18 off against off once more (two identical runs)", "off", "off2")
compare("PATCH18 on against off (the same photo choice)", "off", "on")
PY
    echo
    echo "The results stay in $node:/tmp/patch18 (choice, off, on); remove them with: $0 ab $node $uuid clean"
}

run() {
    local node=$1 uuid=$2
    local task=/var/www/data/$uuid
    if [ "${3:-}" = "clean" ]; then
        docker exec "$node" rm -rf /tmp/patch18/run
        echo "Removed /tmp/patch18/run from $node"
        return
    fi
    test -x "$OUT/texrecon" || { echo "Build it first: $0 build"; exit 1; }
    docker exec "$node" test -f "$task/odm_meshing/odm_25dmesh.ply" || { echo "$node has no 2.5D mesh for $uuid"; exit 1; }
    docker exec "$node" rm -rf /tmp/patch18/run
    docker exec "$node" mkdir -p /tmp/patch18/run
    docker cp "$OUT/texrecon" "$node:/tmp/patch18/texrecon"
    echo "texrecon of mvs-texturing $(cat "$OUT/commit" 2>/dev/null || echo '?')"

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
    sys.exit("No texrecon line in " + log + ": the task's own command is not known")
out = "/tmp/patch18/run"
c = ["/tmp/patch18/texrecon"] + cmd[1:3] + [os.path.join(out, "odm_textured_model_geo")] + [a for a in cmd[4:] if a not in ("--no_patch18", "--no_patch19")] + ["--no_patch19"]
print("=== the task's texturing once more, PATCH18 on (PATCH19 off) ===\n%s" % " ".join(shlex.quote(x) for x in c), flush=True)
t = time.time()
with open(os.path.join(out, "texrecon.log"), "w") as f:
    r = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH="/code/SuperBuild/install/lib"))
print("exit %d after %.0f s (%.1f h)" % (r.returncode, time.time() - t, (time.time() - t) / 3600.0))
for line in open(os.path.join(out, "texrecon.log"), errors="replace"):
    if ("[PATCH" + "18]") in line or "[PATCH9] Step:" in line or "Whole texturing" in line:
        print("  " + line.strip())
if r.returncode != 0:
    sys.exit("texrecon failed: see " + os.path.join(out, "texrecon.log"))
# the memory lines of the task's own texturing, to compare
print("\n=== the task's own texturing (its console), to compare ===")
seen = False
for line in open(log, errors="replace"):
    if "running" in line and "texrecon" in line and "odm_25dmesh.ply" in line:
        seen = True
        continue
    if seen and ("[PATCH9] Step:" in line or "Whole texturing" in line or "[PATCH5] Memory in the mvs_texturing" in line):
        print("  " + line.strip())
    if seen and "Whole texturing" in line:
        seen = False
for line in open(log, errors="replace"):
    if "[PATCH5] Memory in the mvs_texturing" in line:
        print("  " + line.strip())
PY
    echo
    echo "The result stays in $node:/tmp/patch18/run; remove it with: $0 run $node $uuid clean"
}

case "${1:-}" in
    build) build "${2:-}" ;;
    ab) [ $# -ge 3 ] || { echo "Usage: $0 ab <node> <task uuid> [clean]"; exit 1; }; ab "$2" "$3" "${4:-}" ;;
    run) [ $# -ge 3 ] || { echo "Usage: $0 run <node> <task uuid> [clean]"; exit 1; }; run "$2" "$3" "${4:-}" ;;
    *) echo "Usage: $0 build [commit] | ab <node> <task uuid> [clean] | run <node> <task uuid> [clean]"; exit 1 ;;
esac
