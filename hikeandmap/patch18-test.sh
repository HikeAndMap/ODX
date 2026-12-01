#!/usr/bin/env bash
# PATCH18 test on the server, before a node is built with it: texture patches kept as 8-bit and texture atlases written
# as soon as each is full (HikeAndMap/mvs-texturing). Two steps:
#
#   patch18-test.sh build [commit]        builds texrecon of HikeAndMap/mvs-texturing (default: main) in a throwaway
#                                          Ubuntu 24.04 container - the system of our node image - into /root/patch18
#                                          (15 to 20 minutes; the running nodes are not touched)
#   patch18-test.sh ab <node> <task uuid> textures a finished task of that node twice with it, with PATCH18 and without
#                                          (--no_patch18), in /tmp of the node, and compares them: the texture atlases
#                                          pixel by pixel, the model files, the time and the memory of every step
#
# The task must have run its texturing stage on that node (its files are still there for 14 days). The nodes and their
# tasks are not changed: the test binary and the two results stay in /tmp of the node (removed with "ab ... clean").
set -euo pipefail

OUT=/root/patch18
REPO=https://github.com/HikeAndMap/mvs-texturing.git
MVE_REPO=https://github.com/WebODM/mve.git
MVE_COMMIT=066ff646837ef3f95905af45406391f76d4b266d   # the MVE of ODX's SuperBuild

build() {
    local commit=${1:-main}
    mkdir -p "$OUT"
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
for mode in ("on", "off"):
    out = "/tmp/patch18/" + mode
    os.makedirs(out, exist_ok=True)
    c = ["/tmp/patch18/texrecon"] + cmd[1:3] + [os.path.join(out, "odm_textured_model_geo")] + cmd[4:]
    if mode == "off":
        c.append("--no_patch18")
    print("\n=== PATCH18 %s ===\n%s" % (mode, " ".join(shlex.quote(x) for x in c)), flush=True)
    t = time.time()
    with open(os.path.join(out, "texrecon.log"), "w") as f:
        r = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH="/code/SuperBuild/install/lib"))
    print("exit %d after %.0f s" % (r.returncode, time.time() - t))
    for line in open(os.path.join(out, "texrecon.log"), errors="replace"):
        # the marker written in two parts: update-node.sh reads the patch level from the highest bracketed marker in the
        # ODX code, scripts included, and this test must not raise it (the node gets PATCH18 only with the new texrecon)
        if ("[PATCH" + "18]") in line or "[PATCH9] Step:" in line or "Whole texturing" in line:
            print("  " + line.strip())
    if r.returncode != 0:
        print("texrecon failed: see " + os.path.join(out, "texrecon.log")); sys.exit(1)
PY

    # the comparison: model files and every texture atlas pixel by pixel
    docker exec -i "$node" python3 - <<'PY'
import glob, hashlib, os
import cv2, numpy as np
on, off = "/tmp/patch18/on", "/tmp/patch18/off"
def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
print("\n=== Comparison (PATCH18 on against off) ===")
for name in ("odm_textured_model_geo.obj", "odm_textured_model_geo.mtl", "odm_textured_model_geo_labeling_faces.bin"):
    a, b = md5(os.path.join(on, name)), md5(os.path.join(off, name))
    print("%-45s %s" % (name, "identical" if a and a == b else ("missing" if not a or not b else "DIFFERENT")))
pa = sorted(glob.glob(os.path.join(on, "*_map_Kd.png")))
pb = sorted(glob.glob(os.path.join(off, "*_map_Kd.png")))
print("texture atlases: %d with PATCH18, %d without" % (len(pa), len(pb)))
hist = np.zeros(256, np.int64)
total = 0
worst_file, worst = None, 0
for a in pa:
    b = os.path.join(off, os.path.basename(a))
    ia, ib = cv2.imread(a, cv2.IMREAD_UNCHANGED), cv2.imread(b, cv2.IMREAD_UNCHANGED)
    if ib is None or ia.shape != ib.shape:
        print("  %s: not comparable (%s)" % (os.path.basename(a), "missing" if ib is None else "other size")); continue
    d = np.abs(ia.astype(np.int16) - ib.astype(np.int16)).astype(np.int64)
    hist += np.bincount(d.ravel(), minlength=256)[:256]
    total += d.size
    if d.max() > worst:
        worst, worst_file = int(d.max()), os.path.basename(a)
if total:
    print("atlas values: %d compared; equal %.4f %%, off by 1 %.4f %%, off by 2 or more %.6f %% (%d values); largest %d%s" % (
        total, 100.0 * hist[0] / total, 100.0 * hist[1] / total, 100.0 * hist[2:].sum() / total, int(hist[2:].sum()), worst,
        " in " + worst_file if worst_file else ""))
PY
    echo
    echo "The two results stay in $node:/tmp/patch18 (on, off); remove them with: $0 ab $node $uuid clean"
}

case "${1:-}" in
    build) build "${2:-}" ;;
    ab) [ $# -ge 3 ] || { echo "Usage: $0 ab <node> <task uuid> [clean]"; exit 1; }; ab "$2" "$3" "${4:-}" ;;
    *) echo "Usage: $0 build [commit] | ab <node> <task uuid> [clean]"; exit 1 ;;
esac
