# [PATCH20] A task paused after the step it is in, to free the server's memory for something else, and continued later
# without losing any work.
#
# WebODM (Pause) asks NodeODX, NodeODX writes PAUSE_REQUEST into the task's folder. ODX looks for it before every program
# it runs (system.run: feature extraction, matching, the reconstruction, every OpenMVS piece, meshing, texrecon, ...) and
# at the start of every stage. When it is there, the program before has finished and exited, so its memory is free: ODX
# writes PAUSED (what it waits before, and since when), prints a line, and waits until the request is gone (WebODM:
# Continue). A program that runs is never stopped: a long one (a final bundle adjustment of many hours, texrecon of a
# large task) pauses only after it ends - for that NodeODX can freeze the task at once instead (SIGSTOP, WebODM: Freeze).
# The paused time is left out of the stage times ([PATCH9]) and written down as a step of its own.

import json
import os
import time
import datetime

PAUSE_REQUEST = ".pause_request"
PAUSED = ".paused"
POLL_SECONDS = 5

_task_folder = None


def set_task_folder(folder):
    """The task's folder (args.project_path), where NodeODX writes the request."""
    global _task_folder
    _task_folder = folder


def requested():
    return _task_folder is not None and os.path.exists(os.path.join(_task_folder, PAUSE_REQUEST))


def wait_if_requested(before):
    """Waits while a pause is requested; before: what comes next (a program or a stage), for the log and NodeODX."""
    if not requested():
        return 0.0
    from modules import log
    from modules.run_timing import timing as run_timing, hms
    marker = os.path.join(_task_folder, PAUSED)
    since = datetime.datetime.now()
    try:
        with open(marker, "w") as f:
            # with its time zone (UTC), so that WebODM shows it in the reader's own time
            json.dump({"since": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "before": before}, f)
    except OSError:
        pass
    log.INFO("[PATCH20] Paused before %s: the step before it is finished and its memory is free. Waiting for Continue." % before)
    t0 = time.monotonic()
    while requested():
        time.sleep(POLL_SECONDS)
    seconds = time.monotonic() - t0
    try:
        os.remove(marker)
    except OSError:
        pass
    run_timing.add_pause(since, seconds, before)
    log.INFO("[PATCH20] Continued after a pause of %s, with %s" % (hms(seconds), before))
    return seconds
