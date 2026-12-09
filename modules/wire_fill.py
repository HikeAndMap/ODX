# [PATCH21] Thin light wires left after PATCH12 filled across from the road on both sides.
#
# PATCH8 keeps photos with a wire out of texturing and PATCH12 repaints the ground from the median of the photos without
# a wire, but only where the orthophoto is darker than that median: a sunlit wire is lighter than the road, so its pieces
# stay as thin white lines. And where vehicles stand, or near walls, PATCH12 has no median at all.
#
# Here the orthophoto itself is searched for thin straight light lines (1 to 3 cm wide), one direction at a time: the
# picture is turned so that the direction lies flat, and a line is a strip lighter than the strip on EACH side of it (the
# smaller difference counts, so the edge of a wide marking does not answer). Each piece found is followed along its
# straight line while a fainter line of the same kind goes on, so that a wire is filled over its whole length.
#
# The photos decide what may go: the clean median of PATCH12 (the photos without a wire there) shows what lies on the
# ground in every photo. A stretch of line that also stands out in that median is real (a marking, a kerb line, the bars
# of a grate) and stays: within 3 px where the orthophoto and the median line up, within 25 px where they do not (an
# object the orthophoto draws bent or shifted). A stretch is only called a wire where the median exists right there and
# shows no line; without a median (round a vehicle, near a wall) a line is filled only when it lies on the straight line
# of a wire confirmed elsewhere. Dark lines are not touched: those are mostly the shadows of the wires, which were on the
# ground when the photos were taken (PATCH12 repaints the dark wires themselves).
#
# Each line is filled across, one at a time: every pixel gets the straight-line value between the road just beyond the
# line on its two sides, only where those two sides agree. Lines a few pixels apart (a bundle) get a second and third try
# once their neighbours are gone. Every filled pixel is written to odm_report/wire_fill.tif (1 = filled), so that it can
# be seen where the orthophoto was filled in and not taken from a photo.
#
# Tested offline on four squares of Alfonso Tabora (orthophoto with PATCH8 and PATCH12, 1 cm): light wire pixels the
# median does not show 55 to 82 % fewer; markings, kerb lines, the grate and the shadows kept.

import os
import math
import time

import numpy as np
import cv2

ANGLES = np.arange(0, 180, 6)          # degrees: line directions tried
SCALES = [(1, 3), (2, 4), (3, 5), (4, 6), (5, 8)]   # (centre width, distance of the side strips), pixels at 1 cm
LENGTH = 31                            # pixels along the line a response is averaged over
THRESH = 8.0                           # grey levels a line must be lighter than both sides
MIN_LEN = 20                           # pixels: shorter pieces are not taken
MAX_WIDTH = 3.0                        # pixels: wider lines (markings, kerb lines) are not filled
MAX_SPREAD = 1.2                       # pixels across: more is not a straight line (a crack)
SUPPORT = 50                           # ridge pixels on the same straight line within SUPPORT_RANGE: a wire runs on
SUPPORT_RANGE = 150
TRACE_LO, TRACE_MEAN, TRACE_GOOD, TRACE_MAX = 6.0, 8.0, 7, 900
MAX_REACH = 12                         # pixels: furthest a side of a line may be from a filled pixel
AGREE = 70                             # grey levels: both sides must be this close
REAL_ABS, REAL_REL = 15.0, 0.35        # a stretch is real when the median shows a light line this strong / this share
TIGHT, WIDE = 3, 25                    # pixels: where the median may show it (lined up / not lined up)
NCC_ALIGNED = 0.5
MAX_RES = 0.025                        # metres per pixel: coarser orthophotos show no wires as lines; left as they are
WINDOW_PAD = 1.0                       # metres round a tile that are read too, so lines at its edge are seen whole
LOCAL_MEAN = 0.3                       # metres: the median is brought to the orthophoto's brightness over this (PATCH12)


def _grey(rgb):
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


class _Frame:
    """The picture turned so that direction `angle` (degrees, image x to the right, y down) lies along x."""
    def __init__(self, shape, angle):
        h, w = shape
        t = math.radians(angle)
        c, s = math.cos(t), math.sin(t)
        self.R = np.array([[c, s], [-s, c]])
        W = int(math.ceil(abs(w * c) + abs(h * s))) + 2
        H = int(math.ceil(abs(w * s) + abs(h * c))) + 2
        self.shape = (H, W)
        centre = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
        self.t = np.array([(W - 1) / 2.0, (H - 1) / 2.0]) - self.R @ centre
        self.M = np.hstack([self.R, self.t[:, None]]).astype(np.float64)
        self.size = (w, h)

    def turn(self, a, nearest=False, fill=0):
        return cv2.warpAffine(a, self.M, (self.shape[1], self.shape[0]), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=fill)

    def back(self, a, nearest=False):
        return cv2.warpAffine(a, self.M, self.size, flags=(cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def to_image(self, xs, ys):
        p = np.stack([xs, ys], 0).astype(np.float64) - self.t[:, None]
        q = self.R.T @ p
        return np.round(q[0]).astype(np.int64), np.round(q[1]).astype(np.int64)


def _shift_rows(a, k):
    """a moved down by k rows (up for k < 0); rows coming in are NaN."""
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out[:] = a
    return out


def _two_sided(G, wc, off):
    """In a turned picture: lighter than the strip above AND below (the smaller difference), or darker than both."""
    rows = 2 * (wc // 2) + 1
    c = cv2.boxFilter(G, cv2.CV_32F, (LENGTH, rows), normalize=True, borderType=cv2.BORDER_REPLICATE)
    dl = c - _shift_rows(c, off)
    dr = c - _shift_rows(c, -off)
    light = np.fmin(dl, dr)
    dark = np.fmax(dl, dr)
    out = np.where(light > 0, light, np.where(dark < 0, dark, 0)).astype(np.float32)
    out[~np.isfinite(out)] = 0
    return out


def light_line_map(G, valid=None, scales=SCALES[:3]):
    """The strongest light-line answer at every pixel over all directions (image frame)."""
    best = np.zeros(G.shape, np.float32)
    for a in ANGLES:
        f = _Frame(G.shape, a)
        T = f.turn(G)
        r = np.zeros(T.shape, np.float32)
        for wc, off in scales:
            r = np.maximum(r, _two_sided(T, wc, off))
        best = np.maximum(best, f.back(r))
    if valid is not None:
        best[~valid] = 0
    return best


def _trace(xs, ys, major, signed, ground):
    """Follow a piece (turned frame) along its straight line while a fainter line of the same kind goes on."""
    h, w = signed.shape
    d = np.array(major, float)
    nrm = np.array([-d[1], d[0]])
    pts = np.stack([xs, ys], 1).astype(np.float64)
    mu = pts.mean(0)
    t = (pts - mu) @ d
    o = (pts - mu) @ nrm
    ax, ay = [], []
    for side in (1, -1):
        end = t.max() if side > 0 else t.min()
        near = (t >= end - 20) if side > 0 else (t <= end + 20)
        ocur = float(np.median(o[near]))
        tcur, run, fails, px_, py_ = end, 0, 0, [], []
        while run < TRACE_MAX:
            steps = tcur + side * np.arange(1, 11)
            offs = ocur + np.arange(-2, 3)
            P = mu[None, None, :] + steps[:, None, None] * d[None, None, :] + offs[None, :, None] * nrm[None, None, :]
            px = np.round(P[..., 0]).astype(int); py = np.round(P[..., 1]).astype(int)
            if px.min() < 0 or py.min() < 0 or px.max() >= w or py.max() >= h:
                break
            v = np.where(ground[py, px], signed[py, px], -1e9)
            k = np.argmax(v, 1)
            best = v[np.arange(10), k]
            good = best >= TRACE_LO
            if good.sum() >= TRACE_GOOD and best[good].mean() >= TRACE_MEAN:
                ax += px_ + list(px[np.arange(10), k]); ay += py_ + list(py[np.arange(10), k])
                px_, py_, fails = [], [], 0
                ocur = float(np.median(offs[k[good]]))
            else:
                fails += 1
                if fails >= 2:
                    break
                px_ = list(np.round(mu[0] + steps * d[0] + ocur * nrm[0]).astype(int))
                py_ = list(np.round(mu[1] + steps * d[1] + ocur * nrm[1]).astype(int))
            tcur += side * 10
            run += 10
    return np.array(ax, np.int64), np.array(ay, np.int64)


def _groups(lab):
    """(label, ys, xs) of every non-zero label, by sorting (not by searching the picture once per label)."""
    ys, xs = np.nonzero(lab)
    if len(ys) == 0:
        return
    l = lab[ys, xs]
    order = np.argsort(l, kind='stable')
    l, ys, xs = l[order], ys[order], xs[order]
    cut = np.flatnonzero(np.diff(l)) + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(l)]):
        yield int(l[a]), ys[a:b], xs[a:b]


def find_light_lines(G, ground):
    """Light thin straight lines: list of (xs, ys, angle, width) in the image frame."""
    h, w = G.shape
    pieces = []
    for a in ANGLES:
        f = _Frame(G.shape, a)
        T = f.turn(G)
        gr = f.turn(ground.astype(np.uint8), nearest=True) > 0
        r = np.zeros(T.shape, np.float32)
        wid = np.zeros(T.shape, np.float32)
        for wc, off in SCALES:
            q = _two_sided(T, wc, off)
            better = np.abs(q) > np.abs(r)
            r[better] = q[better]; wid[better] = wc
        mag = np.abs(r)
        ridge = (mag >= _shift_rows(mag, 1)) | ~np.isfinite(_shift_rows(mag, 1))
        ridge &= (mag >= _shift_rows(mag, -1)) | ~np.isfinite(_shift_rows(mag, -1))
        kx = np.ones((1, 5), np.uint8)
        found = {}
        for pol, sign in (("light", 1.0), ("dark", -1.0)):
            weak = (sign * r >= THRESH / 2) & ridge & gr
            if weak.sum() < MIN_LEN:
                found[pol] = []
                continue
            strong = sign * r >= THRESH
            n, blab = cv2.connectedComponents(cv2.dilate(weak.astype(np.uint8), kx), connectivity=8)
            lab = np.where(weak, blab, 0)
            has_strong = np.bincount(lab[weak & strong].ravel(), minlength=n) > 0
            has_strong[0] = False
            lab[~has_strong[lab]] = 0
            cand = lab > 0
            out = []
            for _, ys, xs in _groups(lab):
                if len(xs) < MIN_LEN // 2:
                    continue
                pts = np.stack([xs, ys], 1).astype(np.float64)
                mu = pts.mean(0)
                ev, evec = np.linalg.eigh(np.cov((pts - mu).T))
                major = evec[:, 1]
                along = (pts - mu) @ major
                if along.max() - along.min() + 1 < MIN_LEN or math.sqrt(max(ev[0], 0)) > MAX_SPREAD:
                    continue
                # support: ridge pixels of the same kind near the same straight line, within SUPPORT_RANGE
                x0 = max(0, int(xs.min()) - SUPPORT_RANGE); x1 = min(T.shape[1], int(xs.max()) + SUPPORT_RANGE + 1)
                slope = abs(major[1] / major[0]) if abs(major[0]) > 1e-6 else 1.0
                dy = int(slope * (x1 - x0)) + 3
                y0 = max(0, int(ys.min()) - dy); y1 = min(T.shape[0], int(ys.max()) + dy + 1)
                cy, cx = np.nonzero(cand[y0:y1, x0:x1])
                rel = np.stack([cx + x0 - mu[0], cy + y0 - mu[1]], 1)
                off_ = np.abs(rel @ np.array([-major[1], major[0]]))
                alo = np.abs(rel @ major)
                if int(((off_ <= 1.5) & (alo <= SUPPORT_RANGE)).sum()) < SUPPORT:
                    continue
                wmed = float(np.median(wid[ys, xs]))
                if wmed > MAX_WIDTH:
                    continue
                strength = float(np.mean(np.abs(r[ys, xs])))
                if pol == "light":
                    ex, ey = _trace(xs, ys, major, r, gr)
                    if len(ex):
                        xs, ys = np.concatenate([xs, ex]), np.concatenate([ys, ey])
                out.append((xs, ys, float(np.degrees(np.arctan2(major[1], major[0]))), wmed, strength))
            found[pol] = out
        # the filter answers a strong dark line with a weaker light line beside it: such echoes are left out
        echo = np.zeros(T.shape, np.float32)
        for xs, ys, _, _, s in found["dark"]:
            echo[ys, xs] = np.maximum(echo[ys, xs], s)
        echo = cv2.dilate(echo, np.ones((17, 3), np.uint8))
        for xs, ys, ang_r, wmed, s in found["light"]:
            if np.mean(echo[ys, xs] > s) >= 0.5:
                continue
            ox, oy = f.to_image(xs, ys)
            ok = (ox >= 0) & (ox < w) & (oy >= 0) & (oy < h)
            if ok.sum() >= MIN_LEN // 2:
                pieces.append((ox[ok], oy[ok], float(a + ang_r), wmed))
    # the same wire found in two neighbouring directions: keep the longer
    pieces.sort(key=lambda p: -len(p[0]))
    taken = np.zeros(G.shape, bool)
    kept = []
    for p in pieces:
        xs, ys = p[0], p[1]
        if taken[ys, xs].mean() >= 0.8:
            continue
        kept.append(p)
        taken[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)] = True
        taken[np.clip(ys + 1, 0, h - 1), xs] = True; taken[np.clip(ys - 1, 0, h - 1), xs] = True
        taken[ys, np.clip(xs + 1, 0, w - 1)] = True; taken[ys, np.clip(xs - 1, 0, w - 1)] = True
    return kept


def _contrast(G, xs, ys, ang, wid):
    h, w = G.shape
    nx, ny = -math.sin(math.radians(ang)), math.cos(math.radians(ang))
    off = wid / 2.0 + 6
    sides = []
    for sg in (1, -1):
        px = np.clip(np.round(xs + sg * off * nx).astype(int), 0, w - 1)
        py = np.clip(np.round(ys + sg * off * ny).astype(int), 0, h - 1)
        sides.append(G[py, px])
    c = G[ys, xs]
    return np.minimum(c - sides[0], c - sides[1])


def judge(pieces, og, mg, has):
    """The stretches of the light lines that are wires (to fill): list of (xs, ys, angle, width); and (real px, all px)."""
    medline = light_line_map(mg, has)
    hp = lambda G: G - cv2.GaussianBlur(G, (0, 0), 6)
    ho, hm = hp(og), hp(np.where(has, mg, og))
    box = lambda a: cv2.blur(a, (41, 41))
    ncc = box(ho * hm) / np.sqrt(np.maximum(box(ho * ho) * box(hm * hm), 1e-6))
    aligned = (ncc >= NCC_ALIGNED) & has
    medline = np.where(aligned, cv2.dilate(medline, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TIGHT + 1,) * 2)),
                       cv2.dilate(medline, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * WIDE + 1,) * 2)))
    def smooth(a):
        # mean over 15 pixels along the line, never longer than the line (np.convolve "same" would return 15 values)
        k = min(15, len(a))
        return np.convolve(a, np.ones(k) / k, "same")

    judged = []
    real_px = all_px = 0
    for xs, ys, ang, wid in pieces:
        d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        order = np.argsort(xs * d[0] + ys * d[1])
        xs, ys = xs[order], ys[order]
        co = smooth(_contrast(og, xs, ys, ang, wid))
        cm = smooth(medline[ys, xs])
        here = smooth(has[ys, xs].astype(float)) >= 0.5
        real = (cm >= REAL_ABS) | ((co > 0) & (cm >= REAL_REL * co))
        real_px += int(real.sum()); all_px += len(xs)
        judged.append((xs, ys, ang, wid, real, here))
    confirmed = [(np.array([xs.mean(), ys.mean()]), ang) for xs, ys, ang, wid, real, here in judged
                 if here.mean() >= 0.3 and real[here].mean() < 0.3]
    out = []
    for xs, ys, ang, wid, real, here in judged:
        fill = ~real & here
        blind = ~real & ~here
        if blind.any():
            mu = np.array([xs[blind].mean(), ys[blind].mean()])
            for c, ca in confirmed:
                if abs(((ca - ang) + 90) % 180 - 90) > 8:
                    continue
                dd = np.array([math.cos(math.radians(ca)), math.sin(math.radians(ca))])
                rel = mu - c
                if abs(-rel[0] * dd[1] + rel[1] * dd[0]) <= 8:
                    fill |= blind
                    break
        if fill.sum() >= 10:
            out.append((xs[fill], ys[fill], ang, wid))
    return out, (real_px, all_px)


def _fill_one(res, piece):
    """Fill one line across, in its own box. Returns the filled pixels as (ys, xs) and how many pixels it had."""
    xs, ys, ang, wid = piece
    h, w = res.shape[:2]
    reach = int(math.ceil(wid / 2.0)) + 2
    m = reach + MAX_REACH + 4
    x0, x1 = max(0, int(xs.min()) - m), min(w, int(xs.max()) + m + 1)
    y0, y1 = max(0, int(ys.min()) - m), min(h, int(ys.max()) + m + 1)
    sub = res[y0:y1, x0:x1]
    hh, ww = sub.shape[:2]
    nx, ny = -math.sin(math.radians(ang)), math.cos(math.radians(ang))
    keep = np.zeros((hh, ww), np.uint8)
    lx, ly = xs - x0, ys - y0
    for s in range(-reach, reach + 1):
        px = np.clip(np.round(lx + s * nx).astype(int), 0, ww - 1)
        py = np.clip(np.round(ly + s * ny).astype(int), 0, hh - 1)
        keep[py, px] = 1
    mask = cv2.dilate(keep, np.ones((3, 3), np.uint8)) > 0
    py_, px_ = np.nonzero(mask)
    found = []
    for sgn in (1, -1):
        dist = np.full(len(px_), -1, np.int32)
        col = np.zeros((len(px_), sub.shape[2]), np.float32)
        for s in range(1, MAX_REACH + 1):
            qx = np.clip(np.round(px_ + sgn * s * nx).astype(int), 0, ww - 1)
            qy = np.clip(np.round(py_ + sgn * s * ny).astype(int), 0, hh - 1)
            hit = (dist < 0) & ~mask[qy, qx]
            if not hit.any():
                continue
            dist[hit] = s + 1
            a1x = np.clip(np.round(px_ + sgn * (s + 1) * nx).astype(int), 0, ww - 1)
            a1y = np.clip(np.round(py_ + sgn * (s + 1) * ny).astype(int), 0, hh - 1)
            a2x = np.clip(np.round(px_ + sgn * (s + 2) * nx).astype(int), 0, ww - 1)
            a2y = np.clip(np.round(py_ + sgn * (s + 2) * ny).astype(int), 0, hh - 1)
            col[hit] = 0.5 * (sub[a1y[hit], a1x[hit]].astype(np.float32) + sub[a2y[hit], a2x[hit]])
        found.append((dist, col))
    (d1, c1), (d2, c2) = found
    ok = (d1 > 0) & (d2 > 0) & (np.abs(c1 - c2).max(1) <= AGREE)
    painted = np.zeros((hh, ww), np.uint8)
    painted[py_[ok], px_[ok]] = 1
    painted = cv2.morphologyEx(painted, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(painted, connectivity=8)
    good = st[:, cv2.CC_STAT_AREA] >= 20
    good[0] = False
    painted = good[lab]
    if painted.any():
        wgt = (d2[ok] / (d1[ok] + d2[ok]))[:, None]
        val = np.zeros(sub.shape, np.float32)
        val[py_[ok], px_[ok]] = c1[ok] * wgt + c2[ok] * (1 - wgt)
        sub[painted] = np.clip(val[painted] + 0.5, 0, 255).astype(sub.dtype)
    fy, fx = np.nonzero(painted)
    return (fy + y0, fx + x0), int(keep.sum())


def fill_lines(img, pieces, passes=3):
    """Fill the lines one at a time; a line whose sides another line hid gets another try in the next pass."""
    res = img.copy()
    painted = np.zeros(img.shape[:2], bool)
    todo = sorted(range(len(pieces)), key=lambda k: -len(pieces[k][0]))
    for _ in range(passes):
        left = []
        for k in todo:
            (fy, fx), total = _fill_one(res, pieces[k])
            painted[fy, fx] = True
            if len(fy) < 0.5 * total:
                left.append(k)
        if not left or len(left) == len(todo):
            break
        todo = left
    return res, painted


def fill_window(O, Ca, has, ground, res_m=0.01):
    """O: orthophoto window (h x w x 3, RGB uint8), Ca: clean median of the photos at the orthophoto's brightness (same
    grid, float or uint8), has: where Ca exists, ground: where lines may be filled. Returns (new window, filled pixels,
    stats dict)."""
    og = _grey(O.astype(np.float32))
    mg = _grey(np.asarray(Ca, np.float32))
    pieces = find_light_lines(og, ground)
    wires, (real_px, all_px) = judge(pieces, og, mg, has)
    new, painted = fill_lines(O, wires)
    return new, painted, {'lines': len(pieces), 'filled_lines': len(wires), 'real_px': real_px, 'line_px': all_px}


# ---- in the node: the tiles of PATCH12, its clean median cached per tile -------------------------------------------

def save_median(cache_dir, tx, ty, col, have):
    """Called by PATCH12 for every tile it made a clean median for (col: BGR uint8 at the masks' cells, have: bool)."""
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(os.path.join(cache_dir, "%d_%d.npz" % (tx, ty)), col=col, have=have)


_job = None


def _init(*a):
    global _job
    _job = a


def _run(tile):
    try:
        return tile, _tile(tile, *_job), None
    except Exception as e:
        return tile, None, "%s: %s" % (type(e).__name__, e)


def _tile(tile, orthophoto, cache_dir, head, ground_cells, east, north):
    import rasterio
    from rasterio.windows import from_bounds, Window
    from modules import wire_masks as wm
    from modules import wire_paint as wp
    tx, ty = tile
    n, m = wm.TILE_CELLS, head['n']
    x0 = head['x_min'] + tx * wm.TILE
    y1 = head['y_min'] + (ty + 1) * wm.TILE
    with rasterio.open(orthophoto) as src:
        res = src.res[0]
        win = from_bounds(x0 + east - WINDOW_PAD, y1 - wm.TILE + north - WINDOW_PAD, x0 + wm.TILE + east + WINDOW_PAD,
                          y1 + north + WINDOW_PAD, src.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, src.width, src.height))
        if win.width <= 0 or win.height <= 0:
            return None
        O = np.transpose(src.read([1, 2, 3], window=win), (1, 2, 0))
        alpha = src.read(4, window=win) > 0 if src.count >= 4 else np.ones(O.shape[:2], bool)
        t = src.window_transform(win)
    hh, ww = O.shape[:2]
    cx = t.c + (np.arange(ww) + 0.5) * t.a
    cy = t.f + (np.arange(hh) + 0.5) * t.e
    C = np.zeros((hh, ww, 3), np.float32)
    hv = np.zeros((hh, ww), bool)
    gr = np.zeros((hh, ww), bool)
    core = np.zeros((hh, ww), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            ux, uy = tx + dx, ty + dy
            if ux < 0 or uy < 0 or ux >= head['nx'] or uy >= head['ny']:
                continue
            ox = head['x_min'] + ux * wm.TILE
            oy = head['y_min'] + (uy + 1) * wm.TILE
            mx, my = np.meshgrid(((cx - east - ox) / wm.CELL - 0.5).astype(np.float32),
                                 ((oy - (cy - north)) / wm.CELL - 0.5).astype(np.float32))
            inside = (mx >= -0.5) & (mx < n - 0.5) & (my >= -0.5) & (my < n - 0.5)
            if not inside.any():
                continue
            r0 = (head['ny'] - 1 - uy) * m
            cells = ground_cells[r0:r0 + m, ux * m:(ux + 1) * m].astype(np.uint8)
            g = cv2.remap(cv2.resize(cells, (n, n), interpolation=cv2.INTER_NEAREST), mx, my, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
            gr[inside] = g[inside]
            if dx == 0 and dy == 0:
                core = inside
            f = os.path.join(cache_dir, "%d_%d.npz" % (ux, uy))
            if os.path.isfile(f):
                d = np.load(f)
                Ct = cv2.remap(d['col'][..., ::-1].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                ht = cv2.remap(d['have'].astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
                sel = inside & ht
                C[sel] = Ct[sel]
                hv[sel] = True
    hv &= alpha
    gr &= alpha
    if not core.any() or not gr.any():
        return None
    margin = max(1, int(round(0.10 / res)))
    gr = cv2.erode(gr.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
    sig = LOCAL_MEAN / res
    Of = O.astype(np.float32)
    Ca = C + wp.lowpass(Of, hv, sig) - wp.lowpass(C, hv, sig)
    new, painted, stats = fill_window(O, Ca, hv, gr, res)
    painted &= core
    ys, xs = np.nonzero(core)
    r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    out = O.copy()
    out[painted] = new[painted]
    stats['ground_px'] = int((gr & core).sum())
    stats['filled_px'] = int(painted.sum())
    return (int(win.col_off) + c0, int(win.row_off) + r0, out[r0:r1, c0:c1], painted[r0:r1, c0:c1], stats)


def fill(orthophoto, ground_file, cache_dir, report_tif, east, north, max_concurrency, log):
    """Fill the thin light wires of the orthophoto (changed in place) on the tiles PATCH12 cached a median for; write
    the filled pixels to report_tif. Returns a summary dict, or None when it was not done."""
    import rasterio
    from rasterio.windows import Window
    from concurrent.futures import ProcessPoolExecutor
    from modules import wire_paint as wp
    started = time.time()
    tiles = []
    if os.path.isdir(cache_dir):
        for f in os.listdir(cache_dir):
            if f.endswith(".npz"):
                a, b = f[:-4].split("_")
                tiles.append((int(a), int(b)))
    if not tiles:
        log.INFO("[PATCH21] No clean median of PATCH12 on any tile: the thin light wires are left as they are")
        return None
    with rasterio.open(orthophoto) as src:
        res = src.res[0]
        profile = src.profile
    if res > MAX_RES:
        log.INFO("[PATCH21] The orthophoto has %.1f cm pixels: wires do not show as thin lines, left as it is" % (res * 100))
        return None
    head, rec = wp.read_masks(ground_file)
    ground_cells = wp.checked_any(head, rec)
    tiles.sort(key=lambda t: (t[1], t[0]))
    workers = max(1, min(max_concurrency, 8))
    log.INFO("[PATCH21] Thin light wires left after PATCH12, filled across: %d tiles, %d workers" % (len(tiles), workers))
    prof = dict(profile)
    prof.update(count=1, dtype='uint8', nodata=0, compress='deflate', tiled=True, blockxsize=256, blockysize=256, photometric=None)
    prof.pop('photometric', None)
    totals = {'lines': 0, 'filled_lines': 0, 'real_px': 0, 'line_px': 0, 'ground_px': 0, 'filled_px': 0}
    failed = []
    done = 0
    batch = max(workers * 4, 16)   # the orthophoto is only written between batches, never while the workers read it
    with rasterio.open(report_tif, 'w', **prof) as rep, \
            ProcessPoolExecutor(max_workers=workers, initializer=_init,
                                initargs=(orthophoto, cache_dir, head, ground_cells, east, north)) as pool:
        for b0 in range(0, len(tiles), batch):
            results = list(pool.map(_run, tiles[b0:b0 + batch], chunksize=1))
            with rasterio.open(orthophoto, 'r+') as dst:
                for tile, result, error in results:
                    done += 1
                    if error is not None:
                        failed.append((tile, error))
                        continue
                    if result is None:
                        continue
                    col0, row0, rgb, painted, stats = result
                    for k in totals:
                        totals[k] += stats.get(k, 0)
                    if painted.any():
                        win = Window(col0, row0, rgb.shape[1], rgb.shape[0])
                        dst.write(np.transpose(rgb, (2, 0, 1)), [1, 2, 3], window=win)
                        rep.write(painted.astype(np.uint8)[None], window=win)
            elapsed = time.time() - started
            log.INFO("[PATCH21] Thin light wires: %d of %d tiles (%.0f min, about %.0f min left)" % (
                done, len(tiles), elapsed / 60.0, elapsed / done * (len(tiles) - done) / 60.0))
    summary = dict(totals, tiles=len(tiles), minutes=(time.time() - started) / 60.0, failed=len(failed))
    log.INFO("[PATCH21] Thin light wires filled across: %d lines on %d tiles, %.2f %% of the ground (%d of %d line pixels "
             "kept because the photos show them on the ground: markings, kerbs, grates); filled pixels in %s; took %.0f min" % (
                 totals['filled_lines'], len(tiles), 100.0 * totals['filled_px'] / max(1, totals['ground_px']),
                 totals['real_px'], totals['line_px'], report_tif, summary['minutes']))
    if failed:
        log.WARNING("[PATCH21] %d tile(s) left as they were after an error (first: tile %d,%d, %s)" % (
            len(failed), failed[0][0][0], failed[0][0][1], failed[0][1]))
    return summary
