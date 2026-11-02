#!/usr/bin/env python3
"""Plan validity without ground truth: could a decoded plan have happened?

Four rules flag an object-step. `teleport`: a step longer than the training
steps allow. `flicker`: an object appears or vanishes. `malformed`: x2 < x1
or y2 < y1. `offcanvas`: the box leaves the canvas. `validity` is the share
of object-steps that break no rule (the "valid" of Latplan found/valid/optimal).
`motion_model` measures the step bound from real frames. `discrimination`
scores a scrambled trajectory as the control.

    python3 planner/plan_validity.py eval/exports/oracle-150010.npz
    python3 planner/plan_validity.py eval/exports/*.npz --out-dir eval/validity
"""

import argparse
import json
import os
import sys

import numpy as np


def _present(boxes):
    """True where a slot holds a box. An all-zero box means absent."""
    return np.abs(boxes).sum(axis=-1) > 0


def _rate(mask, total):
    """The share of `mask` in `total`, or None when nothing was scored."""
    return float(mask.sum()) / total if total else None


def motion_model(boxes, percentile=95.0):
    """The step bound from real frames: a percentile of the centre steps.

    Only steps where the object is present in both frames count.
    """
    b = np.asarray(boxes, dtype=np.float64)
    if b.ndim == 2:
        b = b[:, None, :]
    if len(b) < 2:
        return {"max_step": None, "max_area_ratio": None, "n_steps": 0}

    present = _present(b)
    both = present[:-1] & present[1:]

    centres = np.stack([(b[..., 0] + b[..., 2]) / 2.0,
                        (b[..., 1] + b[..., 3]) / 2.0], axis=-1)
    disp = np.sqrt(((centres[1:] - centres[:-1]) ** 2).sum(axis=-1))
    disp = disp[both]

    areas = (np.clip(b[..., 2] - b[..., 0], 0, None)
             * np.clip(b[..., 3] - b[..., 1], 0, None))
    prev, nxt = areas[:-1], areas[1:]
    ok = both & (prev > 1.0) & (nxt > 1.0)
    ratio = np.maximum(nxt[ok] / prev[ok], prev[ok] / nxt[ok]) if ok.any() \
        else np.array([])

    moving = disp[disp > 1e-6]
    return {
        # No movement gives no bound (None). Zero would flag every step.
        "max_step": float(np.percentile(moving, percentile)) if len(moving) else None,
        "max_area_ratio": float(np.percentile(ratio, percentile)) if len(ratio) else None,
        "n_steps": int(both.sum()),
        "median_step": float(np.median(moving)) if len(moving) else None,
    }


def plan_validity(trace_boxes, model, width=None, height=None, slack=1.0):
    """The share of object-steps in a decoded plan that break no rule.

    It takes no ground truth. `slack` multiplies the learned step bound.
    `TestBoundCalibration` holds the default bound (95th percentile, slack 1).
    """
    b = np.asarray(trace_boxes, dtype=np.float64)
    if b.ndim == 2:
        b = b[:, None, :]
    n_frames, n_objs = b.shape[0], b.shape[1]

    present = _present(b)
    malformed = ((b[..., 2] < b[..., 0]) | (b[..., 3] < b[..., 1])) & present
    if width is not None and height is not None:
        off = present & ((b[..., 0] < -1.0) | (b[..., 1] < -1.0)
                         | (b[..., 2] > width + 1.0) | (b[..., 3] > height + 1.0))
    else:
        off = np.zeros_like(present)
    bad_cell = malformed | off
    n_cells = int(present.sum())

    if n_frames < 2:
        # One frame has no steps. Score the boxes only.
        teleport = flicker = scoreable = np.zeros((0, n_objs), dtype=bool)
        validity = _rate(~bad_cell & present, n_cells)
    else:
        centres = np.stack([(b[..., 0] + b[..., 2]) / 2.0,
                            (b[..., 1] + b[..., 3]) / 2.0], axis=-1)
        disp = np.sqrt(((centres[1:] - centres[:-1]) ** 2).sum(axis=-1))
        both = present[:-1] & present[1:]
        bound = model.get("max_step")
        if bound is None:
            teleport = np.zeros_like(both)
        else:
            teleport = both & (disp > bound * slack)
        flicker = present[:-1] != present[1:]
        # A step counts when the object is present at either end.
        # Padding slots (absent at both ends) never count.
        scoreable = present[:-1] | present[1:]
        step_ok = ~(teleport | flicker | bad_cell[:-1] | bad_cell[1:])
        validity = _rate(step_ok & scoreable, int(scoreable.sum()))
    n_steps = int(scoreable.sum())

    return {
        "validity": validity,
        "teleport_rate": _rate(teleport & scoreable, n_steps),
        "flicker_rate": _rate(flicker & scoreable, n_steps),
        "malformed_rate": _rate(malformed, n_cells),
        "offcanvas_rate": _rate(off, n_cells),
        "n_frames": int(n_frames),
        "n_objects": int(n_objs),
        "n_steps_scored": n_steps,
        "n_cells_scored": n_cells,
        "bound_used": model.get("max_step"),
    }


def discrimination(real_trace, scrambled_trace, model, **kw):
    """The validity of a real and of a scrambled trajectory, and their gap.

    A gap near zero means that the measure is silent on that data.
    """
    r = plan_validity(real_trace, model, **kw)
    s = plan_validity(scrambled_trace, model, **kw)
    # A trace with no object has no validity, so the gap is None, not 0.
    both = r["validity"] is not None and s["validity"] is not None
    return {
        "real": r["validity"],
        "scrambled": s["validity"],
        "separation": (r["validity"] - s["validity"]) if both else None,
    }


def score_export(path, test_frac=0.3, slack=1.0, width=None, height=None,
                 seed=0, percentile=95.0):
    """Score one export for the command line. Fit the bound on the early rows
    and score the last `test_frac` rows. `planner/plan_check.py` does not use this.
    """
    d = np.load(path)
    key = "decoded_boxes" if "decoded_boxes" in d else "gt_boxes"
    if key not in d:
        raise SystemExit("%s has neither decoded_boxes nor gt_boxes" % path)
    boxes = np.asarray(d[key], dtype=np.float64)

    cut = int(round(len(boxes) * (1.0 - test_frac)))
    if cut < 2 or len(boxes) - cut < 2:
        raise SystemExit("%s is too short to split" % path)

    model = motion_model(boxes[:cut], percentile=percentile)
    real = boxes[cut:]
    rng = np.random.RandomState(seed)
    scrambled = real[rng.permutation(len(real))]

    out = plan_validity(real, model, width=width, height=height, slack=slack)
    out.update({"source": key, "n_train_frames": cut})
    out["discrimination"] = discrimination(real, scrambled, model,
                                           width=width, height=height,
                                           slack=slack)
    out["motion_model"] = model
    return out


def verdict(result):
    """One sentence on one result. The thresholds are fixed in advance."""
    sep = result["discrimination"]["separation"]
    v = result["validity"]
    if result["bound_used"] is None:
        return ("SILENT: nothing moved in the training frames, so no "
                "displacement bound could be learned.")
    if v is None or sep is None:
        return ("SILENT: no object is present in this trace, so there is no "
                "step to judge. Every slot is padding. This is not a score "
                "of zero and it is not a score of one.")
    if sep < 0.05:
        return ("SILENT: a scrambled trajectory scores %.3f against the real "
                "%.3f, a separation of %.3f. On this data the measure cannot "
                "tell them apart, so its validity score is not evidence."
                % (result["discrimination"]["scrambled"], v, sep))
    if v >= 0.95:
        return ("ADMISSIBLE: %.1f%% of object-steps betray nothing, and the "
                "measure separates real from scrambled by %.3f."
                % (100.0 * v, sep))
    if v >= 0.7:
        return ("PARTLY ADMISSIBLE: %.1f%% of object-steps are clean; the "
                "rest break physics the training frames never broke."
                % (100.0 * v))
    return ("NOT ADMISSIBLE: only %.1f%% of object-steps are clean. This "
            "sequence could not have happened." % (100.0 * v))


def _num(x, fmt="%.3f"):
    """A rate, or n/a when nothing was scored (the rates can be None)."""
    return "n/a" if x is None else fmt % x


def _svg(results, path, width=760, row_h=26):
    """One bar per export: validity, with the scrambled control behind it."""
    if not results:
        return
    rows = results[:20]
    h = 46 + len(rows) * row_h
    left, span = 250, float(width - 250 - 70)
    out = ['<svg viewBox="0 0 %d %d" xmlns="http://www.w3.org/2000/svg" '
           'font-family="sans-serif">' % (width, h)]
    out.append('<text x="8" y="18" font-size="13" fill="#444">plan validity '
               '(blue) against a scrambled trajectory (grey)</text>')
    for i, (name, r) in enumerate(rows):
        y = 34 + i * row_h
        label = name if len(name) <= 34 else name[:33] + "…"
        out.append('<text x="8" y="%d" font-size="11" fill="#333">%s</text>'
                   % (y + 14, label.replace("&", "&amp;").replace("<", "&lt;")))
        out.append('<rect x="%d" y="%d" width="%.1f" height="18" fill="#c9ced8"/>'
                   % (left, y, span * (r["discrimination"]["scrambled"] or 0.0)))
        out.append('<rect x="%d" y="%d" width="%.1f" height="12" fill="#1f6feb" '
                   'opacity="0.85"/>' % (left, y + 3, span * (r["validity"] or 0.0)))
        out.append('<text x="%.1f" y="%d" font-size="10" fill="#666">%s</text>'
                   % (left + span + 6, y + 14, _num(r["validity"], "%.2f")))
    out.append('</svg>')
    with open(path, "w") as f:
        f.write("".join(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("exports", nargs="+", help="planner export npz files")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--slack", type=float, default=1.0)
    ap.add_argument("--percentile", type=float, default=95.0,
                    help="displacement percentile for the bound")
    ap.add_argument("--canvas", default="300x200",
                    help="WxH the boxes were rasterised onto, or 'none'")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)

    if a.canvas.lower() == "none":
        w = h = None
    else:
        w, h = (int(v) for v in a.canvas.lower().split("x"))

    results = []
    for p in a.exports:
        name = os.path.basename(p)
        if name.endswith(".npz"):
            name = name[:-4]
        try:
            r = score_export(p, a.test_frac, a.slack, w, h,
                             percentile=a.percentile)
        except SystemExit as e:
            print("skip %s: %s" % (name, e))
            continue
        results.append((name, r))
        print("%-42s validity %s  scrambled %s  sep %s  teleport %s  flicker %s"
              % (name, _num(r["validity"]),
                 _num(r["discrimination"]["scrambled"]),
                 _num(r["discrimination"]["separation"], "%+.3f"),
                 _num(r["teleport_rate"]), _num(r["flicker_rate"])))

    if not results:
        raise SystemExit("nothing scored")

    print("")
    if len(results) == 1:
        print(verdict(results[0][1]))
    else:
        # A verdict for the dataset. A clip with nothing to score is silent
        # and stays out of the medians.
        scored = [(r["validity"], r["discrimination"]["separation"])
                  for _, r in results
                  if r["validity"] is not None
                  and r["discrimination"]["separation"] is not None]
        vals = [v for v, _ in scored]
        seps = [s for _, s in scored]
        loud = [s for s in seps if s >= 0.05]
        print("%d of %d clips are informative (separation >= 0.05); the rest "
              "are SILENT and their validity is not evidence."
              % (len(loud), len(results)))
        if len(scored) < len(results):
            print("%d clips had nothing to score and are left out of the "
                  "medians." % (len(results) - len(scored)))
        if scored:
            print("median separation %.3f, median validity %.3f"
                  % (float(np.median(seps)), float(np.median(vals))))
        if loud:
            informative = [v for v, s in zip(vals, seps) if s >= 0.05]
            print("across the informative clips only, median validity %.3f"
                  % float(np.median(informative)))
        else:
            print("NO clip is informative: on this data the measure is silent "
                  "everywhere and reports nothing about the plans.")

    if a.out_dir:
        if not os.path.isdir(a.out_dir):
            os.makedirs(a.out_dir)
        with open(os.path.join(a.out_dir, "validity.json"), "w") as f:
            json.dump({n: r for n, r in results}, f, indent=2)
        _svg(results, os.path.join(a.out_dir, "validity.svg"))
        print("\nwrote %s/validity.json and validity.svg" % a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
