"""The action label of each export row, for successor prediction.

Section 5.1 of `workbench/notes/plans/2026-10-30-evaluation-design.md` needs
one action label for each transition, from the dataset and not from the
latents. Something-Else gives the template of each clip. HA-ViD gives the
primitive task of each clip, or the atomic actions as an option. KIT gives
the action of the hand of each clip at each frame. VidVRD has no labels. A
row with no label holds the empty string. The default folders sit under the
repository root, so the commands work from any folder.

numpy and the standard library, Python 3.6.
"""

import json
import os
import re

import numpy as np

from metrics.sources import clip_of, frame_of
from tools.datasets.convert_havid import read_segments
from tools.datasets.convert_kit3d import read_actions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SSV2 = os.path.join(ROOT, "data", "video", "ssv2", "raw")
HAVID_TEMPORAL = os.path.join(ROOT, "data", "video", "ha_vid", "ext",
                              "HAViD_temporalAnnotation")
KIT_LABELS = os.path.join(ROOT, "data", "video", "kit_bimanual", "ext",
                          "bimacs_rgbd_data_ground_truth")

HAVID_CLIP = re.compile(r"^(?P<video>.+)_pt(?P<start>\d{6})_(?P<hand>lh|rh)$")
KIT_CLIP = re.compile(r"^s(?P<subject>\d+)_(?P<task>.+)_take(?P<take>\d+)"
                      r"_c(?P<start>\d{6})_(?P<hand>lh|rh)$")
HAVID_VIEW = {"M0": 0, "S1": 1, "S2": 2}


def se_templates(ssv2_dir=SSV2):
    """`{video id: template}` from the SSv2 train and validation files."""
    out = {}
    for name in ("train.json", "validation.json"):
        with open(os.path.join(ssv2_dir, name)) as f:
            for item in json.load(f):
                out[str(item["id"])] = item["template"]
    return out


def se_labels(frame_ids, templates):
    """The template of the clip of each row, or "" for a clip with none."""
    return np.array([templates.get(clip_of(f), "") for f in frame_ids])


def havid_labels(frame_ids, temporal_root=HAVID_TEMPORAL, level="pt"):
    """The HA-ViD label of each row.

    `level="pt"` gives the primitive task code of the clip. `level="aa"`
    gives the atomic action that holds the frame. Frame t of the clip is
    frame start + t of the video.
    """
    if level not in ("pt", "aa"):
        raise ValueError("level %r is not pt or aa" % level)
    cache = {}
    out = []
    for fid in frame_ids:
        m = HAVID_CLIP.match(clip_of(fid))
        if m is None:
            raise ValueError("not an HA-ViD role clip: %r" % clip_of(fid))
        video, hand = m.group("video"), m.group("hand")
        start = int(m.group("start"))
        view, stem = HAVID_VIEW[video[-2:]], video[:-2]
        key = (stem, view, hand)
        if key not in cache:
            folder = "view%d_%s_%s" % (view, hand, level)
            name = "%s_view%d_%s_%s_temporal.txt" % (stem, view, hand, level)
            with open(os.path.join(temporal_root, folder,
                                   "temporal_timestamps", name)) as f:
                cache[key] = read_segments(f.read())
        if level == "pt":
            codes = [c for s, _e, c in cache[key] if s == start]
        else:
            t = start + frame_of(fid)
            codes = [c for s, e, c in cache[key] if s <= t <= e]
        out.append(codes[0] if codes else "")
    return np.array(out)


def kit_labels(frame_ids, labels_root=KIT_LABELS):
    """The KIT action of the hand of the clip at each row.

    Frame t of the clip is frame start + t of the take. A frame that the
    label file leaves unlabelled holds "".
    """
    cache = {}
    out = []
    for fid in frame_ids:
        m = KIT_CLIP.match(clip_of(fid))
        if m is None:
            raise ValueError("not a KIT role clip: %r" % clip_of(fid))
        base = os.path.join("subject_%d" % int(m.group("subject")),
                            m.group("task"), "take_%d" % int(m.group("take")))
        if base not in cache:
            with open(os.path.join(labels_root, base + ".json")) as f:
                cache[base] = read_actions(json.load(f))
        hand = "left_hand" if m.group("hand") == "lh" else "right_hand"
        t = int(m.group("start")) + frame_of(fid)
        acts = [a for s, e, a in cache[base].get(hand, []) if s <= t <= e]
        out.append(acts[0] if acts and acts[0] is not None else "")
    return np.array(out)


def labels_for(dataset, frame_ids, level="pt"):
    """The label of each row for one dataset. VidVRD gives None."""
    if dataset == "se":
        return se_labels(frame_ids, se_templates())
    if dataset == "havid":
        return havid_labels(frame_ids, level=level)
    if dataset == "kit":
        return kit_labels(frame_ids)
    if dataset == "vidvrd":
        return None
    raise ValueError("dataset %r is not se, havid, kit or vidvrd" % dataset)
