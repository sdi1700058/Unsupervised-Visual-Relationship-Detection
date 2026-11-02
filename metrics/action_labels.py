"""The action label of each export row, for successor prediction.

The labels come from the dataset, never from the latents. Something-Else
gives the template of each clip. HA-ViD gives the primitive task of each
clip, or its atomic actions. KIT gives the action of the hand at each frame.
VidVRD has no labels. A row with no label holds the empty string.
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


def _start_table(segments):
    """`{start frame: label}`, the first segment wins."""
    table = {}
    for start, _end, label in segments:
        table.setdefault(start, label)
    return table


def _frame_table(segments):
    """`{frame: label}` of the first segment that holds each frame."""
    table = {}
    for start, end, label in reversed(segments):
        for t in range(start, end + 1):
            table[t] = label
    return table


def havid_labels(frame_ids, temporal_root=HAVID_TEMPORAL, level="pt"):
    """The HA-ViD label of each row.

    "pt" gives the primitive task of the clip, "aa" the atomic action at the
    frame. Frame t of the clip is frame start + t of the video.
    """
    if level not in ("pt", "aa"):
        raise ValueError("level %r is not pt or aa" % level)
    tables = {}
    out = []
    for fid in frame_ids:
        m = HAVID_CLIP.match(clip_of(fid))
        if m is None:
            raise ValueError("not an HA-ViD role clip: %r" % clip_of(fid))
        video, hand = m.group("video"), m.group("hand")
        start = int(m.group("start"))
        view, stem = HAVID_VIEW[video[-2:]], video[:-2]
        key = (stem, view, hand)
        if key not in tables:
            folder = "view%d_%s_%s" % (view, hand, level)
            name = "%s_view%d_%s_%s_temporal.txt" % (stem, view, hand, level)
            with open(os.path.join(temporal_root, folder,
                                   "temporal_timestamps", name)) as f:
                segments = read_segments(f.read())
            tables[key] = (_start_table(segments) if level == "pt"
                           else _frame_table(segments))
        t = start if level == "pt" else start + frame_of(fid)
        out.append(tables[key].get(t, ""))
    return np.array(out)


def kit_labels(frame_ids, labels_root=KIT_LABELS):
    """The KIT action of the hand of the clip at each row.

    Frame t of the clip is frame start + t of the take. A frame that the
    label file leaves unlabelled holds "".
    """
    tables = {}
    out = []
    for fid in frame_ids:
        m = KIT_CLIP.match(clip_of(fid))
        if m is None:
            raise ValueError("not a KIT role clip: %r" % clip_of(fid))
        base = os.path.join("subject_%d" % int(m.group("subject")),
                            m.group("task"), "take_%d" % int(m.group("take")))
        if base not in tables:
            with open(os.path.join(labels_root, base + ".json")) as f:
                actions = read_actions(json.load(f))
            tables[base] = dict((h, _frame_table(segments))
                                for h, segments in actions.items())
        hand = "left_hand" if m.group("hand") == "lh" else "right_hand"
        t = int(m.group("start")) + frame_of(fid)
        action = tables[base].get(hand, {}).get(t)
        out.append("" if action is None else action)
    return np.array(out)


def labels_for(dataset, frame_ids, level="pt"):
    """The label of each row for one dataset. VidVRD gives None.

    `level` is for HA-ViD only: "pt" is the primitive task, "aa" the atomic
    action.
    """
    if dataset == "se":
        return se_labels(frame_ids, se_templates())
    if dataset == "havid":
        return havid_labels(frame_ids, level=level)
    if dataset == "kit":
        return kit_labels(frame_ids)
    if dataset == "vidvrd":
        return None
    raise ValueError("dataset %r is not se, havid, kit or vidvrd" % dataset)
