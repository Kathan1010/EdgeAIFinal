"""
tune_tools.py -- fast detection tuning on the twin (our addition to the kit).

The twin re-runs both models for every setting it tries. Here both models run ONCE on every window
of a day (hop 1), with exactly the twin's integer arithmetic, and are cached; any detection setting
is then simulated in milliseconds by picking every hop-th window. replay() returns the same events
and actions as doorbell_twin.run_twin for the same settings. Settings not given are the KIT's defaults.
"""
import json
import os

import numpy as np

from doorbell_twin import KIT_DEFAULTS, FRAMES, FS, HOP, WIN, MELS, MFCC, NFFT, Detector, Door, Model
from door_scene import scene_name
from features import features
from team_audio import CLASSES as WORDS
from team_motion import GESTURES


def batch_probs(model, X):
    """Model.__call__ for many windows at once. X: (n, frames, channels)."""
    x = ((X.astype(np.float32) - model.mu) / model.sd).reshape(len(X), -1)
    L = model.L
    h = np.clip(np.floor(x / np.float32(L[0]["in_scale"]) + np.float32(0.5)), -127, 127).astype(np.int32)
    for i, l in enumerate(L):
        acc = h @ l["Wq"].T.astype(np.int32) + l["bq"]
        if i < len(L) - 1:
            M = np.float32(l["in_scale"] * l["w_scale"] / L[i + 1]["in_scale"])
            h = np.clip(np.floor(acc.astype(np.float32) * M + np.float32(0.5)), 0, 127).astype(np.int32)
        else:
            s = acc.astype(np.float32) * np.float32(l["in_scale"] * l["w_scale"])
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def probs_for_day(team, day, word_path="model_word.npz", gest_path="model_gesture.npz"):
    """Probabilities of both models on every window of the day, cached in tune_cache_<scene>.npz."""
    name = scene_name(team, day)
    cache = f"tune_cache_{name}.npz"
    stamp = np.array([os.path.getmtime(word_path), os.path.getmtime(gest_path), os.path.getmtime(f"{name}.npz")])
    if os.path.exists(cache):
        c = np.load(cache)
        if np.array_equal(c["stamp"], stamp): return c["wt"], c["wp"], c["gt"], c["gp"]
    sc = np.load(f"{name}.npz")
    wm, gm = Model(word_path), Model(gest_path)
    mf = features(sc["audio"].astype(np.float32) / 32767, FS, WIN, HOP, NFFT, MELS, MFCC).astype(np.float32)
    js = np.arange(FRAMES - 1, len(mf))
    wp = np.concatenate([batch_probs(wm, np.stack([mf[j - FRAMES + 1:j + 1] for j in js[i:i + 2000]]))
                         for i in range(0, len(js), 2000)])
    wt = (js * HOP + WIN) / FS
    imu = sc["imu"]
    gj = np.arange(99, len(imu))
    gp = np.concatenate([batch_probs(gm, np.stack([imu[j - 99:j + 1] for j in gj[i:i + 2000]]))
                         for i in range(0, len(gj), 2000)])
    gt = (gj + 1) / 50.0
    np.savez(cache, stamp=stamp, wt=wt, wp=wp, gt=gt, gp=gp)
    return wt, wp, gt, gp


class ClassCoolDetector(Detector):
    """Candidate door_logic.h change: the cool-down blocks only the SAME label again; a different
    label may fire at once (a tilt right after a wrong 'circle' is no longer lost)."""
    def __init__(self, *a):
        super().__init__(*a)
        self.last_lab = None

    def step(self, t, p):
        k = int(np.argmax(p)); lab = self.labels[k]
        if lab in self.ignore or p[k] < self.thr:
            self.last, self.run = None, 0
            return None
        self.run = self.run + 1 if lab == self.last else 1
        self.last = lab
        if self.run >= self.need and (lab != self.last_lab or t - self.last_fire >= self.cool - 1e-3):
            self.last_fire, self.run, self.last_lab = t, 0, lab
            return lab, float(p[k])
        return None


def replay(cached, settings, door_cls=Door, det_cls=Detector):
    """The twin's detection + door rules on cached probabilities. Same output format as run_twin."""
    wt, wp, gt, gp = cached
    S = dict(KIT_DEFAULTS, **settings)
    wd = det_cls(WORDS, ("_unknown", "_silence"), S["word_thr"], int(S["word_need"]), S["word_cool"])
    gd = det_cls(GESTURES, ("idle",), S["gest_thr"], int(S["gest_need"]), S["gest_cool"],
                 "tilt" if S["tilt_free"] else None)
    door = door_cls(S["awake"])
    tl = [(wt[i], "word", i) for i in range(0, len(wt), int(S["word_hop"]))]
    tl += [(gt[i], "gesture", i) for i in range(0, len(gt), int(S["gest_hop"]))]
    tl.sort(key=lambda x: x[0])
    events, actions = [], []
    for t, kind, i in tl:
        t = float(t)
        hit = wd.step(t, wp[i]) if kind == "word" else gd.step(t, gp[i])
        if hit:
            events.append(dict(t=round(t, 3), kind=kind, label=hit[0], conf=round(hit[1], 3)))
            act = door.on_event(t, kind, hit[0])
            if act: actions.append(dict(t=round(t, 3), action=act))
    return dict(source="replay", settings=S, events=events, actions=actions)


def truth_for_day(team, day):
    return json.load(open(f"{scene_name(team, day)}_truth.json"))


def f1(s):
    a = s["actions"]
    return 2 * a["recall"] * a["precision"] / max(a["recall"] + a["precision"], 1e-9)
