"""
compare_word_models.py -- evidence for our choice of word model (float, PTQ or QAT, and how many bits).

    python compare_word_models.py

Runs the notebook's own cells (our five quantiser functions and the given training code), so the models are
made exactly as in project_models.ipynb. It never writes model_word.npz. For each model it gives:
  clips    accuracy on the held-out clips
  sure     average probability of the winning class on those clips
  stream   action F1 with our final settings and gesture model, average of days 1 and 3-8 (day 2 kept out)
Results go to word_model_comparison.json.
"""
import json

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from doorbell_twin import DEFAULTS, FRAMES, FS, HOP, MELS, MFCC, NFFT, WIN
from door_scene import scene_name
from features import features
from score_scene import score
from team_audio import CLASSES, clip_list, get_clip, get_test_clip, test_clip_list
from tune_tools import batch_probs, f1, probs_for_day, replay, truth_for_day

TEAM, DAYS, SIZES = 19, (1, 3, 4, 5, 6, 7, 8), [637, 64, 32, 6]
torch.set_num_threads(2)
nb = json.load(open("project_models.ipynb", encoding="utf-8"))
import torch.nn as nn
code = ["".join(c["source"]) for c in nb["cells"]]
exec(code[3]); exec(code[6])                       # our five functions; the shared training code
def quantise_input(A, in_scale): return np.clip(np.floor(A / in_scale + 0.5), -127, 127).astype(np.int8)


class Wrapped:                                     # what batch_probs needs
    def __init__(self, L): self.L, self.mu, self.sd = L, MU, SD


def softmax(s):
    e = np.exp(s - s.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


f = lambda x: features(x, FS, WIN, HOP, NFFT, MELS, MFCC).astype(np.float32)
X = np.array([f(get_clip(TEAM, c, 16000, antialias=True, variant=v)) for v in range(5) for c, _ in clip_list(TEAM)])
y = np.array([CLASSES.index(l) for v in range(5) for _, l in clip_list(TEAM)])
Xt = np.array([f(get_test_clip(TEAM, t)) for t, _ in test_clip_list(TEAM)])
yt = np.array([CLASSES.index(l) for _, l in test_clip_list(TEAM)])
MU, SD = X.mean(axis=(0, 1)).astype(np.float32), X.std(axis=(0, 1)).astype(np.float32)
n = lambda A: ((A - MU) / SD).reshape(len(A), -1).astype(np.float32)
print(f"{len(X)} training clips, {len(Xt)} held-out clips (one clip = {100 / len(Xt):.1f} points)")

mfcc = {d: f(np.load(f"{scene_name(TEAM, d)}.npz")["audio"].astype(np.float32) / 32767) for d in DAYS}
windows = {d: np.stack([m[j - FRAMES + 1:j + 1] for j in range(FRAMES - 1, len(m))]) for d, m in mfcc.items()}


def stream(probs_of):
    F, right, wrong = [], 0, 0
    for d in DAYS:
        wt, _, gt, gp = probs_for_day(TEAM, d)
        s = score(replay((wt, probs_of(windows[d]), gt, gp), DEFAULTS), truth_for_day(TEAM, d))
        F.append(f1(s)); right += s["actions"]["correct"]; wrong += s["actions"]["false"]
    return round(float(np.mean(F)), 3), right, wrong


torch.manual_seed(TEAM); fl = train(MLP(SIZES), n(X), y, 60, 1e-3, TEAM); P = params_of(fl)
act = calibrate(P, n(X)[np.random.default_rng(0).choice(len(X), 300, replace=False)])
rows = []


def add(name, scores, probs_of, weight_bytes):
    F, right, wrong = stream(probs_of)
    rows.append(dict(model=name, clips=round(accuracy(scores, yt), 3), sure=round(float(softmax(scores).max(1).mean()), 3),
                     stream_f1=F, actions_right=right, actions_wrong=wrong, weight_bytes=weight_bytes))
    print(rows[-1], flush=True)


n_w = sum(W.size for W, _ in P); n_b = sum(b.size for _, b in P)
add("float", float_forward(P, n(Xt)), lambda A: softmax(float_forward(P, n(A))), 4 * (n_w + n_b))
for bits in (8, 6, 4, 3, 2):
    L = quantise(P, act, bits)
    add(f"ptq{bits}", int_forward(L, quantise_input(n(Xt), L[0]["in_scale"])), lambda A: batch_probs(Wrapped(L), A), n_w + 4 * n_b)
    m = MLP(SIZES); m.load_state_dict(fl.state_dict()); m.fq = dict(bits=bits, act_max=act)
    Q = quantise(params_of(train(m, n(X), y, 15, 3e-4, TEAM + 1000)), act, bits)
    add(f"qat{bits}", int_forward(Q, quantise_input(n(Xt), Q[0]["in_scale"])), lambda A: batch_probs(Wrapped(Q), A), n_w + 4 * n_b)
    if bits == 8:
        d = np.load("model_word.npz")
        print("   qat8 here is the same model as model_word.npz:", all(np.array_equal(Q[i]["Wq"], d[f"Wq{i}"]) for i in range(3)))
json.dump(dict(held_out_clips=len(Xt), days=DAYS, rows=rows), open("word_model_comparison.json", "w"), indent=1)
