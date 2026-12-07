"""Frozen CPU-only ADD/SUB training-budget extension, with dev-only model scoring."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time

import torch
from torch import nn
from torch.nn import functional as F

from h5mesh.architectures.torch_models import SequenceModel
from h5mesh.datasets.programs import MOD, Program, execute

SPLITS = ("train", "dev", "test")
BASE = "dbe20c3b73b487b9f66b7bbc7e0514772404589d"
SEEDS = (11, 23, 47)
BATCH, STEPS, WIDTH, HEADS = 64, 4800, 64, 4
CHECKPOINTS = (0, 300, 600, 900, 1200, 2400, 3600, STEPS)
DATA_SEED = 20261206
SHUFFLE_SEED = 70097


def permutation(next_u32):
    p = list(range(49))
    for i in range(48, 0, -1):
        j = next_u32() % (i + 1)
        p[i], p[j] = p[j], p[i]
    return p


def dataset():
    state = DATA_SEED

    def next_u32():
        nonlocal state
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        return state

    def mag(x):
        x %= MOD
        return min(x, MOD - x)

    p, order = permutation(next_u32), permutation(next_u32)
    rank = {color: i for i, color in enumerate(order)}
    data = {s: [] for s in SPLITS}
    group_split = {}
    for a in range(MOD):
        for b in range(MOD):
            i = rank[(p[mag(a+b)] + p[mag(a-b)]) % 49]
            s = SPLITS[0 if i < 39 else 1 if i < 44 else 2]
            assert group_split.setdefault(tuple(sorted((mag(a), mag(b)))), s) == s
            data[s].extend(((a, b, 97, (a+b) % MOD), (a, b, 98, (a-b) % MOD)))
    assert [len(data[s]) for s in SPLITS] == [14978, 1920, 1920]
    assert Counter(group_split.values()) == dict(zip(SPLITS, (975,125,125), strict=True))
    seen = set()
    for i, (s, rows) in enumerate(data.items()):
        for a, b, op, _ in rows:
            assert (a,b,op) not in seen
            seen.add((a,b,op))
        for op in (97,98):
            part = [(a,b,y) for a,b,o,y in rows if o == op]
            assert 2*len(part) == len(rows)
            assert {r[0] for r in part} == {r[1] for r in part} == set(range(MOD))
            assert (min(Counter(r[2] for r in part).values()),
                    max(Counter(r[2] for r in part).values())) == ((77,78) if i == 0 else (9,10))
    rows = [r for s in SPLITS for r in data[s]]
    assert len(seen) == len(rows) == 2*MOD**2
    assert all(execute(Program("T01", (a,), ((("ADD" if o == 97 else "SUB"), b),))) == (y,)
               for a, b, o, y in rows)
    a,b,o,y = torch.tensor(rows).T
    theta = torch.arange(MOD, dtype=torch.float64) * (2 * math.pi / MOD)
    z = torch.polar(torch.ones_like(theta), theta)
    zb = torch.where(o == 97, z[b], z[b].conj())
    pred = ((z[a] * zb)[:, None] * z.conj()).real.argmax(1)
    assert torch.equal(pred, y)
    return data


class OperandFeatures(nn.Embedding):
    def __init__(self, original, mode):
        super().__init__(original.num_embeddings, original.embedding_dim,
                         _weight=original.weight.detach().clone())
        theta = torch.arange(MOD) * (2 * math.pi / MOD)
        extra = torch.zeros_like(self.weight)
        if mode != "token_only":
            features = torch.stack((theta.cos(), theta.sin()), 1) * 2
            if mode == "token_plus_shuffled_circle":
                perm = list(range(MOD))
                random.Random(SHUFFLE_SEED).shuffle(perm)
                features = features[perm]
            extra[:MOD, :2] = features
        self.register_buffer("extra", extra)

    def forward(self, tokens):
        return super().forward(tokens) + F.embedding(tokens, self.extra)


def tensors(rows):
    a, b, op, y = torch.tensor(rows).T
    x = torch.stack((a, op, b, torch.full_like(a, 100)), 1)
    return x, y


@torch.no_grad()
def score(model, xy):
    model.eval()
    x, y = xy
    logits = torch.cat([model(batch) for batch in x.split(256)])
    dist = (logits.argmax(1) - y).abs()
    hits = dist.eq(0)
    near = torch.minimum(dist, MOD-dist) <= 1
    losses = F.cross_entropy(logits, y, reduction="none")
    add = x[:, 1] == 97
    raw = x[:,0] + torch.where(add, x[:,2], -x[:,2])
    wrap = (raw < 0) | (raw >= MOD)
    ans = {}
    for key, mask in (("all", torch.ones_like(wrap)), ("wrap", wrap), ("no_wrap", ~wrap),
                     ("add", add), ("sub", ~add), ("add_wrap", add & wrap),
                     ("add_no_wrap", add & ~wrap), ("sub_wrap", ~add & wrap),
                     ("sub_no_wrap", ~add & ~wrap)):
        k, n = int(hits[mask].sum()), int(mask.sum())
        ans[key] = {"correct": k, "n": n, "accuracy": k/n,
                    "loss": float(losses[mask].mean()),
                    "within_one": int(near[mask].sum())}
    return ans


def fit(train, dev, seed, mode):
    torch.manual_seed(seed)
    model = SequenceModel("M01", 1, 101, MOD, width=WIDTH, heads=HEADS)
    model.token = OperandFeatures(model.token, mode)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    rng = random.Random(seed + 1000)
    probe_rng = random.Random(seed + 2000)
    x, y = train
    probe_idx = probe_rng.sample(range(len(x)), 384)
    probe = x[probe_idx], y[probe_idx]
    trace, best, state = [], None, None
    for step in range(STEPS + 1):
        if step in CHECKPOINTS:
            d = score(model, dev)
            trace.append({"step": step, "train_probe": score(model, probe)["all"], "dev": d})
            key = (d["all"]["correct"], -d["all"]["loss"])
            if best is None or key > best:
                best = key
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_step = step
        if step < STEPS:
            model.train()
            ii = rng.sample(range(len(x)), BATCH)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ii]), y[ii])
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            opt.step()
    model.load_state_dict(state)
    return model, {"seed": seed, "params": sum(p.numel() for p in model.parameters()),
                   "trace": trace, "dev_selected_step": best_step}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("Output already exists")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, commit], check=True)
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ds = dataset()
    train, dev = tensors(ds["train"]), tensors(ds["dev"])
    names = ("token_plus_circle", "token_plus_shuffled_circle")
    arms = {name: [] for name in names}
    for name in names:
        for seed in SEEDS:
            _, record = fit(train, dev, seed, name)
            arms[name].append(record)
            print(json.dumps({"arm":name,"seed":seed,"curve":[(v["step"],v["dev"]["all"]["correct"])
                  for v in record["trace"]]}), flush=True)
    meta = {}
    for s, rows in ds.items():
        counts = Counter(y for _, _, _, y in rows)
        meta[s] = {"rows":len(rows), "groups": len({tuple(sorted((min(a, MOD-a),min(b,MOD-b)))) for a,b,_,_ in rows}),
                   "labels":dict(sorted(counts.items())),
                   "sha256":sha(json.dumps(rows, separators=(",", ":")).encode())}
    train_majority = min(meta["train"]["labels"], key=lambda k:(-meta["train"]["labels"][k],k))
    out = {"experiment":"RH02-T01-ADD-SUB-DEV-BUDGET-20261207", "checkout":commit, "base":BASE,
           "script_sha256":sha(Path(__file__).read_bytes()), "python": platform.python_version(),
           "torch":str(torch.__version__), "device":"cpu", "threads":2, "paid_compute":0,
           "wall_seconds":round(time.perf_counter()-t0,3),
           "config":{"dataset_seed":DATA_SEED,"modulus":MOD,"seeds":SEEDS,"steps":STEPS,
                     "batch":BATCH,"width":WIDTH,"heads":HEADS,"lr":.001,"weight_decay":.01,
                     "checkpoints":CHECKPOINTS,"circle_operand_scale":2,"shuffle_seed":SHUFFLE_SEED},
           "dataset":meta,"oracle_correct":2*MOD**2,"uniform_accuracy":1/MOD,
           "majority_dev_correct":meta["dev"]["labels"][train_majority],
           "test_model_evaluations":0, "uniform_within_one_accuracy":3/MOD,
           "majority_label":train_majority,
           "oracle_used_as_learned_input":False,"arms":arms}
    with a.output.open("x") as fp:
        json.dump(out, fp, separators=(",", ":"), allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
