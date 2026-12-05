"""Frozen, CPU-only, one-step modular ADD representation diagnostic."""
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
BASE = "6e8d46ce75d60ea49c89d809b640a15755d977f5"
SEEDS = (11, 23, 47)
BATCH, STEPS, WIDTH, HEADS = 64, 1200, 64, 4
CHECKPOINTS = (0, 300, 600, 900, STEPS)
DATA_SEED = 20261205


def dataset():
    rng = random.Random(DATA_SEED)
    data = {s: [] for s in SPLITS}
    for y in range(MOD):
        groups = [(a, (y-a) % MOD, y) for a in range(MOD)
                  if a <= (y-a) % MOD]
        assert len(groups) == 49
        diagonal, = [g for g in groups if g[0] == g[1]]
        groups.remove(diagonal)
        rng.shuffle(groups)
        diag_split = {8: "dev", 9: "test"}.get(y % 10, "train")
        i = 0
        for s, count in zip(SPLITS, (39, 5, 5), strict=True):
            n = count - (s == diag_split)
            for a, b, target in groups[i:i+n]:
                data[s].extend(((a, b, target), (b, a, target)))
            if s == diag_split:
                data[s].append(diagonal)
            i += n
        assert i == 48
    assert [len(data[s]) for s in SPLITS] == [7487, 961, 961]
    pair_to_split = {}
    for s, rows in data.items():
        assert {r[0] for r in rows} == {r[1] for r in rows} == set(range(MOD))
        for a, b, _ in rows:
            key = tuple(sorted((a, b)))
            assert pair_to_split.setdefault(key, s) == s
    rows = [r for s in SPLITS for r in data[s]]
    assert len({r[:2] for r in rows}) == MOD**2 == len(rows)
    assert all(execute(Program("T01", (a,), (("ADD", b),))) == (y,)
               for a, b, y in rows)
    abc = torch.tensor(rows)
    theta = torch.arange(MOD, dtype=torch.float64) * (2 * math.pi / MOD)
    z = torch.polar(torch.ones_like(theta), theta)
    pred = ((z[abc[:, 0]] * z[abc[:, 1]])[:, None] * z.conj()).real.argmax(1)
    assert torch.equal(pred, abc[:, 2])
    return data


class OperandFeatures(nn.Embedding):
    def __init__(self, original, circular):
        super().__init__(original.num_embeddings, original.embedding_dim,
                         _weight=original.weight.detach().clone())
        theta = torch.arange(MOD) * (2 * math.pi / MOD)
        extra = torch.zeros_like(self.weight)
        if circular:
            extra[:MOD, :2] = torch.stack((theta.cos(), theta.sin()), 1) * 2
        self.register_buffer("extra", extra)

    def forward(self, tokens):
        return super().forward(tokens) + F.embedding(tokens, self.extra)


def tensors(rows):
    a, b, y = torch.tensor(rows).T
    x = torch.stack((a, torch.full_like(a, 97), b, torch.full_like(a, 100)), 1)
    return x, y


@torch.no_grad()
def score(model, xy):
    model.eval()
    x, y = xy
    logits = torch.cat([model(batch) for batch in x.split(256)])
    hits = logits.argmax(1).eq(y)
    losses = F.cross_entropy(logits, y, reduction="none")
    wrap = x[:, 0] + x[:, 2] >= MOD
    ans = {}
    for key, mask in (("all", torch.ones_like(wrap)), ("wrap", wrap), ("no_wrap", ~wrap)):
        k, n = int(hits[mask].sum()), int(mask.sum())
        ans[key] = {"correct": k, "n": n, "accuracy": k/n,
                    "loss": float(losses[mask].mean())}
    return ans


def fit(train, dev, seed, circular):
    torch.manual_seed(seed)
    model = SequenceModel("M01", 1, 101, MOD, width=WIDTH, heads=HEADS)
    model.token = OperandFeatures(model.token, circular)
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
    fitted = [(name, *fit(train, dev, seed, circular))
              for name, circular in (("token_only", False), ("token_plus_circle", True))
              for seed in SEEDS]
    # Test scores are calculated only after all model/seed checkpoints are frozen.
    test = tensors(ds["test"])
    arms = {name: [] for name in ("token_only", "token_plus_circle")}
    for name, model, record in fitted:
        arms[name].append({**record, "test": score(model, test)})
    meta = {}
    for s, rows in ds.items():
        counts = Counter(y for _, _, y in rows)
        meta[s] = {"rows":len(rows), "groups": len({tuple(sorted((a,b))) for a,b,_ in rows}),
                   "labels":dict(sorted(counts.items())),
                   "sha256":sha(json.dumps(rows, separators=(",", ":")).encode())}
    train_majority = min(meta["train"]["labels"], key=lambda k:(-meta["train"]["labels"][k],k))
    out = {"experiment":"RH02-T01-ONE-ADD-20261205", "checkout":commit, "base":BASE,
           "script_sha256":sha(Path(__file__).read_bytes()), "python": platform.python_version(),
           "torch":str(torch.__version__), "device":"cpu", "threads":2, "paid_compute":0,
           "wall_seconds":round(time.perf_counter()-t0,3),
           "config":{"dataset_seed":DATA_SEED,"modulus":MOD,"seeds":SEEDS,"steps":STEPS,
                     "batch":BATCH,"width":WIDTH,"heads":HEADS,"lr":.001,"weight_decay":.01,
                     "checkpoints":CHECKPOINTS,"circle_operand_scale":2},
           "dataset":meta,"oracle_correct":MOD**2,"uniform_accuracy":1/MOD,
           "majority_test_correct":meta["test"]["labels"][train_majority],
           "majority_label":train_majority,
           "oracle_used_as_learned_input":False,"arms":arms}
    with a.output.open("x") as fp:
        json.dump(out, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
