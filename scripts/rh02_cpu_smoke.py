"""RH02 EXP-001: bounded M01/T01 ID learnability smoke, no final OOD data."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import subprocess
import time

import torch
from torch import nn

from h5mesh.architectures.torch_models import SequenceModel
from h5mesh.datasets.programs import MOD, check_disjoint, execute, generate

OPS = {"ADD": 97, "SUB": 98, "MUL": 99}
QUERY = 100
BASE = "df8710e34b032507f0c5a30b3d6e30c234f452dd"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def independent_label(p):
    a, b = 1, 0
    for op, n in p.ops:
        m, k = {"ADD":(1,n), "SUB":(1,-n), "MUL":(n,0)}[op]
        a, b = m*a % MOD, (m*b+k) % MOD
    return (a*p.initial[0]+b) % MOD

def tensors(programs):
    sizes = defaultdict(list)
    for p in programs:
        y, = execute(p)
        if independent_label(p) != y:
            raise AssertionError(f"oracle disagreement: {p.identity}")
        x = [*p.initial]
        for op, n in p.ops:
            x.extend((OPS[op], n))
        x.append(QUERY)
        sizes[len(p.ops)].append((x,y))
    return {k: (torch.tensor([x for x,y in rows]),torch.tensor([y for x,y in rows]))
            for k,rows in sorted(sizes.items())}

def evaluate(model, tensors_by_size):
    model.eval()
    slices = {}
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for size, (xs, ys) in tensors_by_size.items():
            s, c, n = 0.0, 0, len(ys)
            for x,y in zip(xs.split(64),ys.split(64),strict=True):
                p = model(x)
                s += nn.functional.cross_entropy(p,y,reduction="sum").item()
                c += int((p.argmax(-1)==y).sum())
            slices[size] = {"loss": s/n, "correct": c, "n": n, "accuracy": c/n}
            loss_sum += s
            correct += c
            total += n
    return {"loss":loss_sum/total,"correct":correct,"n":total,
            "accuracy":correct/total,"by_length":slices}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    blob = args.config.read_bytes()
    cfg = json.loads(blob)
    if (cfg["paid_budget"] != 0 or not 1 <= cfg["cpu_threads"] <= 2
        or not 1 <= cfg["steps"] <= 1200 or not 1 <= cfg["overfit_steps"] <= 200
        or not 1 <= cfg["wall_timeout_seconds"] <= 180 or args.output.exists()):
        raise ValueError("CPU budget exceeded or output already exists")
    def timeout(signum, frame):
        raise TimeoutError("EXP-001 CPU smoke exceeded wall-clock cap")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(cfg["wall_timeout_seconds"])
    start = time.perf_counter()
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sets = {d:list(generate("T01",cfg["data_seeds"][d],n,*cfg["lengths"]))
            for d,n in cfg["sample_counts"].items()}
    check_disjoint(*sets.values())
    groups = {d:tensors(ds) for d,ds in sets.items()}
    tally=Counter(execute(x)[0] for x in sets["train"])
    maj=tally.most_common(1)[0][0]
    baseline={"uniform_loss":math.log(MOD),"uniform_accuracy":1/MOD, "majority_class":maj,
              "id_majority_accuracy":sum(execute(p)[0]==maj for p in sets["id"])/len(sets["id"])}

    def new():
        torch.manual_seed(cfg["model_seed"])
        return SequenceModel("M01",1,101,MOD,width=cfg["width"],heads=cfg["heads"])
    def fit(model, opt, x, y):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.cross_entropy(model(x),y)
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite training loss")
        loss.backward()
        opt.step()
        return loss.item()
    # Plumbing control only: independently initialized model, one repeated batch.
    x0,y0=groups["train"][2]
    control={2:(x0[:64],y0[:64])}
    m=new()
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["learning_rate"])
    a=evaluate(m,control)
    for _ in range(cfg["overfit_steps"]):
        fit(m,opt,x0[:64],y0[:64])
    b=evaluate(m,control)

    m=new()
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["learning_rate"])
    rng=random.Random(cfg["shuffle_seed"])
    sizes=list(groups["train"])
    train_probe={k:(x[:64],y[:64]) for k,(x,y) in groups["train"].items()}
    points=[]
    total_examples=0
    for step in range(cfg["steps"]+1):
        if step in cfg["checkpoints"]:
            points.append({"step":step,"examples_seen":total_examples,
                           "train_probe":evaluate(m,train_probe),"dev":evaluate(m,groups["dev"])})
        if step==cfg["steps"]:
            break
        k=rng.choice(sizes)
        x,y=groups["train"][k]
        idx=rng.sample(range(len(y)),cfg["batch_size"])
        fit(m,opt,x[idx],y[idx])
        total_examples+=len(idx)
    # No model selection by ID; no long-length OOD set is generated or examined.
    final=evaluate(m,groups["id"])
    output={"config":cfg,"config_sha256":sha(blob),
            "script_sha256":sha(Path(__file__).read_bytes()),
            "base_commit":BASE,"actual_checkout_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "environment":{"torch":str(torch.__version__),"device":"cpu","parameters":sum(p.numel() for p in m.parameters()),"elapsed_seconds":round(time.perf_counter()-start,3)},
            "datasets":{d:{"n":len(ds),"dataset_sha256":sha("\n".join(x.identity for x in ds).encode()),
                           "mul_zero":sum(("MUL",0) in x.ops for x in ds)} for d,ds in sets.items()},
            "oracle_match_n":sum(map(len,sets.values())),"cross_split_exact_duplicates":0,
            "baseline":baseline,"overfit_control":{"initial":a,"final":b},
            "curves":points,"id_final":final,
            "formal_ood_used":False,"paid_budget_used":0}
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(output,f,indent=2,allow_nan=False)
        f.write("\n")
    signal.alarm(0)
if __name__=="__main__":
    main()
