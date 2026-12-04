"""Bounded exploratory M01 comparison on a frozen, public two-step dataset."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import signal
import subprocess
import time

import torch
import torch.nn.functional as F

from h5mesh.architectures.torch_models import SequenceModel
from h5mesh.datasets.programs import MOD, Program, execute

TOK = {"ADD":97, "SUB":98, "MUL":99}
SPLITS = ("train", "dev", "id_test", "swap_test", "reset_test")

def digest(blob):
    return sha256(blob).hexdigest()

def read_data(path):
    raw = (path/"manifest.json").read_bytes()
    m = json.loads(raw)
    output = {}
    for name in SPLITS:
        fname = f"{name}.csv"
        blob = (path/fname).read_bytes()
        if digest(blob) != m["files"][fname]["sha256"]:
            raise ValueError(f"Hash mismatch: {fname}")
        records = []
        for r in csv.DictReader(blob.decode().splitlines()):
            x, a, u, b, v, y = (int(r["initial"]), r["op1"], int(r["arg1"]),
                                r["op2"], int(r["arg2"]), int(r["target"]))
            program = Program("T01", (x,), ((a,u),(b,v)))
            if (y,) != execute(program):
                raise ValueError(f"Oracle mismatch: {fname}")
            records.append(((x,TOK[a],u,TOK[b],v,100), y, a+"/"+b, r["pair_id"]))
        if len(records) != m["files"][fname]["rows"]:
            raise ValueError(f"Row count mismatch: {fname}")
        output[name] = records
    return output, digest(raw)

def batch(rows):
    return torch.tensor([r[0] for r in rows]),torch.tensor([r[1] for r in rows])

def wilson(k,n):
    p,z=k/n,1.959963984540054
    d=1+z*z/n
    h=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    c=p+z*z/(2*n)
    return [(c-h)/d,(c+h)/d]

def stat(tally):
    k,n,s=tally
    return {"correct":k,"n":n,"accuracy":k/n,"loss":s/n,"wilson95":wilson(k,n)}

def score(model,rows):
    model.eval()
    vals=defaultdict(lambda:[0,0,0.0])
    pairs=defaultdict(list)
    with torch.no_grad():
        for i in range(0,len(rows),128):
            rs=rows[i:i+128]
            x,y=batch(rs)
            logits=model(x)
            pred=logits.argmax(-1).tolist()
            loss=F.cross_entropy(logits,y,reduction="none").tolist()
            for (_,target,ops,pair),p,l in zip(rs,pred,loss,strict=True):
                hit=p==target
                for key in ("all","mul" if "MUL" in ops else "add_sub",ops):
                    t=vals[key]; t[0]+=hit; t[1]+=1; t[2]+=l
                if pair: pairs[pair].append(hit)
    out={k:stat(t) for k,t in vals.items()}
    if pairs:
        if any(len(v)!=2 for v in pairs.values()): raise ValueError("incomplete pair")
        k,n=sum(all(v) for v in pairs.values()),len(pairs)
        out["both_correct"]={"correct":k,"n":n,"accuracy":k/n,"wilson95":wilson(k,n)}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    blob=args.config.read_bytes()
    c=json.loads(blob)
    if (not 1<=c["max_seconds"]<=180 or not 1<=c["threads"]<=2
        or not 1<=c["steps"]<=1200 or c["paid_compute"]!=0 or args.output.exists()):
        p.error("CPU budget exceeded or output is occupied")
    def alarm(*_):
        raise TimeoutError("CPU diagnostic exceeded its bounded runtime")
    signal.signal(signal.SIGALRM,alarm)
    signal.alarm(c["max_seconds"])
    t0=time.perf_counter()
    actual_parent=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if actual_parent!=c["base_commit"]:
        ancestor=subprocess.run(["git","merge-base","--is-ancestor",c["base_commit"],actual_parent])
        if ancestor.returncode!=0: raise ValueError("Unexpected baseline history")
    torch.set_num_threads(c["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ds,manifest_sha=read_data(Path("datasets")/c["dataset"])
    # Align unique sample count and target marginal. Mix has each op pair 1–2 examples
    # per target, rotating which seven pairs contribute a second example.
    simple=[r for r in ds["train"] if "MUL" not in r[2]]
    bins=defaultdict(list)
    for r in ds["train"]: bins[(r[1],r[2])].append(r)
    ops=sorted({r[2] for r in ds["train"]})
    mixed=[]
    for y in range(MOD):
        for j in range(9):
            mixed.extend(bins[(y,ops[(j+y)%9])][:2 if j<7 else 1])
    assert len(simple)==len(mixed)==1552
    assert Counter(r[1] for r in simple)==Counter(r[1] for r in mixed)
    result={}
    for name,rows in (("add_sub_train",simple),("mixed_train",mixed)):
        torch.manual_seed(c["model_seed"])
        rng=random.Random(c["sampling_seed"])
        m=SequenceModel("M01",1,101,MOD,width=c["width"],heads=c["heads"])
        opt=torch.optim.AdamW(m.parameters(),lr=c["learning_rate"])
        x,y=batch(rows)
        probe=rows[:256]
        curve=[]
        for step in range(c["steps"]+1):
            if step in (0,300,600,900,c["steps"]):
                dev=score(m,ds["dev"])
                curve.append({"step":step,"train_probe":score(m,probe)["all"],
                              "dev":{k:dev[k] for k in ("all","add_sub","mul")}})
            if step==c["steps"]:
                break
            idx=rng.sample(range(len(rows)),c["batch"])
            m.train()
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(x[idx]),y[idx])
            if not torch.isfinite(loss): raise ValueError("nonfinite loss")
            loss.backward()
            opt.step()
        result[name]={"train_rows":len(rows),"training_rows_sha256":digest(json.dumps(rows).encode()),
                      "pairs_in_train":dict(sorted(Counter(r[2] for r in rows).items())),
                      "parameters":sum(p.numel() for p in m.parameters()),"curve":curve,
                      "id":score(m,ds["id_test"]),"swap":score(m,ds["swap_test"]),
                      "reset":score(m,ds["reset_test"])}
    out={"config":c,"config_sha256":digest(blob),"actual_checkout_commit":actual_parent,
         "manifest_sha256":manifest_sha,"script_sha256":digest(Path(__file__).read_bytes()),
         "torch":str(torch.__version__),"device":"cpu","wall_seconds":round(time.perf_counter()-t0,3),
         "verified_rows":sum(map(len,ds.values())),"test_access":"once after each frozen training arm",
         "random_guess":1/MOD,"uniform_log_loss":math.log(MOD),"arms":result}
    with args.output.open("x",encoding="utf8") as fp:
        json.dump(out,fp,indent=2,allow_nan=False); fp.write("\n")
    signal.alarm(0)

if __name__=="__main__":
    main()
