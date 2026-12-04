"""Build a versioned, deterministic T01 diagnostic using synthetic data only."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import permutations, product
import json
from pathlib import Path
import random

from h5mesh.datasets.programs import MOD, Program, execute, generate

SEED = 20261204
OPS = ("ADD", "SUB", "MUL")
OLD = {"train": (6101, 8192), "dev": (6102, 512), "id": (6103, 1024)}
SPLITS = {"train": 4, "dev": 1, "id_test": 1}
HEADER = ("initial","op1","arg1","op2","arg2","target","pair_id")

def family(x, ops):
    return x, tuple(sorted(ops))

def oracle(x, ops):
    # Independent affine solver; shared code uses a direct interpreter.
    a, b = 1, 0
    for op,n in ops:
        ca,cb = {"ADD":(1,n),"SUB":(1,-n),"MUL":(n,0)}[op]
        a,b = (ca*a)%MOD,(ca*b+cb)%MOD
    y = (a*x+b)%MOD
    assert execute(Program("T01",(x,),ops)) == (y,)
    return y

def row(x, ops, pair=""):
    return [x, *ops[0], *ops[1], oracle(x,ops), pair]

def choose_until(make, accept, limit=10000):
    for _ in range(limit):
        value = make()
        if accept(value):
            return value
    raise RuntimeError("attempt limit reached")

def serialize(rows):
    b=io.StringIO(newline="")
    w=csv.writer(b,lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(rows)
    return b.getvalue().encode("utf-8")

def build():
    rng=random.Random(SEED)
    old={family(p.initial[0],p.ops) for seed,count in OLD.values()
         for p in generate("T01",seed,count,2,8) if len(p.ops)==2}
    seen=set(old)
    by_split={}
    for name,rep in SPLITS.items():
        rows=[]
        for o1,o2 in product(OPS,repeat=2):
            for y in range(MOD):
                for _ in range(rep):
                    def sample():
                        ops=((o1,rng.randrange(int(o1=="MUL"),MOD)),
                             (o2,rng.randrange(int(o2=="MUL"),MOD)))
                        offset=oracle(0,ops)
                        factor=(oracle(1,ops)-offset)%MOD
                        x=((y-offset)*pow(factor,-1,MOD))%MOD
                        return x,ops
                    x,ops=choose_until(sample,lambda z:family(*z) not in seen)
                    seen.add(family(x,ops))
                    r=row(x,ops)
                    assert r[5]==y
                    rows.append(r)
        rng.shuffle(rows)
        counts=Counter((r[1],r[3],r[5]) for r in rows)
        assert len(counts)==9*MOD and set(counts.values())=={rep}
        by_split[name]=rows
    swap=[]
    combos=list(permutations(OPS,2))
    combos=[pair for pair in combos if "MUL" in pair]
    for i in range(128):
        a,b=combos[i%len(combos)]
        def sample():
            return rng.randrange(MOD),((a,rng.randrange(int(a=="MUL"),MOD)),
                                         (b,rng.randrange(int(b=="MUL"),MOD)))
        def good(z):
            x,ops=z
            return family(x,ops) not in seen and oracle(x,ops)!=oracle(x,ops[::-1])
        x,ops=choose_until(sample,good)
        seen.add(family(x,ops))
        swap.extend((row(x,ops,f"P{i:03}"),row(x,ops[::-1],f"P{i:03}")))
    resets=[]
    for i in range(128):
        def sample():
            x=rng.randrange(MOD)
            o=OPS[(i//2)%len(OPS)]
            other=(o,rng.randrange(int(o=="MUL"),MOD))
            ops=(("MUL",0),other) if i%2==0 else (other,("MUL",0))
            return x,ops
        x,ops=choose_until(sample,lambda z:family(*z) not in seen)
        seen.add(family(x,ops))
        resets.append(row(x,ops))
    by_split.update(swap_test=swap,reset_test=resets)

    exact=set()
    families={}
    for name,rows in by_split.items():
        for x,a,u,b,v,y,pair in rows:
            key=(x,((a,u),(b,v)))
            k=family(*key)
            assert key not in exact and k not in old
            assert families.setdefault(k,name)==name
            assert (pair!="")== (name=="swap_test")
            assert any(op=="MUL" and n==0 for op,n in key[1])==(name=="reset_test")
            exact.add(key)
        if name=="swap_test":
            for a,b in zip(rows[::2],rows[1::2],strict=True):
                assert a[6]==b[6] and a[5]!=b[5] and a[1:3]==b[3:5] and a[3:5]==b[1:3]
    data={f"{name}.csv":serialize(rows) for name,rows in by_split.items()}
    manifest={
        "schema_version":1,"dataset":"T01-two-step-v1","seed":SEED,
        "provenance":"synthetic; no external or personal data",
        "python_baseline":"3.12","modulus":MOD,"program_length":2,
        "fields":list(HEADER),"model_input_fields":list(HEADER[:5]),
        "files":{p:{"rows":len(by_split[p[:-4]]),"sha256":sha256(value).hexdigest(),"bytes":len(value)}
                 for p,value in data.items()},
        "train_dev_id_counts_per_op_pair_per_target":SPLITS,
        "old_exp001_excluded_unordered_families":len(old),
        "verified_labels":len(exact),"cross_split_exact_overlap":0,
        "cross_split_reversed_order_family_overlap":0,"swap_pairs":128,"reset_cases":128,
        "formal_length_ood_included":False
    }
    data["manifest.json"]=(json.dumps(manifest,indent=2)+"\n").encode()
    return data,manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    files,manifest=build()
    if not a.check:
        a.out.mkdir(parents=True,exist_ok=True)
        if any((a.out/name).exists() for name in files):
            p.error("choose a fresh destination, or use --check")
    for name,body in files.items():
        path=a.out/name
        if a.check:
            if path.read_bytes()!=body: raise ValueError(f"byte mismatch: {name}")
        else:
            with path.open("xb") as f: f.write(body)
    print(json.dumps(manifest,indent=2))

if __name__=="__main__":
    main()
