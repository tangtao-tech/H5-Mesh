"""Pure Python labels, immutable samples and split identity."""
from dataclasses import dataclass
import hashlib
import json
import random

MOD = 97

@dataclass(frozen=True)
class Program:
    task: str
    initial: tuple[int, ...]
    ops: tuple[tuple[str, int], ...]

    @property
    def identity(self):
        return hashlib.sha256(json.dumps(
            (self.task, self.initial, self.ops), separators=(",", ":")
        ).encode()).hexdigest()

def execute(p: Program) -> tuple[int, ...]:
    if p.task == "T01" and len(p.initial) == 1:
        x, = p.initial
        for op, n in p.ops:
            if op == "ADD": x += n
            elif op == "SUB": x -= n
            elif op == "MUL": x *= n
            else: raise ValueError(f"invalid T01 op: {op}")
            x %= MOD
        return (x,)
    if p.task == "T07" and len(p.initial) == 2:
        x, y = p.initial
        for op, n in p.ops:
            if op == "X_ADD_Y": x = (x+y) % MOD
            elif op == "Y_ADD_X": y = (y+x) % MOD
            elif op == "X_MUL": x = (x*n) % MOD
            elif op == "Y_MUL": y = (y*n) % MOD
            else: raise ValueError(f"invalid T07 op: {op}")
        return x, y
    raise ValueError(f"invalid task or initial state: {p.task}")

def generate(task: str, seed: int, n: int, lo: int, hi: int):
    if task not in {"T01", "T07"} or not 0 <= n or not 1 <= lo <= hi:
        raise ValueError("invalid generator configuration")
    rng = random.Random(seed)
    vocab = ("ADD","SUB","MUL") if task == "T01" else (
        "X_ADD_Y", "Y_ADD_X", "X_MUL", "Y_MUL")
    seen = set()
    for _ in range(20*n):
        if len(seen) == n: break
        start = tuple(rng.randrange(MOD) for _ in range(1 if task=="T01" else 2))
        ops = []
        for _ in range(rng.randint(lo,hi)):
            op = rng.choice(vocab)
            ops.append((op, 0 if op.endswith(("_X","_Y")) else rng.randrange(MOD)))
        p = Program(task, start, tuple(ops))
        if p.identity not in seen:
            seen.add(p.identity)
            yield p
    if len(seen) != n:
        raise ValueError("could not generate enough unique programs")

def check_disjoint(*splits):
    seen = set()
    for split in splits:
        for sample in split:
            ident = sample.identity
            if ident in seen:
                raise ValueError(f"duplicate input: {ident}")
            seen.add(ident)
