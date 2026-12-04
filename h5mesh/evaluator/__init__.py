"""Strict exact match and paired diagnostic scoring."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Score:
    correct: int
    total: int

    @property
    def accuracy(self):
        return self.correct / self.total

def exact_match(predictions, labels):
    hits = [p == y for p, y in zip(predictions,labels,strict=True)]
    if not hits: raise ValueError("empty evaluation")
    return Score(sum(hits),len(hits))

def paired_match(predictions, labels):
    hits = []
    for (a,b),(x,y) in zip(predictions,labels,strict=True):
        if x == y: raise ValueError("swap diagnostic needs different labels")
        hits.append(a == x and b == y)
    if not hits: raise ValueError("empty evaluation")
    return Score(sum(hits),len(hits))
