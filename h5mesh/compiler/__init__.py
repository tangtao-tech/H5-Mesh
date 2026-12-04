"""Compile fixed schedules without calling models."""
from h5mesh.registry import MODELS

def compile_calls(model: str, repeats: int) -> tuple[str, ...]:
    if type(repeats) is not int or repeats not in (1, 2, 4):
        raise ValueError("repeats must be 1, 2 or 4")
    if model not in MODELS:
        raise ValueError(f"unknown or draft model: {model}")
    mode = MODELS[model]
    if mode == "fixed":
        return tuple(f"L{i}" for i in range(2 * repeats))
    if mode == "stack":
        return ("A", "B") * repeats
    return ("A",) * repeats + ("B",) * repeats
