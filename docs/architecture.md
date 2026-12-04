# V0 architecture

Five conceptual levels: Layer → Block → System → Domain → Body. V0 implements fixed schedules at the system level and shared primitives at the block level. Domain and body are design boundaries, not functioning subsystems yet.

Data flow: versioned configuration → validated call plan → deterministic datasets → execution → standalone evaluation → versioned results. A and B must have identical shapes in the two arms; each arm stores distinct A/B weights shared across that arm's loop iterations. The PyTorch comparison test pairs initial weights before comparing both schedules. M01 uses independent weights for each layer; matching its compute does not also match stored parameter count.

T01's ADD/SUB/MUL modulo 97 can be collapsed into an affine function. Exact match is not evidence of serial execution. Keep paired order swaps and reset strata separate. T07 is a two-register follow-up. Do not select hyperparameters on the held-out data.
