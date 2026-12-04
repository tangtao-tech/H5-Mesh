"""Training contracts only. V0 does not launch training jobs."""
from dataclasses import dataclass

@dataclass(frozen=True)
class CheckpointMetadata:
    experiment_id: str
    config_sha256: str
    data_sha256: str
    model_id: str
    seed: int
    step: int
