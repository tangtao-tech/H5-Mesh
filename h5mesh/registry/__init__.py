"""Versioned names and implementation state."""
from types import MappingProxyType

MODELS = MappingProxyType({
    "M01": "fixed",
    "M03": "stack",
    "M07-local-only": "local",
})

DRAFT = ("M02", "M04", "M05", "M06", "M07-full")
