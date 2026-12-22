"""Data utilities for Crystal GNN.

The MP downloader is exposed lazily: importing it pulls in `mp_api.client`
(~2.6 s and a large dependency graph) which nothing on the serving path needs.
`from crystal_gnn.data import download_mp_dataset` still works — it resolves on
first access.
"""

from .dataset import MultiScaleCollate, MultiScaleDataset
from .splits import (
    composition_split,
    crystal_system_split,
    load_splits,
    random_split,
    save_splits,
    soap_loco_split,
)

__all__ = [
    "download_mp_dataset",
    "MultiScaleDataset",
    "MultiScaleCollate",
    "random_split",
    "soap_loco_split",
    "crystal_system_split",
    "composition_split",
    "save_splits",
    "load_splits",
]


def __getattr__(name: str):
    if name == "download_mp_dataset":
        from .download import download_mp_dataset as _download_mp_dataset
        return _download_mp_dataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
