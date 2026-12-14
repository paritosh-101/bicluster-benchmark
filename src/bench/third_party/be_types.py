from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Bicluster:
    rows: np.ndarray
    cols: np.ndarray

    def __post_init__(self) -> None:
        self.rows = np.asarray(self.rows, dtype=int)
        self.cols = np.asarray(self.cols, dtype=int)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.cols))

    @property
    def area(self) -> int:
        return len(self.rows) * len(self.cols)

    def submatrix(self, data: np.ndarray) -> np.ndarray:
        return data[np.ix_(self.rows, self.cols)]


@dataclass
class Biclustering:
    biclusters: list[Bicluster]

    def __len__(self) -> int:
        return len(self.biclusters)

    def __iter__(self):
        return iter(self.biclusters)

    def __str__(self) -> str:
        return f"Biclustering(K={len(self.biclusters)})"
