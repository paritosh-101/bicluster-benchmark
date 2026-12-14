from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .be_types import Biclustering


class BiclusteringAlgorithm(ABC):
    """Common interface for biclustering algorithms."""

    name = "Algorithm"

    @abstractmethod
    def run(self, data: np.ndarray) -> Biclustering:
        raise NotImplementedError
