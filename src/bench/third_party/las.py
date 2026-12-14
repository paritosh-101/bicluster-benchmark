# biclustlib: A Python library of biclustering algorithms and evaluation measures.
# Copyright (C) 2017  Victor Alexandre Padilha
#
# This file is part of biclustlib.
#
# biclustlib is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# biclustlib is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# Modified in 2026 for the bicluster-benchmark repository (P. Tiwari et al.): adapted to run
# outside biclustlib, without the bottleneck dependency. See NOTICE.md in this folder.

from __future__ import annotations

import math
import random
from operator import itemgetter

import numpy as np
from scipy.stats import norm
from sklearn.preprocessing import scale
from sklearn.utils.validation import check_array

from .be_base import BiclusteringAlgorithm
from .be_types import Bicluster, Biclustering


class LargeAverageSubmatrices(BiclusteringAlgorithm):
    """LAS - Shabalin et al. (2009)."""

    name = "LAS"

    def __init__(
        self,
        num_biclusters: int = 10,
        score_threshold: float = 1.0,
        randomized_searches: int = 1000,
        scale_data: bool = True,
        transform: bool = False,
        tol: float = 1e-6,
    ) -> None:
        self.num_biclusters = num_biclusters
        self.score_threshold = score_threshold
        self.randomized_searches = randomized_searches
        self.scale_data = scale_data
        self.transform = transform
        self.tol = tol

    def run(self, data: np.ndarray) -> Biclustering:
        data = check_array(data, dtype=np.double, copy=True)
        if self.scale_data:
            data = scale(data)
        if self.transform:
            data = np.sign(data) * np.log(1 + np.abs(data))
            if self.scale_data:
                data = scale(data)

        biclusters: list[Bicluster] = []
        for _ in range(self.num_biclusters):
            best, avg, score = max(
                (self._find_bicluster(data) for _ in range(self.randomized_searches)),
                key=itemgetter(-1),
            )
            if score < self.score_threshold:
                break
            data[np.ix_(best.rows, best.cols)] -= avg
            biclusters.append(best)
        return Biclustering(biclusters)

    def _find_bicluster(self, data: np.ndarray) -> tuple[Bicluster, float, float]:
        bicluster = self._find_constrained(data)
        return self._improve(data, bicluster)

    def _find_constrained(self, data: np.ndarray) -> Bicluster:
        num_rows, num_cols = data.shape
        k_rows = random.randint(1, math.ceil(num_rows / 2))
        k_cols = random.randint(1, math.ceil(num_cols / 2))
        cols = np.random.choice(num_cols, size=k_cols, replace=False)
        old_avg, avg = float("-inf"), 0.0
        while abs(avg - old_avg) > self.tol:
            old_avg = avg
            row_scores = np.sum(data[:, cols], axis=1)
            rows = np.argpartition(row_scores, num_rows - k_rows)[-k_rows:]
            col_scores = np.sum(data[rows, :], axis=0)
            cols = np.argpartition(col_scores, num_cols - k_cols)[-k_cols:]
            avg = np.mean(data[np.ix_(rows, cols)])
        return Bicluster(rows, cols)

    def _improve(self, data: np.ndarray, bicluster: Bicluster) -> tuple[Bicluster, float, float]:
        num_rows, num_cols = data.shape
        row_range = np.arange(1, num_rows + 1)
        col_range = np.arange(1, num_cols + 1)
        row_log_combs = self._log_combs(num_rows)[1:]
        col_log_combs = self._log_combs(num_cols)[1:]
        old_score, score = float("-inf"), 0.0

        while abs(score - old_score) > self.tol:
            old_score = score

            row_scores = np.sum(data[:, bicluster.cols], axis=1)
            order = np.argsort(-row_scores)
            row_cumsum = np.cumsum(row_scores[order])
            row_score_values = self._scores(
                row_range,
                len(bicluster.cols),
                row_cumsum,
                row_log_combs,
                col_log_combs,
            )
            row_max = np.argmax(row_score_values)
            bicluster.rows = order[: row_max + 1]

            col_scores = np.sum(data[bicluster.rows, :], axis=0)
            order = np.argsort(-col_scores)
            col_cumsum = np.cumsum(col_scores[order])
            col_score_values = self._scores(
                col_range,
                len(bicluster.rows),
                col_cumsum,
                col_log_combs,
                row_log_combs,
            )
            col_max = np.argmax(col_score_values)
            bicluster.cols = order[: col_max + 1]
            avg = col_cumsum[col_max] / bicluster.area
            score = col_score_values[col_max]
        return bicluster, float(avg), float(score)

    def _scores(
        self,
        range_: np.ndarray,
        size: int,
        cumsum: np.ndarray,
        m_log_combs: np.ndarray,
        n_log_combs: np.ndarray,
    ) -> np.ndarray:
        averages = cumsum / (range_ * size)
        log_prob = norm.logcdf(-averages * np.sqrt(range_ * size))
        return -log_prob - m_log_combs - n_log_combs[size - 1]

    def _log_combs(self, n: int) -> np.ndarray:
        log_factorials = self._cum_log_factorial(n)
        return log_factorials[n] - (log_factorials + log_factorials[::-1])

    def _cum_log_factorial(self, n: int) -> np.ndarray:
        log_cumsum = np.cumsum(np.log(np.arange(1, n + 1)))
        return np.append(0, log_cumsum)
