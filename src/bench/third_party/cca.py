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

import numpy as np
from sklearn.utils.validation import check_array

from .be_base import BiclusteringAlgorithm
from .be_types import Bicluster, Biclustering


class ChengChurchAlgorithm(BiclusteringAlgorithm):
    """CCA - Cheng and Church (2000)."""

    name = "CCA"

    def __init__(
        self,
        num_biclusters: int = 10,
        msr_threshold: str | float = "estimate",
        multiple_node_deletion_threshold: float = 1.2,
        data_min_cols: int = 100,
    ) -> None:
        self.num_biclusters = num_biclusters
        self.msr_threshold = msr_threshold
        self.multiple_node_deletion_threshold = multiple_node_deletion_threshold
        self.data_min_cols = data_min_cols

    def run(self, data: np.ndarray) -> Biclustering:
        data = check_array(data, dtype=np.double, copy=True)
        num_rows, num_cols = data.shape
        min_value, max_value = np.min(data), np.max(data)

        msr_thr = (
            (((max_value - min_value) ** 2) / 12) * 0.005
            if self.msr_threshold == "estimate"
            else self.msr_threshold
        )

        biclusters: list[Bicluster] = []
        for bicluster_index in range(self.num_biclusters):
            rows = np.ones(num_rows, dtype=bool)
            cols = np.ones(num_cols, dtype=bool)

            self._multiple_node_deletion(data, rows, cols, msr_thr)
            self._single_node_deletion(data, rows, cols, msr_thr)
            self._node_addition(data, rows, cols)

            row_idx = np.nonzero(rows)[0]
            col_idx = np.nonzero(cols)[0]
            if len(row_idx) == 0 or len(col_idx) == 0:
                break

            if bicluster_index < self.num_biclusters - 1:
                data[row_idx[:, np.newaxis], col_idx] = np.random.uniform(
                    min_value,
                    max_value,
                    (len(row_idx), len(col_idx)),
                )
            biclusters.append(Bicluster(row_idx, col_idx))

        return Biclustering(biclusters)

    def _calculate_msr(
        self,
        data: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        sub = data[rows][:, cols]
        data_mean = np.mean(sub)
        row_means = np.mean(sub, axis=1)
        col_means = np.mean(sub, axis=0)
        residues = sub - row_means[:, np.newaxis] - col_means + data_mean
        squared_residues = residues * residues
        return (
            float(np.mean(squared_residues)),
            np.mean(squared_residues, axis=1),
            np.mean(squared_residues, axis=0),
        )

    def _single_node_deletion(
        self,
        data: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        msr_thr: float,
    ) -> None:
        msr, row_msr, col_msr = self._calculate_msr(data, rows, cols)
        while msr > msr_thr:
            row_indices = np.nonzero(rows)[0]
            col_indices = np.nonzero(cols)[0]
            row_max = np.argmax(row_msr)
            col_max = np.argmax(col_msr)
            if row_msr[row_max] >= col_msr[col_max]:
                rows[row_indices[row_max]] = False
            else:
                cols[col_indices[col_max]] = False
            msr, row_msr, col_msr = self._calculate_msr(data, rows, cols)

    def _multiple_node_deletion(
        self,
        data: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        msr_thr: float,
    ) -> None:
        msr, row_msr, col_msr = self._calculate_msr(data, rows, cols)
        if msr <= msr_thr:
            return

        while True:
            old_rows = np.copy(rows)
            old_cols = np.copy(cols)

            row_indices = np.nonzero(rows)[0]
            rows[
                row_indices[
                    np.where(row_msr > self.multiple_node_deletion_threshold * msr)
                ]
            ] = False

            if np.sum(cols) >= self.data_min_cols:
                msr, row_msr, col_msr = self._calculate_msr(data, rows, cols)
                col_indices = np.nonzero(cols)[0]
                cols[
                    col_indices[
                        np.where(col_msr > self.multiple_node_deletion_threshold * msr)
                    ]
                ] = False

            msr, row_msr, col_msr = self._calculate_msr(data, rows, cols)
            if msr <= msr_thr or (
                np.all(rows == old_rows) and np.all(cols == old_cols)
            ):
                break

    def _node_addition(
        self,
        data: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
    ) -> None:
        while True:
            old_rows = np.copy(rows)
            old_cols = np.copy(cols)

            msr, _, _ = self._calculate_msr(data, rows, cols)
            sub = data[rows][:, cols]
            sub_rows = data[rows]
            data_mean = np.mean(sub)
            row_means = np.mean(sub, axis=1)
            col_means_all = np.mean(sub_rows, axis=0)
            col_residues = sub_rows - row_means[:, np.newaxis] - col_means_all + data_mean
            col_msr = np.mean(col_residues * col_residues, axis=0)
            cols[np.where(col_msr <= msr)[0]] = True

            msr, _, _ = self._calculate_msr(data, rows, cols)
            sub = data[rows][:, cols]
            sub_cols = data[:, cols]
            data_mean = np.mean(sub)
            row_means_all = np.mean(sub_cols, axis=1)
            col_means = np.mean(sub, axis=0)
            row_residues = sub_cols - row_means_all[:, np.newaxis] - col_means + data_mean
            row_msr = np.mean(row_residues * row_residues, axis=1)
            inverse_row_residues = (
                -sub_cols + row_means_all[:, np.newaxis] - col_means + data_mean
            )
            inverse_row_msr = np.mean(inverse_row_residues * inverse_row_residues, axis=1)
            rows[np.where(np.logical_or(row_msr <= msr, inverse_row_msr <= msr))[0]] = True

            if np.all(rows == old_rows) and np.all(cols == old_cols):
                break
