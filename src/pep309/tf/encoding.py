from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

S_MAX = 400
Q_MAX = 800
GENES_PER_PRODUCT = 3


@dataclass(frozen=True)
class Policy:
    """Stationary (s,S) policies with one supplier per product, shape (P, I)."""

    reorder_points: FloatArray
    order_up_to: FloatArray
    suppliers: IntArray

    def __post_init__(self) -> None:
        shape = np.shape(self.reorder_points)
        if len(shape) != 2:
            raise ValueError("politicas devem ter formato (P, I)")
        if np.shape(self.order_up_to) != shape or np.shape(self.suppliers) != shape:
            raise ValueError("s, S e fornecedores devem ter o mesmo formato")
        if np.any(self.order_up_to < self.reorder_points):
            raise ValueError("S deve ser maior ou igual a s")
        if np.any(self.reorder_points < 0) or np.any(self.suppliers < 0):
            raise ValueError("s e fornecedores nao podem ser negativos")

    @property
    def count(self) -> int:
        return int(self.reorder_points.shape[0])

    def row(self, index: int) -> Policy:
        return Policy(
            reorder_points=self.reorder_points[index : index + 1].copy(),
            order_up_to=self.order_up_to[index : index + 1].copy(),
            suppliers=self.suppliers[index : index + 1].copy(),
        )

    def describe(self, index: int = 0) -> str:
        """Compact text 's/S/j' per product, with suppliers numbered from 1."""
        return ";".join(
            f"{int(s)}/{int(big_s)}/{int(j) + 1}"
            for s, big_s, j in zip(
                self.reorder_points[index], self.order_up_to[index], self.suppliers[index]
            )
        )


def decode(
    population: FloatArray,
    num_suppliers: int,
    s_max: float = S_MAX,
    q_max: float = Q_MAX,
) -> Policy:
    """Decode genes in [0,1]^(3|I|) into always-feasible (s, S, supplier) policies."""
    genes = np.clip(np.atleast_2d(np.asarray(population, dtype=np.float64)), 0.0, 1.0)
    if genes.shape[1] % GENES_PER_PRODUCT != 0:
        raise ValueError("o cromossomo deve ter 3 genes por produto")
    if num_suppliers < 1:
        raise ValueError("num_suppliers deve ser positivo")
    grouped = genes.reshape(genes.shape[0], -1, GENES_PER_PRODUCT)
    reorder = np.rint(grouped[..., 0] * s_max)
    order_up_to = reorder + np.rint(grouped[..., 1] * q_max)
    suppliers = np.minimum(
        np.floor(grouped[..., 2] * num_suppliers).astype(np.int64), num_suppliers - 1
    )
    return Policy(reorder_points=reorder, order_up_to=order_up_to, suppliers=suppliers)
