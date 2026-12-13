from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


class Objective(Protocol):
    @property
    def dimensions(self) -> int: ...

    def __call__(self, population: FloatArray) -> FloatArray: ...


@dataclass(frozen=True)
class SearchResult:
    best_individual: FloatArray
    best_fitness: float
    evaluations: int
    history_evaluations: IntArray
    history_best: FloatArray
    elapsed_seconds: float

    def best_at(self, grid: IntArray) -> FloatArray:
        """Best-so-far fitness after each number of evaluations in grid (NaN before start)."""
        positions = np.searchsorted(self.history_evaluations, grid, side="right") - 1
        values = np.full(len(grid), np.nan)
        valid = positions >= 0
        values[valid] = self.history_best[positions[valid]]
        return values


@dataclass
class BudgetTracker:
    """Counts fitness evaluations, enforces the budget and records the best-so-far curve."""

    objective: Objective
    budget: int
    evaluations: int = 0
    best_fitness: float = float("inf")
    best_individual: FloatArray | None = None
    _history_evaluations: list[int] = field(default_factory=list)
    _history_best: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.budget < 1:
            raise ValueError("budget deve ser positivo")

    @property
    def remaining(self) -> int:
        return self.budget - self.evaluations

    def evaluate(self, population: FloatArray) -> FloatArray:
        if len(population) > self.remaining:
            raise ValueError("orcamento de avaliacoes excedido")
        fitness = np.asarray(self.objective(population), dtype=np.float64)
        self.evaluations += len(population)
        best_index = int(np.argmin(fitness))
        if fitness[best_index] < self.best_fitness:
            self.best_fitness = float(fitness[best_index])
            self.best_individual = population[best_index].copy()
        self._history_evaluations.append(self.evaluations)
        self._history_best.append(self.best_fitness)
        return fitness

    def result(self, elapsed_seconds: float) -> SearchResult:
        if self.best_individual is None:
            raise ValueError("nenhuma avaliacao realizada")
        return SearchResult(
            best_individual=self.best_individual.copy(),
            best_fitness=self.best_fitness,
            evaluations=self.evaluations,
            history_evaluations=np.asarray(self._history_evaluations, dtype=np.int64),
            history_best=np.asarray(self._history_best, dtype=np.float64),
            elapsed_seconds=elapsed_seconds,
        )


def initial_population(
    size: int,
    dimensions: int,
    rng: np.random.Generator,
    shared: FloatArray | None = None,
) -> FloatArray:
    """Use the first rows of a shared population (paired runs) or draw a uniform one."""
    if shared is None:
        return rng.random((size, dimensions))
    if shared.shape[0] < size or shared.shape[1] != dimensions:
        raise ValueError("populacao inicial compartilhada incompativel")
    return shared[:size].copy()
