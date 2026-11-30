from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class AP3Config:
    population_size: int = 100
    dimensions: int = 100
    generations: int = 300
    lower_bound: float = -5.12
    upper_bound: float = 5.12

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("population_size deve ser pelo menos 4")
        if self.dimensions < 1:
            raise ValueError("dimensions deve ser positivo")
        if self.generations < 0:
            raise ValueError("generations nao pode ser negativo")
        if self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound deve ser menor que upper_bound")

    @property
    def bounds(self) -> tuple[float, float]:
        return self.lower_bound, self.upper_bound


@dataclass(frozen=True)
class AlgorithmCase:
    name: str
    family: str
    variant: str
    parameter: float
    parameter_name: str


@dataclass(frozen=True)
class AP3Result:
    best_fitness: float
    worst_fitness: float
    best_individual: FloatArray
    worst_individual: FloatArray
    elapsed_seconds: float


def initial_population(
    rng: np.random.Generator, config: AP3Config
) -> FloatArray:
    return rng.uniform(
        config.lower_bound,
        config.upper_bound,
        size=(config.population_size, config.dimensions),
    )
