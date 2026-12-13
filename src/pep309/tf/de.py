from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from pep309.ap2.de import binomial_crossover
from pep309.tf.search import BudgetTracker, FloatArray, Objective, SearchResult, initial_population

STRATEGIES = ("rand", "best")


@dataclass(frozen=True)
class DESettings:
    population_size: int = 50
    strategy: str = "rand"
    mutation_weight: float = 0.5
    crossover_rate: float = 0.9

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("population_size deve ser pelo menos 4")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"estrategia desconhecida: {self.strategy}")
        if not 0.0 <= self.mutation_weight <= 2.0:
            raise ValueError("mutation_weight deve estar entre 0 e 2")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate deve estar entre 0 e 1")

    @property
    def label(self) -> str:
        return (
            f"ED(pop={self.population_size}, DE/{self.strategy}/1/bin, "
            f"F={self.mutation_weight:g}, Cr={self.crossover_rate:g})"
        )


def run_de(
    objective: Objective,
    budget: int,
    settings: DESettings,
    rng: np.random.Generator,
    shared_population: FloatArray | None = None,
) -> SearchResult:
    """Synchronous DE/rand/1/bin or DE/best/1/bin with batch evaluation of trials.

    Donors use the population of the previous generation, as in AP2, so all trial
    vectors of a generation can be simulated together. If the remaining budget is
    smaller than a generation, a random subset of targets is updated.
    """
    size = settings.population_size
    if budget < size:
        raise ValueError("budget deve comportar ao menos a populacao inicial")
    started = perf_counter()
    tracker = BudgetTracker(objective, budget)
    population = initial_population(size, objective.dimensions, rng, shared_population)
    fitness = tracker.evaluate(population)
    candidates = np.arange(size)

    while tracker.remaining > 0:
        trial_count = min(size, tracker.remaining)
        targets = (
            candidates if trial_count == size else rng.choice(size, trial_count, replace=False)
        )
        best_index = int(np.argmin(fitness))
        trials = np.empty((trial_count, objective.dimensions))
        for index, target in enumerate(targets):
            available = candidates[candidates != target]
            if settings.strategy == "rand":
                r1, r2, r3 = rng.choice(available, size=3, replace=False)
                base = population[r1]
                difference = population[r2] - population[r3]
            else:
                r1, r2 = rng.choice(available, size=2, replace=False)
                base = population[best_index]
                difference = population[r1] - population[r2]
            donor = np.clip(base + settings.mutation_weight * difference, 0.0, 1.0)
            trials[index] = binomial_crossover(
                population[target], donor, settings.crossover_rate, rng
            )
        trial_fitness = tracker.evaluate(trials)
        improved = trial_fitness <= fitness[targets]
        population[targets[improved]] = trials[improved]
        fitness[targets[improved]] = trial_fitness[improved]

    return tracker.result(perf_counter() - started)
