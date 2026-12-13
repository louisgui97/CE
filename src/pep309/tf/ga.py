from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from pep309.ap1.ga import (
    GAConfig,
    arithmetic_crossover,
    blx_alpha_crossover,
    linear_ranking_probabilities,
    polynomial_mutation,
)
from pep309.tf.search import BudgetTracker, FloatArray, Objective, SearchResult, initial_population

CROSSOVERS = {"aritmetico": arithmetic_crossover, "blx": blx_alpha_crossover}


@dataclass(frozen=True)
class GASettings:
    population_size: int = 50
    crossover: str = "aritmetico"
    mutation_factor: float = 1.0
    crossover_rate: float = 0.9
    ranking_pressure: float = 1.7
    elitism: int = 1
    polynomial_eta: float = 20.0
    blx_alpha: float = 0.5

    def __post_init__(self) -> None:
        if self.crossover not in CROSSOVERS:
            raise ValueError(f"crossover desconhecido: {self.crossover}")
        if self.mutation_factor <= 0.0:
            raise ValueError("mutation_factor deve ser positivo")

    @property
    def label(self) -> str:
        return (
            f"AG(pop={self.population_size}, cx={self.crossover}, "
            f"mut={self.mutation_factor:g}/n)"
        )

    def operator_config(self, dimensions: int) -> GAConfig:
        """Reuse AP1 operators with genes bounded in [0, 1]."""
        return GAConfig(
            population_size=self.population_size,
            dimensions=dimensions,
            generations=0,
            lower_bound=0.0,
            upper_bound=1.0,
            crossover_rate=self.crossover_rate,
            mutation_rate=min(1.0, self.mutation_factor / dimensions),
            elitism=self.elitism,
            ranking_pressure=self.ranking_pressure,
            blx_alpha=self.blx_alpha,
            polynomial_eta=self.polynomial_eta,
        )


def run_ga(
    objective: Objective,
    budget: int,
    settings: GASettings,
    rng: np.random.Generator,
    shared_population: FloatArray | None = None,
) -> SearchResult:
    """Generational GA with Baker ranking, elitism and a fixed evaluation budget.

    When the remaining budget is smaller than a full generation, only that many
    offspring are created and the best parents fill the rest of the population.
    """
    size = settings.population_size
    if budget < size:
        raise ValueError("budget deve comportar ao menos a populacao inicial")
    started = perf_counter()
    config = settings.operator_config(objective.dimensions)
    crossover = CROSSOVERS[settings.crossover]
    tracker = BudgetTracker(objective, budget)
    population = initial_population(size, objective.dimensions, rng, shared_population)
    fitness = tracker.evaluate(population)

    while tracker.remaining > 0:
        order = np.argsort(fitness, kind="stable")
        probabilities = linear_ranking_probabilities(fitness, settings.ranking_pressure)
        offspring_count = min(size - settings.elitism, tracker.remaining)
        parents = rng.choice(size, size=(offspring_count, 2), p=probabilities)
        offspring = np.empty((offspring_count, objective.dimensions))
        for index, (first, second) in enumerate(parents):
            if rng.random() < settings.crossover_rate:
                child = crossover(population[first], population[second], rng, config)
            else:
                child = population[first].copy()
            offspring[index] = polynomial_mutation(child, rng, config)
        offspring_fitness = tracker.evaluate(offspring)
        survivors = order[: size - offspring_count]
        population = np.vstack([population[survivors], offspring])
        fitness = np.concatenate([fitness[survivors], offspring_fitness])

    return tracker.result(perf_counter() - started)
