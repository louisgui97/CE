from __future__ import annotations

import numpy as np

from pep309.ap3.common import AP3Config, AlgorithmCase, FloatArray, initial_population
from pep309.objectives import rastrigin


def run_clonal(
    case: AlgorithmCase, rng: np.random.Generator, config: AP3Config
) -> tuple[FloatArray, FloatArray]:
    population = initial_population(rng, config)
    fitness = rastrigin(population)
    elite_count = max(2, config.population_size // 5)
    clone_budget = max(config.population_size, 5 * elite_count)
    immigrant_count = max(1, config.population_size // 10)
    span = config.upper_bound - config.lower_bound

    for _ in range(config.generations):
        order = np.argsort(fitness, kind="stable")
        selected = population[order[:elite_count]]
        normalized_ranks = np.linspace(0.0, 1.0, elite_count)
        expected_counts = (
            clone_budget
            * (elite_count - np.arange(elite_count))
            / np.sum(np.arange(1, elite_count + 1))
        )
        clone_counts = np.floor(expected_counts).astype(int)
        remainder = clone_budget - int(clone_counts.sum())
        if remainder:
            fractional_order = np.argsort(
                expected_counts - clone_counts, kind="stable"
            )[::-1]
            clone_counts[fractional_order[:remainder]] += 1
        clone_sources = np.repeat(selected, clone_counts, axis=0)
        clone_ranks = np.repeat(normalized_ranks, clone_counts)
        mutation_rates = case.parameter * np.exp(-2.0 * (1.0 - clone_ranks))
        mutation_mask = rng.random(clone_sources.shape) < mutation_rates[:, None]
        clone_sources += (
            mutation_mask
            * rng.normal(size=clone_sources.shape)
            * (0.1 * span)
        )
        clones = np.clip(clone_sources, config.lower_bound, config.upper_bound)
        clone_fitness = rastrigin(clones)

        keep_count = config.population_size - immigrant_count
        combined = np.concatenate((population, clones), axis=0)
        combined_fitness = np.concatenate((fitness, clone_fitness), axis=0)
        selected_indices = np.argsort(combined_fitness, kind="stable")[:keep_count]
        immigrants = rng.uniform(
            config.lower_bound,
            config.upper_bound,
            size=(immigrant_count, config.dimensions),
        )
        population = np.concatenate((combined[selected_indices], immigrants), axis=0)
        fitness = rastrigin(population)

    return population, fitness
