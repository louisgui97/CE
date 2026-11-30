from __future__ import annotations

import numpy as np

from pep309.ap3.common import AP3Config, AlgorithmCase, FloatArray, initial_population
from pep309.objectives import rastrigin


def run_aco(
    case: AlgorithmCase, rng: np.random.Generator, config: AP3Config
) -> tuple[FloatArray, FloatArray]:
    archive = initial_population(rng, config)
    fitness = rastrigin(archive)
    archive_size = config.population_size
    ranks = np.arange(archive_size, dtype=np.float64)
    q = case.parameter
    weights = np.exp(-(ranks**2) / (2.0 * (q * archive_size) ** 2))
    weights /= weights.sum()
    sigma_floor = 0.005 * (config.upper_bound - config.lower_bound)
    xi = 0.85

    for _ in range(config.generations):
        order = np.argsort(fitness, kind="stable")
        archive = archive[order]
        fitness = fitness[order]
        chosen = rng.choice(archive_size, size=archive_size, p=weights)
        centers = archive[chosen]
        mean_distance = np.mean(
            np.abs(centers[:, np.newaxis, :] - archive[np.newaxis, :, :]),
            axis=1,
        )
        sigma = np.maximum(xi * mean_distance, sigma_floor)
        samples = np.clip(
            centers + rng.normal(size=centers.shape) * sigma,
            config.lower_bound,
            config.upper_bound,
        )
        sample_fitness = rastrigin(samples)
        combined = np.concatenate((archive, samples), axis=0)
        combined_fitness = np.concatenate((fitness, sample_fitness), axis=0)
        selected = np.argsort(combined_fitness, kind="stable")[:archive_size]
        archive = combined[selected].copy()
        fitness = combined_fitness[selected].copy()

    return archive, fitness
