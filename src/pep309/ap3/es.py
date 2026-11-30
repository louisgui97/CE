from __future__ import annotations

import numpy as np

from pep309.ap3.common import AP3Config, AlgorithmCase, FloatArray, initial_population
from pep309.objectives import rastrigin


def run_es(
    case: AlgorithmCase, rng: np.random.Generator, config: AP3Config
) -> tuple[FloatArray, FloatArray]:
    population = initial_population(rng, config)
    fitness = rastrigin(population)
    sigma = np.full_like(population, 0.1 * (config.upper_bound - config.lower_bound))
    tau_global = 1.0 / np.sqrt(2.0 * config.dimensions)
    tau_local = 1.0 / np.sqrt(2.0 * np.sqrt(config.dimensions))
    comma_selection = case.parameter == 1.0

    for _ in range(config.generations):
        parents = rng.integers(config.population_size, size=config.population_size)
        global_noise = rng.normal(size=(config.population_size, 1))
        local_noise = rng.normal(size=population.shape)
        adaptation = np.clip(
            tau_global * global_noise + tau_local * local_noise, -50.0, 50.0
        )
        child_sigma = np.clip(
            sigma[parents] * np.exp(adaptation),
            1e-8 * (config.upper_bound - config.lower_bound),
            config.upper_bound - config.lower_bound,
        )
        children = np.clip(
            population[parents] + child_sigma * rng.normal(size=population.shape),
            config.lower_bound,
            config.upper_bound,
        )
        child_fitness = rastrigin(children)

        if comma_selection:
            candidates, candidate_sigma, candidate_fitness = (
                children,
                child_sigma,
                child_fitness,
            )
        else:
            candidates = np.concatenate((population, children), axis=0)
            candidate_sigma = np.concatenate((sigma, child_sigma), axis=0)
            candidate_fitness = np.concatenate((fitness, child_fitness), axis=0)

        selected = np.argsort(candidate_fitness, kind="stable")[
            : config.population_size
        ]
        population = candidates[selected].copy()
        sigma = candidate_sigma[selected].copy()
        fitness = candidate_fitness[selected].copy()

    return population, fitness
