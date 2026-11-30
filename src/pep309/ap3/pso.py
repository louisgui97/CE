from __future__ import annotations

import numpy as np

from pep309.ap3.common import AP3Config, AlgorithmCase, FloatArray, initial_population
from pep309.objectives import rastrigin


def run_pso(
    case: AlgorithmCase, rng: np.random.Generator, config: AP3Config
) -> tuple[FloatArray, FloatArray]:
    positions = initial_population(rng, config)
    velocities = rng.uniform(
        -0.1 * (config.upper_bound - config.lower_bound),
        0.1 * (config.upper_bound - config.lower_bound),
        size=positions.shape,
    )
    fitness = rastrigin(positions)
    personal_best = positions.copy()
    personal_fitness = fitness.copy()
    global_index = int(np.argmin(personal_fitness))
    global_best = personal_best[global_index].copy()
    span = config.upper_bound - config.lower_bound
    velocity_limit = 0.2 * span
    cognitive = 2.05
    social = 2.05

    for generation in range(config.generations):
        if case.name == "PSO-1":
            inertia = 0.9 - (0.5 * generation / max(config.generations - 1, 1))
        else:
            inertia = case.parameter
        velocities = (
            inertia * velocities
            + cognitive * rng.random(positions.shape) * (personal_best - positions)
            + social * rng.random(positions.shape) * (global_best - positions)
        )
        velocities = np.clip(velocities, -velocity_limit, velocity_limit)
        positions = np.clip(
            positions + velocities, config.lower_bound, config.upper_bound
        )
        fitness = rastrigin(positions)
        improved = fitness < personal_fitness
        personal_best[improved] = positions[improved]
        personal_fitness[improved] = fitness[improved]
        global_index = int(np.argmin(personal_fitness))
        global_best = personal_best[global_index].copy()

    return personal_best, personal_fitness
