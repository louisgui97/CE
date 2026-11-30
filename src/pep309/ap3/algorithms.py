from __future__ import annotations

from time import perf_counter

import numpy as np

from pep309.ap3.ant_colony import run_aco
from pep309.ap3.clonal import run_clonal
from pep309.ap3.common import AP3Config, AP3Result, AlgorithmCase
from pep309.ap3.es import run_es
from pep309.ap3.pso import run_pso

AP3_CASES = (
    AlgorithmCase("ES-1", "ES", "(μ+λ)-ES", 0.0, "selection"),
    AlgorithmCase("ES-2", "ES", "(μ,λ)-ES", 1.0, "selection"),
    AlgorithmCase("ACO-1", "ACO", "ACOR, q=0.1", 0.1, "q"),
    AlgorithmCase("ACO-2", "ACO", "ACOR, q=0.5", 0.5, "q"),
    AlgorithmCase("Clonal-1", "Clonal", "CLONALG, αmax=0.1", 0.1, "alpha"),
    AlgorithmCase("Clonal-2", "Clonal", "CLONALG, αmax=0.3", 0.3, "alpha"),
    AlgorithmCase("PSO-1", "PSO", "inércia linear 0.9→0.4", 0.9, "inertia"),
    AlgorithmCase("PSO-2", "PSO", "inércia constante 0.7", 0.7, "inertia"),
)

_RUNNERS = {
    "ES": run_es,
    "ACO": run_aco,
    "Clonal": run_clonal,
    "PSO": run_pso,
}


def run_algorithm(
    case: AlgorithmCase, seed: int, config: AP3Config = AP3Config()
) -> AP3Result:
    if case not in AP3_CASES:
        raise ValueError(f"caso da AP3 desconhecido: {case.name}")
    rng = np.random.default_rng(seed)
    started = perf_counter()
    population, fitness = _RUNNERS[case.family](case, rng, config)
    best_index = int(np.argmin(fitness))
    worst_index = int(np.argmax(fitness))
    return AP3Result(
        best_fitness=float(fitness[best_index]),
        worst_fitness=float(fitness[worst_index]),
        best_individual=population[best_index].copy(),
        worst_individual=population[worst_index].copy(),
        elapsed_seconds=perf_counter() - started,
    )


__all__ = [
    "AP3_CASES",
    "AP3Config",
    "AP3Result",
    "AlgorithmCase",
    "run_algorithm",
]
