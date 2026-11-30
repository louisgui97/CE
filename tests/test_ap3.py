import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pep309.ap3.algorithms import AP3_CASES, AP3Config, run_algorithm
from pep309.ap3.experiment import (
    _holm_adjust,
    _write_fitness_plot,
    load_best_reference,
    run_experiment,
)


@pytest.mark.parametrize("case", AP3_CASES)
def test_all_metaheuristics_return_feasible_individuals(case) -> None:
    config = AP3Config(population_size=8, dimensions=4, generations=3)
    result = run_algorithm(case, seed=42, config=config)
    assert result.best_fitness <= result.worst_fitness
    assert result.best_individual.shape == (4,)
    assert result.worst_individual.shape == (4,)
    assert np.all(result.best_individual >= config.lower_bound)
    assert np.all(result.best_individual <= config.upper_bound)
    assert np.all(result.worst_individual >= config.lower_bound)
    assert np.all(result.worst_individual <= config.upper_bound)


def test_all_metaheuristics_are_reproducible() -> None:
    config = AP3Config(population_size=8, dimensions=3, generations=2)
    for case in AP3_CASES:
        first = run_algorithm(case, seed=91, config=config)
        second = run_algorithm(case, seed=91, config=config)
        assert first.best_fitness == second.best_fitness
        np.testing.assert_array_equal(first.best_individual, second.best_individual)


def test_experiment_pairs_all_cases_by_seed() -> None:
    config = AP3Config(population_size=6, dimensions=2, generations=1)
    records = run_experiment([11, 22], master_seed=7, config=config)
    assert len(records) == len(AP3_CASES) * 2
    for run, seed in ((1, 11), (2, 22)):
        pair = [record for record in records if record.run == run]
        assert {record.case for record in pair} == {
            case.name for case in AP3_CASES
        }
        assert {record.seed for record in pair} == {seed}


def test_load_best_reference_selects_case_by_mean(tmp_path) -> None:
    path = tmp_path / "previous.json"
    records = [
        {"case": "Caso A", "run": 1, "seed": 10, "best_fitness": 20.0},
        {"case": "Caso B", "run": 1, "seed": 10, "best_fitness": 5.0},
        {"case": "Caso A", "run": 2, "seed": 20, "best_fitness": 12.0},
        {"case": "Caso B", "run": 2, "seed": 20, "best_fitness": 7.0},
    ]
    path.write_text(json.dumps({"records": records}), encoding="utf-8")
    reference = load_best_reference(path, "APx", runs=2)
    assert reference.best_case == "Caso B"
    assert reference.seeds == [10, 20]
    assert reference.scores == [5.0, 7.0]


def test_holm_adjustment_is_monotonic_and_bounded() -> None:
    adjusted = _holm_adjust([0.04, 0.001, 0.02])
    assert adjusted == pytest.approx([0.04, 0.003, 0.04])
    assert all(0.0 <= value <= 1.0 for value in adjusted)


def test_fitness_plot_is_valid_svg_for_every_case(tmp_path) -> None:
    config = AP3Config(population_size=6, dimensions=2, generations=1)
    records = run_experiment([11, 22], master_seed=7, config=config)
    path = tmp_path / "extremos-fitness.svg"
    _write_fitness_plot(path, records)

    root = ET.parse(path).getroot()
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    labels = root.findall(".//svg:text[@class='label']", namespace)
    assert len(labels) == len(AP3_CASES)
    assert root.find("svg:title", namespace) is not None


def test_config_rejects_small_population() -> None:
    with pytest.raises(ValueError, match="population_size"):
        AP3Config(population_size=3)
