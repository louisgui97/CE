import numpy as np
import pytest

from pep309.tf.baselines import heuristic_policy, run_random_search
from pep309.tf.de import DESettings, run_de
from pep309.tf.encoding import Policy, decode
from pep309.tf.experiment import (
    GRID_STEP,
    execute_task,
    friedman_posthoc,
    holm_adjust,
    instance_tasks,
    run_tasks,
)
from pep309.tf.ga import GASettings, run_ga
from pep309.tf.instances import (
    DEMAND_RANGE,
    Instance,
    Scenarios,
    build_instance_sets,
    generate_scenarios,
    load_instance,
    save_instance,
    save_scenarios,
)
from pep309.tf.policies import parse_policies
from pep309.tf.simulation import PolicyObjective, simulate


def _instance(products: int = 1, suppliers: int = 1, periods: int = 2) -> Instance:
    return Instance(
        name="mini",
        num_products=products,
        num_suppliers=suppliers,
        num_periods=periods,
        structure="hom",
        seed=0,
        prices=np.full((products, suppliers), 5.0),
        order_costs=np.full(suppliers, 50.0),
        holding_costs=np.ones(products),
        stockout_costs=np.full(products, 10.0),
        fixed_stockout_cost=30.0,
    )


def _policy(s: list[float], big_s: list[float], suppliers: list[int]) -> Policy:
    return Policy(
        reorder_points=np.array([s], dtype=np.float64),
        order_up_to=np.array([big_s], dtype=np.float64),
        suppliers=np.array([suppliers], dtype=np.int64),
    )


def test_simulation_matches_hand_computed_costs() -> None:
    scenarios = Scenarios(initial_stock=np.array([[10]]), demand=np.array([[[30], [50]]]))
    result = simulate(_instance(), _policy([20], [40], [0]), scenarios)
    # Two orders of 30 units; ending stock 10 then 0; 10 units lost in period 2.
    assert result.purchase[0] == pytest.approx(300.0)
    assert result.ordering[0] == pytest.approx(100.0)
    assert result.holding[0] == pytest.approx(10.0)
    assert result.stockout[0] == pytest.approx(10 * 10.0 + 30.0)
    assert result.total[0] == pytest.approx(540.0)
    assert result.fill_rate[0] == pytest.approx(1.0 - 10 / 80)


def test_supplier_fixed_cost_is_shared_and_requires_positive_order() -> None:
    instance = _instance(products=2, periods=1)
    scenarios = Scenarios(initial_stock=np.array([[10, 10]]), demand=np.array([[[1, 1]]]))
    both = simulate(instance, _policy([20, 20], [40, 40], [0, 0]), scenarios)
    assert both.ordering[0] == pytest.approx(50.0)
    assert both.product_orders[0] == 2.0
    assert both.supplier_orders[0] == 1.0
    # Stock at the reorder point but already at S: no order, so no fixed cost.
    none = simulate(instance, _policy([10, 10], [10, 10], [0, 0]), scenarios)
    assert none.ordering[0] == 0.0
    assert none.purchase[0] == 0.0
    assert none.supplier_orders[0] == 0.0


def test_policy_text_round_trip_is_exact() -> None:
    policy = decode(np.random.default_rng(3).random((4, 9)), num_suppliers=3)
    parsed = parse_policies([policy.describe(index) for index in range(4)])
    np.testing.assert_array_equal(parsed.reorder_points, policy.reorder_points)
    np.testing.assert_array_equal(parsed.order_up_to, policy.order_up_to)
    np.testing.assert_array_equal(parsed.suppliers, policy.suppliers)


def test_decoding_is_feasible_at_bounds() -> None:
    genes = np.array([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [1.2, -0.1, 0.5, 0.5, 0.5, 0.999]])
    policy = decode(genes, num_suppliers=3, s_max=400, q_max=800)
    np.testing.assert_array_equal(policy.reorder_points, [[0, 400], [400, 200]])
    np.testing.assert_array_equal(policy.order_up_to, [[0, 1200], [400, 600]])
    np.testing.assert_array_equal(policy.suppliers, [[0, 2], [1, 2]])


def test_batch_evaluation_equals_individual_evaluation() -> None:
    instance = build_instance_sets(309)[0][1]
    objective = PolicyObjective(instance, generate_scenarios(instance, 20, seed=3))
    population = np.random.default_rng(4).random((5, objective.dimensions))
    batch = objective(population)
    single = [objective(population[index : index + 1])[0] for index in range(5)]
    np.testing.assert_allclose(batch, single)


@pytest.mark.parametrize(
    "runner",
    [
        lambda objective, rng: run_ga(objective, 333, GASettings(population_size=20), rng),
        lambda objective, rng: run_ga(
            objective, 333, GASettings(population_size=20, crossover="blx"), rng
        ),
        lambda objective, rng: run_de(objective, 333, DESettings(population_size=20), rng),
        lambda objective, rng: run_de(
            objective, 333, DESettings(population_size=20, strategy="best"), rng
        ),
        lambda objective, rng: run_random_search(objective, 333, rng),
    ],
)
def test_methods_respect_budget_and_are_reproducible(runner) -> None:
    instance = build_instance_sets(309)[0][0]
    objective = PolicyObjective(instance, generate_scenarios(instance, 10, seed=5))
    first = runner(objective, np.random.default_rng(8))
    second = runner(objective, np.random.default_rng(8))
    assert first.evaluations == 333
    assert first.history_evaluations[-1] == 333
    assert np.all(np.diff(first.history_best) <= 0.0)
    assert first.best_fitness == pytest.approx(objective(first.best_individual[None])[0])
    assert first.best_fitness == second.best_fitness
    np.testing.assert_array_equal(first.best_individual, second.best_individual)


def test_instances_round_trip_and_respect_ranges(tmp_path) -> None:
    calibration, test = build_instance_sets(309)
    assert len(calibration) == 3 and len(test) == 12
    assert len({instance.seed for instance in calibration + test}) == 15
    instance = test[-1]
    save_instance(instance, tmp_path / "instancia.json")
    loaded = load_instance(tmp_path / "instancia.json")
    np.testing.assert_array_equal(loaded.prices, instance.prices)
    assert loaded.fixed_stockout_cost == instance.fixed_stockout_cost
    scenarios = generate_scenarios(instance, 50, seed=1)
    assert scenarios.demand.min() >= DEMAND_RANGE[0]
    assert scenarios.demand.max() < DEMAND_RANGE[1]
    policy = heuristic_policy(instance)
    assert np.all(policy.order_up_to >= policy.reorder_points)


def test_paired_tasks_share_training_data_and_record_curves(tmp_path) -> None:
    instance = build_instance_sets(309)[0][0]
    save_instance(instance, tmp_path / "inst.json")
    save_scenarios(generate_scenarios(instance, 30, seed=2), tmp_path / "inst.npz", seed=2)
    methods = [
        ("AG", GASettings(population_size=10), "ag"),
        ("ED", DESettings(population_size=10), "ed"),
        ("BA", None, "ba"),
    ]
    tasks = instance_tasks(
        [tmp_path / "inst.json"], [tmp_path / "inst.npz"], methods, 2,
        np.random.default_rng(1), budget=500, train_scenarios=5,
    )
    assert len(tasks) == 6
    assert len({task.run_seed for task in tasks if task.run == 1}) == 1
    outputs = run_tasks(tasks, workers=1, label="teste", progress=lambda _: None)
    records = [record for record, _ in outputs]
    assert [record.method for record in records] == ["AG", "ED", "BA"] * 2
    assert all(record.evaluations == 500 for record in records)
    for record, curve in outputs:
        assert len(curve) == 500 // GRID_STEP
        assert curve[-1] == pytest.approx(record.train_cost)
    again, _ = execute_task(tasks[0])
    assert again.eval_cost == records[0].eval_cost


def test_holm_adjustment_is_monotone_and_capped() -> None:
    adjusted = holm_adjust(np.array([0.01, 0.04, 0.03, 0.5]))
    np.testing.assert_allclose(adjusted, [0.04, 0.09, 0.09, 0.5])


def test_friedman_posthoc_ranks_dominant_method_first() -> None:
    means = np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5], [1.0, 3.0, 2.0], [1.2, 2.2, 3.2]])
    result = friedman_posthoc(means, ["a", "b", "c"])
    assert result["control"] == "a"
    assert result["average_ranks"]["a"] == pytest.approx(1.0)
    assert set(result["comparisons"]) == {"b", "c"}
    assert result["comparisons"]["c"]["p_holm"] <= 1.0
