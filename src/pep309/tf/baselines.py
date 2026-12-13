from __future__ import annotations

from time import perf_counter

import numpy as np

from pep309.tf.encoding import Q_MAX, Policy
from pep309.tf.instances import DEMAND_RANGE, Instance
from pep309.tf.search import BudgetTracker, Objective, SearchResult

RANDOM_SEARCH_BATCH = 100


def heuristic_policy(instance: Instance, q_max: float = Q_MAX) -> Policy:
    """Classical (s,S) rule: EOQ supplier choice and newsvendor reorder point.

    It ignores the fixed cost shared by products of the same supplier and the fixed
    stockout cost.
    """
    low, high = DEMAND_RANGE[0], DEMAND_RANGE[1] - 1
    mean_demand = (low + high) / 2.0
    holding = np.maximum(instance.holding_costs, 1e-9)[:, None]
    lot = np.minimum(q_max, np.sqrt(2.0 * instance.order_costs[None, :] * mean_demand / holding))
    unit_cost = instance.prices + instance.order_costs[None, :] / lot + holding * lot / (
        2.0 * mean_demand
    )
    products = np.arange(instance.num_products)
    suppliers = np.argmin(unit_cost, axis=1)
    price = instance.prices[products, suppliers]
    margin = instance.stockout_costs - price
    critical_ratio = np.clip(margin / (margin + holding[:, 0]), 0.0, 1.0)
    # Quantile of the discrete uniform demand U{low..high} at the critical ratio.
    reorder = np.clip(
        np.ceil(critical_ratio * (high - low + 1)) + low - 1, low, high
    ).astype(np.float64)
    order_up_to = reorder + np.rint(lot[products, suppliers])
    return Policy(
        reorder_points=reorder[None, :],
        order_up_to=order_up_to[None, :],
        suppliers=suppliers[None, :].astype(np.int64),
    )


def run_random_search(
    objective: Objective,
    budget: int,
    rng: np.random.Generator,
    batch_size: int = RANDOM_SEARCH_BATCH,
) -> SearchResult:
    """Sample uniform chromosomes in [0,1]^n with the same evaluation budget."""
    started = perf_counter()
    tracker = BudgetTracker(objective, budget)
    while tracker.remaining > 0:
        tracker.evaluate(rng.random((min(batch_size, tracker.remaining), objective.dimensions)))
    return tracker.result(perf_counter() - started)
