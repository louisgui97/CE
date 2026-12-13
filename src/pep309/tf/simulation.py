from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pep309.tf.encoding import Q_MAX, S_MAX, Policy, decode
from pep309.tf.instances import Instance, Scenarios

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Evaluation:
    """Mean costs over scenarios for each of the P policies."""

    total: FloatArray
    purchase: FloatArray
    ordering: FloatArray
    holding: FloatArray
    stockout: FloatArray
    fill_rate: FloatArray
    product_orders: FloatArray
    supplier_orders: FloatArray
    std: FloatArray
    scenarios: int

    @property
    def standard_error(self) -> FloatArray:
        return self.std / np.sqrt(self.scenarios)


def simulate(instance: Instance, policy: Policy, scenarios: Scenarios) -> Evaluation:
    """Simulate P policies over N scenarios at once (arrays shaped P x N x I).

    Event order per period: review stock, order up to S if stock <= s (zero lead time),
    charge each used supplier's fixed cost once, meet demand with lost sales, then
    charge holding on ending stock and unit plus fixed stockout costs.
    """
    if scenarios.demand.shape[1:] != (instance.num_periods, instance.num_products):
        raise ValueError("cenarios incompativeis com a instancia")
    if policy.reorder_points.shape[1] != instance.num_products:
        raise ValueError("politica incompativel com a instancia")
    if np.any(policy.suppliers >= instance.num_suppliers):
        raise ValueError("fornecedor inexistente na politica")

    count = policy.count
    products = np.arange(instance.num_products)
    reorder = policy.reorder_points[:, None, :]
    order_up_to = policy.order_up_to[:, None, :]
    unit_price = instance.prices[products[None, :], policy.suppliers][:, None, :]
    assignment = (
        policy.suppliers[..., None] == np.arange(instance.num_suppliers)
    ).astype(np.float64)

    shape = (count, scenarios.count)
    inventory = np.broadcast_to(
        scenarios.initial_stock[None].astype(np.float64),
        (count, scenarios.count, instance.num_products),
    ).copy()
    purchase = np.zeros(shape)
    ordering = np.zeros(shape)
    holding = np.zeros(shape)
    stockout = np.zeros(shape)
    lost_units = np.zeros(shape)
    product_orders = np.zeros(shape)
    supplier_orders = np.zeros(shape)

    for period in range(instance.num_periods):
        demand = scenarios.demand[None, :, period, :]
        order = np.where(inventory <= reorder, order_up_to - inventory, 0.0)
        purchase += (order * unit_price).sum(axis=-1)
        supplier_used = (
            np.einsum("pni,pij->pnj", (order > 0.0).astype(np.float64), assignment) > 0.0
        )
        ordering += supplier_used @ instance.order_costs
        product_orders += (order > 0.0).sum(axis=-1)
        supplier_orders += supplier_used.sum(axis=-1)
        available = inventory + order
        lost = np.maximum(demand - available, 0.0)
        inventory = np.maximum(available - demand, 0.0)
        holding += inventory @ instance.holding_costs
        stockout += lost @ instance.stockout_costs + instance.fixed_stockout_cost * (
            lost > 0.0
        ).sum(axis=-1)
        lost_units += lost.sum(axis=-1)

    total = purchase + ordering + holding + stockout
    total_demand = scenarios.demand.sum(axis=(1, 2)).astype(np.float64)
    return Evaluation(
        total=total.mean(axis=1),
        purchase=purchase.mean(axis=1),
        ordering=ordering.mean(axis=1),
        holding=holding.mean(axis=1),
        stockout=stockout.mean(axis=1),
        fill_rate=(1.0 - lost_units / total_demand[None, :]).mean(axis=1),
        product_orders=product_orders.mean(axis=1),
        supplier_orders=supplier_orders.mean(axis=1),
        std=total.std(axis=1, ddof=1) if scenarios.count > 1 else np.zeros(count),
        scenarios=scenarios.count,
    )


@dataclass(frozen=True)
class PolicyObjective:
    """Fitness: SAA mean cost of decoded chromosomes over fixed (CRN) scenarios."""

    instance: Instance
    scenarios: Scenarios
    s_max: float = S_MAX
    q_max: float = Q_MAX

    @property
    def dimensions(self) -> int:
        return self.instance.dimensions

    def decode(self, population: FloatArray) -> Policy:
        return decode(population, self.instance.num_suppliers, self.s_max, self.q_max)

    def __call__(self, population: FloatArray) -> FloatArray:
        return simulate(self.instance, self.decode(population), self.scenarios).total
