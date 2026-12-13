from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# Intervalos do modelo do mestrado (rl_inventory/config.py); o limite superior e exclusivo,
# como em numpy.random.Generator.integers.
DEMAND_RANGE = (1, 201)
INITIAL_STOCK_RANGE = (1, 100)
HOLDING_COST_MAX = 3.0
STOCKOUT_COST_RANGE = (15, 21)
FIXED_STOCKOUT_RANGE = (60, 100)
HOMOGENEOUS_PRICE_RANGE = (5, 11)
HOMOGENEOUS_ORDER_COST_RANGE = (51, 81)
# Perfil 1: preco baixo e custo fixo alto; perfil 2: preco alto e custo fixo baixo.
SUPPLIER_PROFILES = (
    {"price_range": (3, 8), "order_cost_range": (70, 101)},
    {"price_range": (8, 13), "order_cost_range": (30, 51)},
)
STRUCTURES = ("dif", "hom")
INSTANCE_CLASSES = ((3, 2), (10, 3), (30, 5))
NUM_PERIODS = 20
REPLICATES = 2


@dataclass(frozen=True)
class Instance:
    name: str
    num_products: int
    num_suppliers: int
    num_periods: int
    structure: str
    seed: int
    prices: FloatArray
    order_costs: FloatArray
    holding_costs: FloatArray
    stockout_costs: FloatArray
    fixed_stockout_cost: float

    def __post_init__(self) -> None:
        if self.num_products < 1 or self.num_suppliers < 1 or self.num_periods < 1:
            raise ValueError("produtos, fornecedores e periodos devem ser positivos")
        if self.structure not in STRUCTURES:
            raise ValueError(f"estrutura de fornecedores desconhecida: {self.structure}")
        expected = {
            "prices": (self.num_products, self.num_suppliers),
            "order_costs": (self.num_suppliers,),
            "holding_costs": (self.num_products,),
            "stockout_costs": (self.num_products,),
        }
        for field, shape in expected.items():
            if np.shape(getattr(self, field)) != shape:
                raise ValueError(f"{field} deve ter formato {shape}")

    @property
    def dimensions(self) -> int:
        return 3 * self.num_products

    @property
    def size_class(self) -> str:
        return f"i{self.num_products:02d}_j{self.num_suppliers}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "num_products": self.num_products,
            "num_suppliers": self.num_suppliers,
            "num_periods": self.num_periods,
            "structure": self.structure,
            "seed": self.seed,
            "prices": self.prices.tolist(),
            "order_costs": self.order_costs.tolist(),
            "holding_costs": self.holding_costs.tolist(),
            "stockout_costs": self.stockout_costs.tolist(),
            "fixed_stockout_cost": self.fixed_stockout_cost,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Instance:
        return cls(
            name=str(payload["name"]),
            num_products=int(payload["num_products"]),
            num_suppliers=int(payload["num_suppliers"]),
            num_periods=int(payload["num_periods"]),
            structure=str(payload["structure"]),
            seed=int(payload["seed"]),
            prices=np.asarray(payload["prices"], dtype=np.float64),
            order_costs=np.asarray(payload["order_costs"], dtype=np.float64),
            holding_costs=np.asarray(payload["holding_costs"], dtype=np.float64),
            stockout_costs=np.asarray(payload["stockout_costs"], dtype=np.float64),
            fixed_stockout_cost=float(payload["fixed_stockout_cost"]),
        )


@dataclass(frozen=True)
class Scenarios:
    """Initial stock (N, I) and demand (N, T, I) for N independent scenarios."""

    initial_stock: IntArray
    demand: IntArray

    def __post_init__(self) -> None:
        if self.initial_stock.ndim != 2 or self.demand.ndim != 3:
            raise ValueError("initial_stock deve ser (N, I) e demand (N, T, I)")
        if self.initial_stock.shape[0] != self.demand.shape[0]:
            raise ValueError("numero de cenarios inconsistente")
        if self.initial_stock.shape[1] != self.demand.shape[2]:
            raise ValueError("numero de produtos inconsistente")

    @property
    def count(self) -> int:
        return int(self.demand.shape[0])


def generate_instance(
    name: str,
    num_products: int,
    num_suppliers: int,
    structure: str,
    seed: int,
    num_periods: int = NUM_PERIODS,
) -> Instance:
    """Draw instance parameters with the master's distributions.

    In the differentiated structure, suppliers alternate between the two profiles.
    """
    if structure not in STRUCTURES:
        raise ValueError(f"estrutura de fornecedores desconhecida: {structure}")
    rng = np.random.default_rng(seed)
    prices = np.empty((num_products, num_suppliers), dtype=np.float64)
    order_costs = np.empty(num_suppliers, dtype=np.float64)
    for supplier in range(num_suppliers):
        if structure == "dif":
            profile = SUPPLIER_PROFILES[supplier % len(SUPPLIER_PROFILES)]
            price_range = profile["price_range"]
            order_cost_range = profile["order_cost_range"]
        else:
            price_range = HOMOGENEOUS_PRICE_RANGE
            order_cost_range = HOMOGENEOUS_ORDER_COST_RANGE
        prices[:, supplier] = rng.integers(*price_range, size=num_products)
        order_costs[supplier] = rng.integers(*order_cost_range)
    return Instance(
        name=name,
        num_products=num_products,
        num_suppliers=num_suppliers,
        num_periods=num_periods,
        structure=structure,
        seed=seed,
        prices=prices,
        order_costs=order_costs,
        holding_costs=HOLDING_COST_MAX * rng.random(num_products),
        stockout_costs=rng.integers(*STOCKOUT_COST_RANGE, size=num_products).astype(
            np.float64
        ),
        fixed_stockout_cost=float(rng.integers(*FIXED_STOCKOUT_RANGE)),
    )


def generate_scenarios(instance: Instance, count: int, seed: int) -> Scenarios:
    if count < 1:
        raise ValueError("count deve ser positivo")
    rng = np.random.default_rng(seed)
    initial_stock = rng.integers(
        *INITIAL_STOCK_RANGE, size=(count, instance.num_products), dtype=np.int64
    )
    demand = rng.integers(
        *DEMAND_RANGE,
        size=(count, instance.num_periods, instance.num_products),
        dtype=np.int64,
    )
    return Scenarios(initial_stock=initial_stock, demand=demand)


def instance_name(num_products: int, num_suppliers: int, structure: str, replicate: int) -> str:
    return f"i{num_products:02d}_j{num_suppliers}_{structure}_r{replicate}"


def build_instance_sets(seed: int) -> tuple[list[Instance], list[Instance]]:
    """Return (calibration, test) instances with seeds drawn from the master seed."""
    rng = np.random.default_rng(seed)
    calibration = [
        generate_instance(
            f"cal_i{products:02d}_j{suppliers}_dif",
            products,
            suppliers,
            "dif",
            int(rng.integers(2**31 - 1)),
        )
        for products, suppliers in INSTANCE_CLASSES
    ]
    test = [
        generate_instance(
            instance_name(products, suppliers, structure, replicate),
            products,
            suppliers,
            structure,
            int(rng.integers(2**31 - 1)),
        )
        for products, suppliers in INSTANCE_CLASSES
        for structure in STRUCTURES
        for replicate in range(1, REPLICATES + 1)
    ]
    return calibration, test


def save_instance(instance: Instance, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(instance.to_dict(), indent=2), encoding="utf-8")


def load_instance(path: Path) -> Instance:
    return Instance.from_dict(json.loads(path.read_text(encoding="utf-8")))


def save_scenarios(scenarios: Scenarios, path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        initial_stock=scenarios.initial_stock,
        demand=scenarios.demand,
        seed=np.int64(seed),
    )


def load_scenarios(path: Path) -> Scenarios:
    with np.load(path) as data:
        return Scenarios(
            initial_stock=data["initial_stock"].astype(np.int64),
            demand=data["demand"].astype(np.int64),
        )


def load_instance_dir(directory: Path) -> list[Instance]:
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError(f"nenhuma instancia encontrada em {directory}")
    return [load_instance(path) for path in paths]
