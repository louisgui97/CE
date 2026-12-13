"""Post-hoc analysis of the best policies: supplier choice and order consolidation."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pep309.tf.encoding import Policy
from pep309.tf.experiment import HEADER, HEURISTIC, METHOD_LABELS, METHODS, RunRecord, read_records
from pep309.tf.instances import load_instance, load_scenarios
from pep309.tf.simulation import simulate

POLICY_METHODS = (*METHODS, HEURISTIC)
METRICS = (
    "suppliers_used",
    "supplier_orders_per_period",
    "products_per_order",
    "ordering_share_pct",
    "fill_rate_pct",
)


def parse_policies(texts: Sequence[str]) -> Policy:
    """Rebuild policies from the exact 's/S/j' text stored for each run (j starts at 1)."""
    values = np.array(
        [[[int(part) for part in item.split("/")] for item in text.split(";")] for text in texts]
    )
    return Policy(
        reorder_points=values[..., 0].astype(np.float64),
        order_up_to=values[..., 1].astype(np.float64),
        suppliers=values[..., 2].astype(np.int64) - 1,
    )


def policy_statistics(records: Sequence[RunRecord], instances_dir: Path) -> dict[str, Any]:
    """Order consolidation and supplier choice of the best policy of every run on test scenarios.

    Supplier profile 1 (low price, high fixed cost) has even 0-based indices in the
    differentiated structure.
    """
    grouped: dict[tuple[str, str], list[RunRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.instance, record.method)].append(record)

    per_class: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    max_cost_deviation = 0.0
    for instance_name in sorted({record.instance for record in records}):
        instance = load_instance(instances_dir / "teste" / f"{instance_name}.json")
        scenarios = load_scenarios(instances_dir / "teste" / f"{instance_name}_cenarios.npz")
        for method in POLICY_METHODS:
            rows = sorted(grouped.get((instance_name, method), []), key=lambda row: row.run)
            if not rows:
                continue
            policy = parse_policies([row.policy for row in rows])
            evaluation = simulate(instance, policy, scenarios)
            recorded = np.array([row.eval_cost for row in rows])
            max_cost_deviation = max(
                max_cost_deviation, float(np.max(np.abs(evaluation.total - recorded) / recorded))
            )
            values = per_class[(instance.size_class, method)]
            values["reorder_point"].extend(policy.reorder_points.mean(axis=1).tolist())
            values["lot_size"].extend((policy.order_up_to - policy.reorder_points).mean(axis=1).tolist())
            values["suppliers_used"].extend(
                float(np.unique(suppliers).size) for suppliers in policy.suppliers
            )
            values["supplier_orders_per_period"].extend(
                (evaluation.supplier_orders / instance.num_periods).tolist()
            )
            values["products_per_order"].extend(
                (evaluation.product_orders / evaluation.supplier_orders).tolist()
            )
            values["ordering_share_pct"].extend((100.0 * evaluation.ordering / evaluation.total).tolist())
            values["fill_rate_pct"].extend((100.0 * evaluation.fill_rate).tolist())
            chosen_price = np.take_along_axis(instance.prices, policy.suppliers.T, axis=1).T
            values["cheapest_price_share_pct"].extend(
                (100.0 * np.mean(chosen_price == instance.prices.min(axis=1), axis=1)).tolist()
            )
            if instance.structure == "dif":
                values["profile1_share_pct"].extend(
                    (100.0 * np.mean(policy.suppliers % 2 == 0, axis=1)).tolist()
                )

    classes: dict[str, dict[str, dict[str, float]]] = {}
    for (size_class, method), values in sorted(per_class.items()):
        classes.setdefault(size_class, {})[method] = {
            name: float(np.mean(series)) for name, series in values.items()
        }
    return {"classes": classes, "max_relative_cost_deviation": max_cost_deviation}


def write_policy_report(path: Path, statistics: dict[str, Any]) -> None:
    lines = [
        "# Trabalho Final - políticas encontradas",
        "",
        HEADER,
        "",
        "Melhor política de cada execução reavaliada nos cenários de teste (médias por classe). "
        "Perfil 1: fornecedores de preço baixo e custo fixo alto (apenas instâncias 'dif'). "
        f"Desvio relativo máximo em relação ao custo registrado: "
        f"{statistics['max_relative_cost_deviation']:.2e}.",
        "",
        "| Classe | Método | s médio | S - s médio | Fornecedores usados "
        "| Pedidos a fornecedores por período "
        "| Produtos por pedido | Custo fixo de pedido / total (%) | Atendimento (%) "
        "| Produtos no fornecedor de menor preço (%) | Produtos no perfil 1 (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for size_class, methods in statistics["classes"].items():
        for method in POLICY_METHODS:
            stats = methods[method]
            lines.append(
                f"| {size_class} | {METHOD_LABELS.get(method, method)} | "
                f"{stats['reorder_point']:.1f} | {stats['lot_size']:.1f} | "
                f"{stats['suppliers_used']:.2f} | {stats['supplier_orders_per_period']:.2f} | "
                f"{stats['products_per_order']:.2f} | {stats['ordering_share_pct']:.2f} | "
                f"{stats['fill_rate_pct']:.2f} | {stats['cheapest_price_share_pct']:.1f} | "
                f"{stats.get('profile1_share_pct', float('nan')):.1f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_policy_analysis(results_dir: Path, instances_dir: Path) -> dict[str, Any]:
    statistics = policy_statistics(read_records(results_dir / "execucoes.csv"), instances_dir)
    (results_dir / "politicas.json").write_text(json.dumps(statistics, indent=2), encoding="utf-8")
    write_policy_report(results_dir / "politicas.md", statistics)
    return statistics
