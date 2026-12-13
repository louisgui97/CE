from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from pep309.tf.baselines import heuristic_policy
from pep309.tf.de import DESettings
from pep309.tf.experiment import (
    DEFAULT_BUDGET,
    DEFAULT_TRAIN_SCENARIOS,
    GRID_STEP,
    HEADER,
    RunRecord,
    Settings,
    instance_tasks,
    run_tasks,
    write_records,
)
from pep309.tf.ga import GASettings
from pep309.tf.instances import load_instance, load_scenarios
from pep309.tf.simulation import simulate

GA_GRID = tuple(
    GASettings(population_size=size, crossover=crossover, mutation_factor=factor)
    for size in (30, 50, 100)
    for crossover in ("aritmetico", "blx")
    for factor in (1.0, 3.0)
)
DE_GRID = tuple(
    DESettings(population_size=size, strategy=strategy, mutation_weight=weight, crossover_rate=rate)
    for size in (30, 50, 100)
    for strategy in ("rand", "best")
    for weight, rate in ((0.5, 0.9), (0.8, 0.9), (0.5, 0.3))
)
PILOT_GA = GASettings(population_size=50, crossover="blx", mutation_factor=1.0)
PILOT_DE = DESettings(population_size=50, strategy="rand", mutation_weight=0.5, crossover_rate=0.9)
PILOT_TRAIN_SIZES = (25, 50, 100)
PILOT_SE_SIZES = (10, 25, 50, 100, 200)
PILOT_LONG_BUDGET = 30_000
PILOT_CHECKPOINTS = (5_000, 10_000, 20_000, 30_000)


def _calibration_paths(instance_dir: Path) -> tuple[list[Path], list[Path]]:
    instances = sorted((instance_dir / "calibracao").glob("*.json"))
    if not instances:
        raise ValueError(f"nenhuma instancia de calibracao em {instance_dir / 'calibracao'}")
    return instances, [path.with_name(f"{path.stem}_validacao.npz") for path in instances]


def run_pilot(
    instance_dir: Path, output: Path, master_seed: int, runs: int, workers: int
) -> dict[str, Any]:
    """Pilot study used to fix N_train, the evaluation budget and the decoding bounds."""
    instance_paths, validation_paths = _calibration_paths(instance_dir)
    seed_rng = np.random.default_rng([master_seed, 4])

    standard_error: dict[str, Any] = {}
    for path, validation_path in zip(instance_paths, validation_paths):
        instance = load_instance(path)
        evaluation = simulate(instance, heuristic_policy(instance), load_scenarios(validation_path))
        relative_std = float(evaluation.std[0] / evaluation.total[0])
        standard_error[instance.name] = {
            "mean": float(evaluation.total[0]),
            "std": float(evaluation.std[0]),
            "relative_se_pct": {
                str(size): 100.0 * relative_std / np.sqrt(size) for size in PILOT_SE_SIZES
            },
        }

    train_tasks = [
        task
        for size in PILOT_TRAIN_SIZES
        for task in instance_tasks(
            instance_paths, validation_paths, [("AG", PILOT_GA, f"N={size}")], runs,
            np.random.default_rng([master_seed, 5]), DEFAULT_BUDGET, size,
        )
    ]
    budget_tasks = instance_tasks(
        instance_paths,
        validation_paths,
        [("AG", PILOT_GA, PILOT_GA.label), ("ED", PILOT_DE, PILOT_DE.label)],
        runs,
        seed_rng,
        PILOT_LONG_BUDGET,
        DEFAULT_TRAIN_SCENARIOS,
    )
    outputs = run_tasks(train_tasks + budget_tasks, workers, "piloto")
    train_outputs = outputs[: len(train_tasks)]
    budget_outputs = outputs[len(train_tasks) :]

    train_size: dict[str, Any] = {}
    for record, _ in train_outputs:
        entry = train_size.setdefault(record.instance, {}).setdefault(record.config, [])
        entry.append(record)
    train_summary = {
        instance: {
            config: {
                "validation_mean": float(np.mean([r.eval_cost for r in rows])),
                "validation_std": float(np.std([r.eval_cost for r in rows], ddof=1)),
                "train_bias_pct": float(
                    np.mean([100.0 * (r.train_cost - r.eval_cost) / r.eval_cost for r in rows])
                ),
                "seconds": float(np.mean([r.elapsed_seconds for r in rows])),
            }
            for config, rows in configs.items()
        }
        for instance, configs in train_size.items()
    }

    plateau: dict[str, Any] = {}
    for record, curve in budget_outputs:
        checkpoints = {
            str(budget): float(curve[budget // GRID_STEP - 1]) for budget in PILOT_CHECKPOINTS
        }
        entry = plateau.setdefault(record.instance, {}).setdefault(record.method, [])
        entry.append({"checkpoints": checkpoints, "validation": record.eval_cost})
    plateau_summary = {
        instance: {
            method: {
                "improvement_after_pct": {
                    str(budget): float(
                        np.mean(
                            [
                                100.0
                                * (row["checkpoints"][str(budget)] - row["checkpoints"][str(PILOT_LONG_BUDGET)])
                                / row["checkpoints"][str(PILOT_LONG_BUDGET)]
                                for row in rows
                            ]
                        )
                    )
                    for budget in PILOT_CHECKPOINTS
                },
                "validation_mean": float(np.mean([row["validation"] for row in rows])),
            }
            for method, rows in methods.items()
        }
        for instance, methods in plateau.items()
    }

    all_records = [record for record, _ in outputs]
    bounds = {
        "fraction_s_at_bound": float(np.mean([record.bound_s for record in all_records])),
        "fraction_q_at_bound": float(np.mean([record.bound_q for record in all_records])),
        "max_s_at_bound": float(np.max([record.bound_s for record in all_records])),
        "max_q_at_bound": float(np.max([record.bound_q for record in all_records])),
    }
    payload = {
        "seed": master_seed,
        "runs": runs,
        "settings": {"AG": asdict(PILOT_GA), "ED": asdict(PILOT_DE)},
        "standard_error": standard_error,
        "train_size": train_summary,
        "budget": plateau_summary,
        "bounds": bounds,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_records(output / "piloto.csv", all_records)
    (output / "piloto.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_pilot_report(output / "piloto.md", payload)
    return payload


def _write_pilot_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Trabalho Final - estudo piloto",
        "",
        HEADER,
        "",
        f"Configurações de referência: {PILOT_GA.label}; {PILOT_DE.label}. "
        f"{payload['runs']} execuções por caso nas instâncias de calibração; custos avaliados "
        "nos cenários de validação.",
        "",
        "## Erro-padrão relativo da média (heurística, % do custo)",
        "",
        "| Instância | CV | " + " | ".join(f"N={n}" for n in PILOT_SE_SIZES) + " |",
        "|---|---:|" + "---:|" * len(PILOT_SE_SIZES),
    ]
    for name, data in payload["standard_error"].items():
        lines.append(
            f"| {name} | {data['std'] / data['mean']:.3f} | "
            + " | ".join(f"{data['relative_se_pct'][str(n)]:.2f}" for n in PILOT_SE_SIZES)
            + " |"
        )
    lines += [
        "",
        "## Tamanho do conjunto de treino (AG, 10.000 avaliações)",
        "",
        "| Instância | N treino | Custo validação (média ± dp) | Viés treino-validação (%) | Tempo (s) |",
        "|---|---|---:|---:|---:|",
    ]
    for name, configs in payload["train_size"].items():
        for config, data in configs.items():
            lines.append(
                f"| {name} | {config} | {data['validation_mean']:,.0f} ± {data['validation_std']:,.0f} | "
                f"{data['train_bias_pct']:.2f} | {data['seconds']:.1f} |"
            )
    lines += [
        "",
        "## Orçamento: excesso do melhor custo de treino em relação a 30.000 avaliações (%)",
        "",
        "| Instância | Método | "
        + " | ".join(f"{b:,}".replace(",", ".") for b in PILOT_CHECKPOINTS)
        + " | Validação final |",
        "|---|---|" + "---:|" * (len(PILOT_CHECKPOINTS) + 1),
    ]
    for name, methods in payload["budget"].items():
        for method, data in methods.items():
            lines.append(
                f"| {name} | {method} | "
                + " | ".join(
                    f"{data['improvement_after_pct'][str(b)]:.2f}" for b in PILOT_CHECKPOINTS
                )
                + f" | {data['validation_mean']:,.0f} |"
            )
    bounds = payload["bounds"]
    lines += [
        "",
        "## Genes nos limites da decodificação",
        "",
        f"- Fração média de produtos com s no limite s_max: {bounds['fraction_s_at_bound']:.4f} "
        f"(máximo por execução {bounds['max_s_at_bound']:.4f})",
        f"- Fração média de produtos com S - s no limite Q_max: {bounds['fraction_q_at_bound']:.4f} "
        f"(máximo por execução {bounds['max_q_at_bound']:.4f})",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rank_configs(
    records: list[RunRecord], method: str, grid: tuple[Settings, ...]
) -> list[dict[str, Any]]:
    instances = sorted({record.instance for record in records})
    labels = [settings.label for settings in grid if settings is not None]
    means = np.asarray(
        [
            [
                np.mean(
                    [
                        r.eval_cost
                        for r in records
                        if r.method == method and r.config == label and r.instance == instance
                    ]
                )
                for instance in instances
            ]
            for label in labels
        ]
    )
    ranks = np.column_stack([rankdata(means[:, column]) for column in range(len(instances))])
    best = means.min(axis=0)
    rows = []
    for index, (label, settings) in enumerate(zip(labels, grid)):
        seconds = [r.elapsed_seconds for r in records if r.method == method and r.config == label]
        rows.append(
            {
                "label": label,
                "settings": asdict(settings),
                "mean_cost": dict(zip(instances, means[index].tolist())),
                "rpd_pct": dict(zip(instances, (100.0 * (means[index] - best) / best).tolist())),
                "average_rank": float(ranks[index].mean()),
                "average_rpd_pct": float(np.mean(100.0 * (means[index] - best) / best)),
                "seconds": float(np.mean(seconds)),
            }
        )
    rows.sort(key=lambda row: (row["average_rank"], row["average_rpd_pct"]))
    return rows


def run_calibration(
    instance_dir: Path,
    output: Path,
    master_seed: int,
    runs: int,
    budget: int,
    train_scenarios: int,
    workers: int,
) -> dict[str, Any]:
    """Full factorial tuning of AG and ED on the calibration instances (validation cost)."""
    instance_paths, validation_paths = _calibration_paths(instance_dir)
    methods = [("AG", settings, settings.label) for settings in GA_GRID] + [
        ("ED", settings, settings.label) for settings in DE_GRID
    ]
    tasks = instance_tasks(
        instance_paths,
        validation_paths,
        methods,
        runs,
        np.random.default_rng([master_seed, 3]),
        budget,
        train_scenarios,
    )
    records = [record for record, _ in run_tasks(tasks, workers, "calibracao")]
    output.mkdir(parents=True, exist_ok=True)
    write_records(output / "calibracao.csv", records)
    payload: dict[str, Any] = {
        "seed": master_seed,
        "runs": runs,
        "budget": budget,
        "train_scenarios": train_scenarios,
        "validation_scenarios": load_scenarios(validation_paths[0]).count,
    }
    for method, grid in (("AG", GA_GRID), ("ED", DE_GRID)):
        table = _rank_configs(records, method, grid)
        payload[method] = {"selected": table[0]["settings"], "label": table[0]["label"], "table": table}
    (output / "calibracao.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_calibration_report(output / "calibracao.md", payload)
    return payload


def _write_calibration_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Trabalho Final - calibração",
        "",
        HEADER,
        "",
        f"Fatorial completo, {payload['runs']} execuções por configuração e instância de "
        f"calibração, orçamento de {payload['budget']} avaliações, {payload['train_scenarios']} "
        f"cenários de treino e {payload['validation_scenarios']} cenários de validação. "
        "Critério: menor posto médio do custo médio de validação (desempate pelo RPD médio).",
    ]
    for method in ("AG", "ED"):
        table = payload[method]["table"]
        instances = list(table[0]["mean_cost"])
        lines += [
            "",
            f"## {method} - selecionada: {payload[method]['label']}",
            "",
            "| Configuração | " + " | ".join(instances) + " | Posto médio | RPD médio (%) | Tempo (s) |",
            "|---|" + "---:|" * (len(instances) + 3),
        ]
        for row in table:
            lines.append(
                f"| {row['label']} | "
                + " | ".join(f"{row['mean_cost'][name]:,.0f}" for name in instances)
                + f" | {row['average_rank']:.2f} | {row['average_rpd_pct']:.2f} | {row['seconds']:.1f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
