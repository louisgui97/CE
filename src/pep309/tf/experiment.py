from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import friedmanchisquare, norm, rankdata, t, wilcoxon

from pep309.tf.baselines import heuristic_policy, run_random_search
from pep309.tf.de import DESettings, run_de
from pep309.tf.encoding import Q_MAX, S_MAX, Policy
from pep309.tf.ga import GASettings, run_ga
from pep309.tf.instances import (
    Instance,
    Scenarios,
    generate_scenarios,
    load_instance,
    load_scenarios,
)
from pep309.tf.search import FloatArray, SearchResult
from pep309.tf.simulation import Evaluation, PolicyObjective, simulate

METHODS = ("AG", "ED", "BA")
HEURISTIC = "HEU"
METHOD_LABELS = {
    "AG": "AG",
    "ED": "ED",
    "BA": "Busca aleatória",
    HEURISTIC: "Heurística (s,S)",
}
DEFAULT_BUDGET = 10_000
DEFAULT_TRAIN_SCENARIOS = 50
GRID_STEP = 250
BOUND_TOLERANCE = 0.995
HEADER = (
    "Aluno: Louis Guilherme Marinho de Resende  \n"
    "Matrícula: 2025.10204  \n"
    "Repositório: https://github.com/louisgui97/CE"
)

Settings = GASettings | DESettings | None


@dataclass(frozen=True)
class RunTask:
    """One independent run; scenarios and initial population derive from run_seed."""

    instance_path: str
    evaluation_path: str
    method: str
    settings: Settings
    config: str
    run: int
    run_seed: int
    budget: int = DEFAULT_BUDGET
    train_scenarios: int = DEFAULT_TRAIN_SCENARIOS
    shared_size: int = 100
    grid_step: int = GRID_STEP
    s_max: float = S_MAX
    q_max: float = Q_MAX


@dataclass(frozen=True)
class RunRecord:
    """Result of one run; eval_* fields use the out-of-sample scenarios of the task."""

    instance: str
    size_class: str
    structure: str
    method: str
    config: str
    run: int
    seed: int
    train_cost: float
    eval_cost: float
    purchase: float
    ordering: float
    holding: float
    stockout: float
    fill_rate: float
    eval_std: float
    evaluations: int
    elapsed_seconds: float
    suppliers_used: int
    bound_s: float
    bound_q: float
    policy: str
    genes: list[float] = field(default_factory=list)


@lru_cache(maxsize=32)
def _cached_instance(path: str) -> Instance:
    return load_instance(Path(path))


@lru_cache(maxsize=32)
def _cached_scenarios(path: str) -> Scenarios:
    return load_scenarios(Path(path))


def run_streams(run_seed: int) -> tuple[int, np.random.Generator, np.random.Generator]:
    """Training-scenario seed, shared-population rng and method rng of a run."""
    scenario, population, method = np.random.SeedSequence(run_seed).spawn(3)
    return int(scenario.generate_state(1)[0]), np.random.default_rng(population), (
        np.random.default_rng(method)
    )


def _record(
    instance: Instance,
    method: str,
    config: str,
    run: int,
    seed: int,
    policy: Policy,
    evaluation: Evaluation,
    train_cost: float,
    evaluations: int,
    elapsed: float,
    genes: FloatArray | None,
) -> RunRecord:
    bound_s = bound_q = 0.0
    if genes is not None:
        grouped = np.clip(genes, 0.0, 1.0).reshape(-1, 3)
        bound_s = float(np.mean(grouped[:, 0] >= BOUND_TOLERANCE))
        bound_q = float(np.mean(grouped[:, 1] >= BOUND_TOLERANCE))
    return RunRecord(
        instance=instance.name,
        size_class=instance.size_class,
        structure=instance.structure,
        method=method,
        config=config,
        run=run,
        seed=seed,
        train_cost=train_cost,
        eval_cost=float(evaluation.total[0]),
        purchase=float(evaluation.purchase[0]),
        ordering=float(evaluation.ordering[0]),
        holding=float(evaluation.holding[0]),
        stockout=float(evaluation.stockout[0]),
        fill_rate=float(evaluation.fill_rate[0]),
        eval_std=float(evaluation.std[0]),
        evaluations=evaluations,
        elapsed_seconds=elapsed,
        suppliers_used=int(np.unique(policy.suppliers[0]).size),
        bound_s=bound_s,
        bound_q=bound_q,
        policy=policy.describe(0),
        genes=[] if genes is None else [round(float(value), 6) for value in genes],
    )


def execute_task(task: RunTask) -> tuple[RunRecord, FloatArray]:
    """Run one method and return its record and best-so-far training curve."""
    instance = _cached_instance(task.instance_path)
    evaluation_scenarios = _cached_scenarios(task.evaluation_path)
    scenario_seed, population_rng, method_rng = run_streams(task.run_seed)
    training = generate_scenarios(instance, task.train_scenarios, scenario_seed)
    shared = population_rng.random((task.shared_size, instance.dimensions))
    objective = PolicyObjective(instance, training, task.s_max, task.q_max)
    result: SearchResult
    if task.method == "AG":
        if not isinstance(task.settings, GASettings):
            raise ValueError("AG requer GASettings")
        result = run_ga(objective, task.budget, task.settings, method_rng, shared)
    elif task.method == "ED":
        if not isinstance(task.settings, DESettings):
            raise ValueError("ED requer DESettings")
        result = run_de(objective, task.budget, task.settings, method_rng, shared)
    elif task.method == "BA":
        result = run_random_search(objective, task.budget, method_rng)
    else:
        raise ValueError(f"metodo desconhecido: {task.method}")
    policy = objective.decode(result.best_individual)
    record = _record(
        instance,
        task.method,
        task.config,
        task.run,
        task.run_seed,
        policy,
        simulate(instance, policy, evaluation_scenarios),
        result.best_fitness,
        result.evaluations,
        result.elapsed_seconds,
        result.best_individual,
    )
    grid = np.arange(task.grid_step, task.budget + 1, task.grid_step)
    return record, result.best_at(grid)


def heuristic_record(instance: Instance, scenarios: Scenarios) -> RunRecord:
    policy = heuristic_policy(instance)
    evaluation = simulate(instance, policy, scenarios)
    return _record(
        instance, HEURISTIC, HEURISTIC, 0, 0, policy, evaluation,
        float("nan"), 1, 0.0, None,
    )


def _print_progress(message: str) -> None:
    print(message, flush=True)


def run_tasks(
    tasks: Sequence[RunTask],
    workers: int,
    label: str,
    progress: Callable[[str], None] = _print_progress,
) -> list[tuple[RunRecord, FloatArray]]:
    """Execute tasks in parallel (larger instances first) keeping the input order."""
    order = sorted(
        range(len(tasks)),
        key=lambda index: -_cached_instance(tasks[index].instance_path).dimensions
        * tasks[index].budget,
    )
    outputs: list[tuple[RunRecord, FloatArray] | None] = [None] * len(tasks)
    step = max(1, len(tasks) // 10)
    if workers <= 1:
        iterator: Iterable[tuple[RunRecord, FloatArray]] = map(
            execute_task, (tasks[index] for index in order)
        )
        executor = None
    else:
        # One BLAS thread per process: parallelism comes from independent runs.
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(variable, "1")
        executor = ProcessPoolExecutor(max_workers=workers)
        iterator = executor.map(execute_task, (tasks[index] for index in order), chunksize=1)
    try:
        for done, (index, output) in enumerate(zip(order, iterator), start=1):
            outputs[index] = output
            if done % step == 0 or done == len(tasks):
                progress(f"[{label}] {done}/{len(tasks)} execucoes concluidas")
    finally:
        if executor is not None:
            executor.shutdown()
    return [output for output in outputs if output is not None]


def holm_adjust(p_values: Sequence[float]) -> FloatArray:
    values = np.asarray(p_values, dtype=np.float64)
    adjusted = np.empty(len(values))
    running_max = 0.0
    for rank, index in enumerate(np.argsort(values, kind="stable")):
        running_max = max(running_max, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running_max
    return adjusted


def friedman_posthoc(means: FloatArray, names: Sequence[str]) -> dict[str, Any]:
    """Friedman test on a (problems x methods) cost matrix and Holm post-hoc vs control.

    The control is the method with the lowest average rank; z statistics follow
    Derrac et al. (2011): z = (R_i - R_c) / sqrt(k (k + 1) / (6 N)).
    """
    problems, methods = means.shape
    ranks = np.vstack([rankdata(row) for row in means])
    average = ranks.mean(axis=0)
    statistic, p_value = friedmanchisquare(*means.T)
    control = int(np.argmin(average))
    scale = np.sqrt(methods * (methods + 1) / (6.0 * problems))
    others = [index for index in range(methods) if index != control]
    z_values = [(average[index] - average[control]) / scale for index in others]
    p_values = [float(2.0 * norm.sf(abs(z))) for z in z_values]
    adjusted = holm_adjust(p_values)
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "average_ranks": {name: float(rank) for name, rank in zip(names, average)},
        "control": names[control],
        "comparisons": {
            names[index]: {"z": float(z), "p": p, "p_holm": float(p_holm)}
            for index, z, p, p_holm in zip(others, z_values, p_values, adjusted)
        },
    }


def paired_test(first: Sequence[float], second: Sequence[float]) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test and t interval for the mean of first - second."""
    differences = np.asarray(first) - np.asarray(second)
    if np.allclose(differences, 0.0):
        statistic, p_value = 0.0, 1.0
    else:
        test = wilcoxon(first, second, alternative="two-sided")
        statistic, p_value = float(test.statistic), float(test.pvalue)
    mean = float(np.mean(differences))
    margin = float(
        t.ppf(0.975, df=len(differences) - 1)
        * np.std(differences, ddof=1)
        / np.sqrt(len(differences))
    )
    return {
        "statistic": statistic,
        "p_value": p_value,
        "difference_mean": mean,
        "ci_low": mean - margin,
        "ci_high": mean + margin,
    }


def instance_tasks(
    instance_paths: Sequence[Path],
    evaluation_paths: Sequence[Path],
    methods: Sequence[tuple[str, Settings, str]],
    runs: int,
    seed_rng: np.random.Generator,
    budget: int,
    train_scenarios: int,
) -> list[RunTask]:
    """Paired tasks: all methods of (instance, run) share the run seed."""
    shared_size = max(
        [settings.population_size for _, settings, _ in methods if settings is not None]
        or [1]
    )
    tasks: list[RunTask] = []
    for instance_path, evaluation_path in zip(instance_paths, evaluation_paths):
        for run in range(1, runs + 1):
            run_seed = int(seed_rng.integers(2**31 - 1))
            tasks.extend(
                RunTask(
                    instance_path=str(instance_path),
                    evaluation_path=str(evaluation_path),
                    method=method,
                    settings=settings,
                    config=config,
                    run=run,
                    run_seed=run_seed,
                    budget=budget,
                    train_scenarios=train_scenarios,
                    shared_size=shared_size,
                )
                for method, settings, config in methods
            )
    return tasks


def settings_from_dict(method: str, payload: dict[str, Any]) -> GASettings | DESettings:
    return GASettings(**payload) if method == "AG" else DESettings(**payload)


def load_selected_settings(path: Path) -> tuple[GASettings, DESettings]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} nao encontrado; execute 'python -m pep309.tf calibracao' antes"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return (
        GASettings(**payload["AG"]["selected"]),
        DESettings(**payload["ED"]["selected"]),
    )


def write_records(path: Path, records: Iterable[RunRecord]) -> None:
    rows = [asdict(record) for record in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            row["genes"] = json.dumps(row["genes"])
            writer.writerow(row)


def read_records(path: Path) -> list[RunRecord]:
    numeric = {
        name: kind
        for name, kind in RunRecord.__annotations__.items()
        if kind in ("int", "float")
    }
    records = []
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            values: dict[str, Any] = dict(row)
            for name, kind in numeric.items():
                values[name] = int(row[name]) if kind == "int" else float(row[name])
            values["genes"] = json.loads(row["genes"])
            records.append(RunRecord(**values))
    return records


def write_curves(
    path: Path, outputs: Sequence[tuple[RunRecord, FloatArray]], grid_step: int
) -> None:
    length = max(len(curve) for _, curve in outputs)
    grid = [grid_step * (index + 1) for index in range(length)]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["instance", "size_class", "method", "run", *grid])
        for record, curve in outputs:
            writer.writerow(
                [record.instance, record.size_class, record.method, record.run]
                + [f"{value:.4f}" for value in curve]
            )


def analyze(records: Sequence[RunRecord], alpha: float = 0.05) -> dict[str, Any]:
    """Descriptive statistics, RPD to the best-known cost and hypothesis tests."""
    instances = list(dict.fromkeys(record.instance for record in records))
    methods = [*METHODS, HEURISTIC]
    by_key: dict[tuple[str, str], list[RunRecord]] = {}
    for record in records:
        by_key.setdefault((record.instance, record.method), []).append(record)
    for rows in by_key.values():
        rows.sort(key=lambda row: row.run)

    per_instance: dict[str, Any] = {}
    for instance in instances:
        best_known = min(
            row.eval_cost for method in methods for row in by_key[(instance, method)]
        )
        heuristic_cost = by_key[(instance, HEURISTIC)][0].eval_cost
        summary: dict[str, Any] = {}
        for method in methods:
            rows = by_key[(instance, method)]
            costs = np.asarray([row.eval_cost for row in rows])
            rpd = 100.0 * (costs - best_known) / best_known
            train = np.asarray([row.train_cost for row in rows])
            summary[method] = {
                "mean": float(costs.mean()),
                "std": float(costs.std(ddof=1)) if len(costs) > 1 else 0.0,
                "best": float(costs.min()),
                "worst": float(costs.max()),
                "rpd_mean": float(rpd.mean()),
                "rpd_std": float(rpd.std(ddof=1)) if len(rpd) > 1 else 0.0,
                "fill_rate": float(np.mean([row.fill_rate for row in rows])),
                "purchase": float(np.mean([row.purchase for row in rows])),
                "ordering": float(np.mean([row.ordering for row in rows])),
                "holding": float(np.mean([row.holding for row in rows])),
                "stockout": float(np.mean([row.stockout for row in rows])),
                "seconds": float(np.mean([row.elapsed_seconds for row in rows])),
                "suppliers_used": float(np.mean([row.suppliers_used for row in rows])),
                "bound_s": float(np.mean([row.bound_s for row in rows])),
                "bound_q": float(np.mean([row.bound_q for row in rows])),
                "train_bias_pct": (
                    float(np.mean(100.0 * (train - costs) / costs))
                    if method != HEURISTIC
                    else float("nan")
                ),
                "wins_vs_heuristic": float(np.mean(costs < heuristic_cost)),
                "best_policy": min(rows, key=lambda row: row.eval_cost).policy,
            }
        ga = [row.eval_cost for row in by_key[(instance, "AG")]]
        de = [row.eval_cost for row in by_key[(instance, "ED")]]
        sample = by_key[(instance, "AG")][0]
        per_instance[instance] = {
            "size_class": sample.size_class,
            "structure": sample.structure,
            "best_known": best_known,
            "methods": summary,
            "ga_vs_de": paired_test(ga, de),
        }

    adjusted = holm_adjust([per_instance[name]["ga_vs_de"]["p_value"] for name in instances])
    for name, p_holm in zip(instances, adjusted):
        test = per_instance[name]["ga_vs_de"]
        test["p_holm"] = float(p_holm)
        if p_holm >= alpha:
            test["winner"] = "empate"
        else:
            test["winner"] = "AG" if test["difference_mean"] < 0 else "ED"

    means = np.asarray(
        [[per_instance[name]["methods"][method]["mean"] for method in methods] for name in instances]
    )
    friedman = friedman_posthoc(means, methods)
    classes = list(dict.fromkeys(per_instance[name]["size_class"] for name in instances))
    by_class = {
        size_class: {
            method: {
                "rpd_mean": float(
                    np.mean(
                        [
                            per_instance[name]["methods"][method]["rpd_mean"]
                            for name in instances
                            if per_instance[name]["size_class"] == size_class
                        ]
                    )
                ),
                "seconds": float(
                    np.mean(
                        [
                            per_instance[name]["methods"][method]["seconds"]
                            for name in instances
                            if per_instance[name]["size_class"] == size_class
                        ]
                    )
                ),
            }
            for method in methods
        }
        for size_class in classes
    }
    wins = {
        outcome: sum(per_instance[name]["ga_vs_de"]["winner"] == outcome for name in instances)
        for outcome in ("AG", "ED", "empate")
    }
    return {
        "alpha": alpha,
        "instances": per_instance,
        "friedman": friedman,
        "by_class": by_class,
        "ga_vs_de_wins": wins,
    }


def _format_number(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def write_report(
    path: Path,
    analysis: dict[str, Any],
    parameters: dict[str, Any],
) -> None:
    lines = [
        "# Trabalho Final - resultados do experimento",
        "",
        HEADER,
        "",
        "## Parâmetros",
        "",
    ]
    lines += [f"- {key}: {value}" for key, value in parameters.items()]
    lines += [
        "",
        "## Custo de teste por instância (média ± desvio-padrão de 30 execuções)",
        "",
        "| Instância | C* | AG | ED | Busca aleatória | Heurística | Wilcoxon AG x ED (p Holm) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, data in analysis["instances"].items():
        cells = []
        for method in (*METHODS, HEURISTIC):
            stats = data["methods"][method]
            cells.append(
                _format_number(stats["mean"])
                if method == HEURISTIC
                else f"{_format_number(stats['mean'])} ± {_format_number(stats['std'])}"
            )
        test = data["ga_vs_de"]
        lines.append(
            f"| {name} | {_format_number(data['best_known'])} | "
            + " | ".join(cells)
            + f" | {test['p_holm']:.2e} ({test['winner']}) |"
        )
    lines += [
        "",
        "## RPD médio (%) e tempo médio por execução (s) por classe",
        "",
        "| Classe | " + " | ".join(METHOD_LABELS[m] for m in (*METHODS, HEURISTIC)) + " |",
        "|---|" + "---:|" * (len(METHODS) + 1),
    ]
    for size_class, data in analysis["by_class"].items():
        lines.append(
            f"| {size_class} | "
            + " | ".join(
                f"{data[m]['rpd_mean']:.2f} ({data[m]['seconds']:.1f} s)"
                for m in (*METHODS, HEURISTIC)
            )
            + " |"
        )
    friedman = analysis["friedman"]
    lines += [
        "",
        "## Friedman e post-hoc de Holm",
        "",
        f"- Estatística de Friedman: {friedman['statistic']:.3f}; p = {friedman['p_value']:.2e}",
        "- Postos médios: "
        + ", ".join(f"{METHOD_LABELS[m]} = {r:.2f}" for m, r in friedman["average_ranks"].items()),
        f"- Controle: {METHOD_LABELS[friedman['control']]}",
    ]
    for method, comparison in friedman["comparisons"].items():
        lines.append(
            f"- {METHOD_LABELS[method]}: z = {comparison['z']:.3f}, p = {comparison['p']:.2e}, "
            f"p Holm = {comparison['p_holm']:.2e}"
        )
    wins = analysis["ga_vs_de_wins"]
    lines += [
        "",
        f"Vitórias significativas por instância (Wilcoxon com Holm, alfa = {analysis['alpha']}): "
        f"AG = {wins['AG']}, ED = {wins['ED']}, empates = {wins['empate']}.",
        "",
        "## Diagnósticos (médias por instância)",
        "",
        "| Instância | Método | Atendimento | Compra | Pedido | Estocagem | Ruptura | "
        "Fornecedores usados | Viés treino-teste (%) | % execuções < heurística | "
        "Genes no limite s / Q |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, data in analysis["instances"].items():
        for method in (*METHODS, HEURISTIC):
            stats = data["methods"][method]
            bias = "-" if method == HEURISTIC else f"{stats['train_bias_pct']:.2f}"
            lines.append(
                f"| {name} | {METHOD_LABELS[method]} | {stats['fill_rate']:.3f} | "
                f"{_format_number(stats['purchase'])} | {_format_number(stats['ordering'])} | "
                f"{_format_number(stats['holding'])} | {_format_number(stats['stockout'])} | "
                f"{stats['suppliers_used']:.2f} | {bias} | "
                f"{100 * stats['wins_vs_heuristic']:.0f} | "
                f"{stats['bound_s']:.3f} / {stats['bound_q']:.3f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_final_experiment(
    instance_dir: Path,
    calibration_path: Path,
    output: Path,
    master_seed: int,
    runs: int,
    budget: int,
    train_scenarios: int,
    workers: int,
) -> dict[str, Any]:
    ga_settings, de_settings = load_selected_settings(calibration_path)
    instance_paths = sorted((instance_dir / "teste").glob("*.json"))
    if not instance_paths:
        raise ValueError(f"nenhuma instancia de teste em {instance_dir / 'teste'}")
    scenario_paths = [path.with_name(f"{path.stem}_cenarios.npz") for path in instance_paths]
    methods: list[tuple[str, Settings, str]] = [
        ("AG", ga_settings, ga_settings.label),
        ("ED", de_settings, de_settings.label),
        ("BA", None, "busca aleatoria"),
    ]
    tasks = instance_tasks(
        instance_paths,
        scenario_paths,
        methods,
        runs,
        np.random.default_rng([master_seed, 2]),
        budget,
        train_scenarios,
    )
    outputs = run_tasks(tasks, workers, "experimento")
    records = [record for record, _ in outputs]
    records += [
        heuristic_record(_cached_instance(str(path)), _cached_scenarios(str(scenarios)))
        for path, scenarios in zip(instance_paths, scenario_paths)
    ]
    output.mkdir(parents=True, exist_ok=True)
    write_records(output / "execucoes.csv", records)
    write_curves(output / "convergencia.csv", outputs, GRID_STEP)
    analysis = analyze(records)
    parameters = {
        "semente mestre": master_seed,
        "execuções por instância": runs,
        "orçamento de avaliações": budget,
        "cenários de treino por execução": train_scenarios,
        "cenários de teste por instância": _cached_scenarios(str(scenario_paths[0])).count,
        "s_max": S_MAX,
        "Q_max": Q_MAX,
        "AG": ga_settings.label,
        "ED": de_settings.label,
        "trabalhadores": workers,
    }
    payload = {
        "parameters": parameters,
        "settings": {"AG": asdict(ga_settings), "ED": asdict(de_settings)},
        "grid_step": GRID_STEP,
        **analysis,
    }
    (output / "resultados.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(output / "relatorio.md", analysis, parameters)
    return payload
