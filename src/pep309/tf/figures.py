from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from pep309.tf.experiment import HEURISTIC, METHOD_LABELS, METHODS, read_records

CLASS_LABELS = {
    "i03_j2": r"$|I|=3$, $|J|=2$",
    "i10_j3": r"$|I|=10$, $|J|=3$",
    "i30_j5": r"$|I|=30$, $|J|=5$",
}
COLORS = {"AG": "#1f77b4", "ED": "#d62728", "BA": "#7f7f7f", HEURISTIC: "#2ca02c"}
SHORT_LABELS = {"AG": "AG", "ED": "ED", "BA": "BA", HEURISTIC: "HEU"}


def _br(value: float, digits: int) -> str:
    text = f"{value:,.{digits}f}"
    return text.replace(",", "X").replace(".", "{,}").replace("X", ".")


def _p_value(value: float) -> str:
    if value < 1e-4:
        exponent = int(np.floor(np.log10(value)))
        return rf"${_br(value / 10**exponent, 1)} \times 10^{{{exponent}}}$"
    return _br(value, 4)


def _latex_instance(name: str) -> str:
    return name.replace("_", r"\_")


def results_table(results: dict[str, Any]) -> str:
    """Tabular with mean test cost (thousands), standard deviation and RPD per method."""
    lines = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{AG} & \multicolumn{2}{c}{ED} & BA & HEU \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}\cmidrule(l){8-8}",
        r"Instância & $C^*$ & Custo & RPD & Custo & RPD & RPD & RPD \\",
        r"\midrule",
    ]
    instances = results["instances"]
    rpd_columns: dict[str, list[float]] = {method: [] for method in (*METHODS, HEURISTIC)}
    for name, data in instances.items():
        methods = data["methods"]
        for method in rpd_columns:
            rpd_columns[method].append(methods[method]["rpd_mean"])
        best_rpd = min(methods[method]["rpd_mean"] for method in rpd_columns)

        def rpd(method: str) -> str:
            text = _br(methods[method]["rpd_mean"], 2)
            return rf"\textbf{{{text}}}" if methods[method]["rpd_mean"] == best_rpd else text

        def cost(method: str) -> str:
            return (
                f"{_br(methods[method]['mean'] / 1000, 2)} $\\pm$ "
                f"{_br(methods[method]['std'] / 1000, 2)}"
            )

        lines.append(
            f"{_latex_instance(name)} & {_br(data['best_known'] / 1000, 2)} & {cost('AG')} & "
            f"{rpd('AG')} & {cost('ED')} & {rpd('ED')} & {rpd('BA')} & {rpd(HEURISTIC)} \\\\"
        )
    seconds = {
        method: np.mean([data["methods"][method]["seconds"] for data in instances.values()])
        for method in METHODS
    }
    lines += [
        r"\midrule",
        "RPD médio & & & "
        + f"{_br(np.mean(rpd_columns['AG']), 2)} & & {_br(np.mean(rpd_columns['ED']), 2)} & "
        + f"{_br(np.mean(rpd_columns['BA']), 2)} & {_br(np.mean(rpd_columns[HEURISTIC]), 2)} \\\\",
        "Tempo médio (s) & & & "
        + f"{_br(seconds['AG'], 1)} & & {_br(seconds['ED'], 1)} & {_br(seconds['BA'], 1)} & -- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def statistics_table(results: dict[str, Any]) -> str:
    """Wilcoxon AG x ED per instance and Friedman post-hoc summary."""
    lines = [
        r"\begin{tabular}{@{}lrrl@{}}",
        r"\toprule",
        r"Instância & $\overline{\Delta}$ AG$-$ED (IC 95\%) & $p$ Holm & Resultado \\",
        r"\midrule",
    ]
    outcome = {"AG": "AG melhor", "ED": "ED melhor", "empate": "sem diferença"}
    for name, data in results["instances"].items():
        test = data["ga_vs_de"]
        lines.append(
            f"{_latex_instance(name)} & {_br(test['difference_mean'], 0)} "
            f"[{_br(test['ci_low'], 0)}; {_br(test['ci_high'], 0)}] & "
            f"{_p_value(test['p_holm'])} & {outcome[test['winner']]} \\\\"
        )
    friedman = results["friedman"]
    control = friedman["control"]
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\vspace{1ex}",
        "",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        rf"\multicolumn{{5}}{{@{{}}l}}{{Friedman: $\chi^2_F = {_br(friedman['statistic'], 2)}$, "
        rf"$p = $ {_p_value(friedman['p_value'])}; controle: {SHORT_LABELS[control]}}} \\",
        r"\midrule",
        r"Método & Posto médio & $z$ & $p$ & $p$ Holm \\",
        r"\midrule",
    ]
    for method, rank in sorted(friedman["average_ranks"].items(), key=lambda item: item[1]):
        if method == control:
            lines.append(f"{SHORT_LABELS[method]} & {_br(rank, 2)} & -- & -- & -- \\\\")
            continue
        comparison = friedman["comparisons"][method]
        lines.append(
            f"{SHORT_LABELS[method]} & {_br(rank, 2)} & {_br(comparison['z'], 2)} & "
            f"{_p_value(comparison['p'])} & {_p_value(comparison['p_holm'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _read_curves(path: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    with path.open(encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        grid = np.asarray([int(value) for value in header[4:]])
        rows = [
            {
                "instance": row[0],
                "size_class": row[1],
                "method": row[2],
                "run": int(row[3]),
                "curve": np.asarray([float(value) for value in row[4:]]),
            }
            for row in reader
        ]
    return grid, rows


def convergence_figure(curves_path: Path, output: Path) -> None:
    """Gap (%) of the best-so-far training cost to the best final value of the same run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid, rows = _read_curves(curves_path)
    runs: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    classes: dict[tuple[str, int], str] = {}
    for row in rows:
        runs.setdefault((row["instance"], row["run"]), {})[row["method"]] = row["curve"]
        classes[(row["instance"], row["run"])] = row["size_class"]
    gaps: dict[str, dict[str, list[np.ndarray]]] = {}
    for key, methods in runs.items():
        reference = min(curve[-1] for curve in methods.values())
        for method, curve in methods.items():
            gaps.setdefault(classes[key], {}).setdefault(method, []).append(
                100.0 * (curve - reference) / reference
            )

    size_classes = sorted(gaps)
    figure, axes = plt.subplots(1, len(size_classes), figsize=(6.5, 2.4), sharey=True)
    for axis, size_class in zip(np.atleast_1d(axes), size_classes):
        for method in METHODS:
            axis.plot(
                grid,
                np.mean(gaps[size_class][method], axis=0),
                label=SHORT_LABELS[method],
                color=COLORS[method],
                linewidth=1.2,
            )
        axis.set_yscale("symlog", linthresh=1.0)
        axis.set_title(CLASS_LABELS.get(size_class, size_class), fontsize=8)
        axis.set_xlabel("Avaliações", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.3, linewidth=0.5)
    np.atleast_1d(axes)[0].set_ylabel("Distância ao melhor final (%)", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def rpd_figure(results: dict[str, Any], records_path: Path, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = read_records(records_path)
    best_known = {name: data["best_known"] for name, data in results["instances"].items()}
    methods = [*METHODS, HEURISTIC]
    size_classes = sorted({record.size_class for record in records})
    figure, axes = plt.subplots(1, len(size_classes), figsize=(6.5, 2.4), sharey=True)
    for axis, size_class in zip(np.atleast_1d(axes), size_classes):
        data = [
            [
                100.0 * (record.eval_cost - best_known[record.instance]) / best_known[record.instance]
                for record in records
                if record.size_class == size_class and record.method == method
            ]
            for method in methods
        ]
        boxes = axis.boxplot(
            data,
            tick_labels=[SHORT_LABELS[method] for method in methods],
            patch_artist=True,
            widths=0.6,
            flierprops={"markersize": 2},
            medianprops={"color": "black", "linewidth": 0.8},
        )
        for patch, method in zip(boxes["boxes"], methods):
            patch.set_facecolor(COLORS[method])
            patch.set_alpha(0.6)
        axis.set_yscale("symlog", linthresh=1.0)
        axis.set_title(CLASS_LABELS.get(size_class, size_class), fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.3, linewidth=0.5, axis="y")
    np.atleast_1d(axes)[0].set_ylabel("RPD de teste (%)", fontsize=8)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def policy_table(statistics: dict[str, Any]) -> str:
    """Tabular with supplier choice and order consolidation of the best policies per class."""
    lines = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Classe & Método & $\overline{S-s}$ & Ped./per. & Prod./ped. & Fixo (\%) & "
        r"Atend. (\%) & Menor preço (\%) \\",
    ]
    for size_class, methods in statistics["classes"].items():
        lines.append(r"\midrule")
        label = CLASS_LABELS.get(size_class, size_class).split(",")[0]
        for position, method in enumerate((*METHODS, HEURISTIC)):
            stats = methods[method]
            first = rf"\multirow{{4}}{{*}}{{{label}}}" if position == 0 else ""
            lines.append(
                f"{first} & {SHORT_LABELS[method]} & {_br(stats['lot_size'], 1)} & "
                f"{_br(stats['supplier_orders_per_period'], 2)} & "
                f"{_br(stats['products_per_order'], 2)} & {_br(stats['ordering_share_pct'], 1)} & "
                f"{_br(stats['fill_rate_pct'], 1)} & {_br(stats['cheapest_price_share_pct'], 0)} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def build_article_assets(
    results_dir: Path, article_dir: Path, instances_dir: Path | None = None
) -> None:
    results = json.loads((results_dir / "resultados.json").read_text(encoding="utf-8"))
    tables = article_dir / "tabelas"
    figures = article_dir / "figuras"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (tables / "resultados.tex").write_text(results_table(results), encoding="utf-8")
    (tables / "estatistica.tex").write_text(statistics_table(results), encoding="utf-8")
    if instances_dir is not None:
        from pep309.tf.policies import run_policy_analysis

        statistics = run_policy_analysis(results_dir, instances_dir)
        (tables / "politicas.tex").write_text(policy_table(statistics), encoding="utf-8")
    convergence_figure(results_dir / "convergencia.csv", figures / "convergencia.pdf")
    rpd_figure(results, results_dir / "execucoes.csv", figures / "rpd.pdf")
    print(f"tabelas em {tables} e figuras em {figures}")
