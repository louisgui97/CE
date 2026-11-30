from __future__ import annotations

import argparse
import csv
import html
import json
import math
import secrets
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t, ttest_rel

from pep309.ap3.algorithms import AP3_CASES, AP3Config, AP3Result, run_algorithm


@dataclass(frozen=True)
class RunRecord:
    case: str
    family: str
    variant: str
    run: int
    seed: int
    best_fitness: float
    worst_fitness: float
    best_individual: list[float]
    worst_individual: list[float]
    elapsed_seconds: float


@dataclass(frozen=True)
class PreviousReference:
    assignment: str
    path: Path
    best_case: str
    seeds: list[int]
    scores: list[float]


def load_best_reference(path: Path, assignment: str, runs: int) -> PreviousReference:
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"arquivo de resultados sem lista 'records': {path}")

    grouped: dict[str, dict[int, dict[str, Any]]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        case = record.get("case")
        run = record.get("run")
        if isinstance(case, str) and isinstance(run, int):
            grouped.setdefault(case, {})[run] = record

    expected_runs = set(range(1, runs + 1))
    valid_groups = {
        case: by_run
        for case, by_run in grouped.items()
        if set(by_run) == expected_runs
    }
    if not valid_groups:
        raise ValueError(
            f"esperados {runs} execucoes completas por caso em {path}"
        )
    best_case, best_records = min(
        valid_groups.items(),
        key=lambda item: np.mean(
            [float(item[1][index]["best_fitness"]) for index in range(1, runs + 1)]
        ),
    )
    ordered = [best_records[index] for index in range(1, runs + 1)]
    try:
        seeds = [int(record["seed"]) for record in ordered]
        scores = [float(record["best_fitness"]) for record in ordered]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"registros invalidos para comparacao em {path}") from error
    if not np.all(np.isfinite(scores)):
        raise ValueError(f"fitness nao finito nos resultados de {path}")
    return PreviousReference(
        assignment=assignment,
        path=path,
        best_case=best_case,
        seeds=seeds,
        scores=scores,
    )


def run_experiment(
    seeds: list[int],
    master_seed: int,
    config: AP3Config = AP3Config(),
) -> list[RunRecord]:
    if len(seeds) < 2:
        raise ValueError("sao necessarias pelo menos duas execucoes pareadas")
    rng = np.random.default_rng(master_seed)
    records: list[RunRecord] = []
    for run_index, seed in enumerate(seeds, start=1):
        results: dict[str, AP3Result] = {}
        for case_index in rng.permutation(len(AP3_CASES)):
            case = AP3_CASES[int(case_index)]
            results[case.name] = run_algorithm(case, seed, config)
        for case in AP3_CASES:
            result = results[case.name]
            records.append(
                RunRecord(
                    case=case.name,
                    family=case.family,
                    variant=case.variant,
                    run=run_index,
                    seed=seed,
                    best_fitness=result.best_fitness,
                    worst_fitness=result.worst_fitness,
                    best_individual=result.best_individual.tolist(),
                    worst_individual=result.worst_individual.tolist(),
                    elapsed_seconds=result.elapsed_seconds,
                )
            )
    return records


def _holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running_max = 0.0
    for rank, index in enumerate(order):
        corrected = min(1.0, (len(p_values) - rank) * p_values[int(index)])
        running_max = max(running_max, corrected)
        adjusted[int(index)] = running_max
    return adjusted.tolist()


def _case_scores(records: list[RunRecord], case_name: str) -> list[float]:
    ordered = sorted(
        (record for record in records if record.case == case_name),
        key=lambda record: record.run,
    )
    return [record.best_fitness for record in ordered]


def _summary(records: list[RunRecord]) -> dict[str, dict[str, float | RunRecord]]:
    result: dict[str, dict[str, float | RunRecord]] = {}
    for case in AP3_CASES:
        rows = [record for record in records if record.case == case.name]
        scores = np.asarray([row.best_fitness for row in rows], dtype=np.float64)
        result[case.name] = {
            "best": min(rows, key=lambda row: row.best_fitness),
            "worst": max(rows, key=lambda row: row.best_fitness),
            "worst_population": max(rows, key=lambda row: row.worst_fitness),
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores, ddof=1)),
            "average_seconds": float(
                np.mean([row.elapsed_seconds for row in rows])
            ),
        }
    return result


def _write_fitness_plot(path: Path, records: list[RunRecord]) -> None:
    labels = [
        f"{case.family} — {case.name} ({case.variant})" for case in AP3_CASES
    ]
    run_count = len({record.run for record in records})
    scores = {
        case.name: _case_scores(records, case.name) for case in AP3_CASES
    }
    max_fitness = max(max(values) for values in scores.values())
    axis_max = max(1.0, math.ceil(max_fitness / 500.0) * 500.0)

    width = 780
    height = 500
    left = 300.0
    right = 520.0
    top = 86.0
    row_height = 37.0
    bottom = top + row_height * len(AP3_CASES)
    plot_width = right - left

    def x_position(value: float) -> float:
        return left + (value / axis_max) * plot_width

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Extremos do melhor fitness por caso — AP3</title>',
        '<desc id="desc">Mínimo, média e máximo do melhor fitness final em '
        f'{run_count} execuções pareadas por caso. Menor fitness é melhor.</desc>',
        "<style>",
        "text { font-family: Arial, sans-serif; fill: #24292f; }",
        ".grid { stroke: #d8dee4; stroke-width: 1; }",
        ".range { stroke: #57606a; stroke-width: 5; stroke-linecap: round; }",
        ".best { fill: #1a7f37; }",
        ".worst { fill: #cf222e; }",
        ".mean { fill: #0969da; stroke: #ffffff; stroke-width: 1.5; }",
        ".label { font-size: 11px; }",
        ".value { font-size: 10px; fill: #57606a; }",
        ".tick { font-size: 10px; fill: #57606a; }",
        "</style>",
        '<text x="15" y="24" font-size="16" font-weight="700">'
        f"AP3 — extremos do melhor fitness ({run_count} execuções)</text>",
        '<text x="15" y="44" font-size="11" fill="#57606a">'
        "Pontos: mínimo, média e máximo do melhor fitness por execução; "
        "menor é melhor.</text>",
        '<text x="530" y="68" class="tick" font-weight="700">'
        "Mínimo / média / máximo</text>",
    ]

    tick_count = 5
    for tick in range(tick_count + 1):
        value = axis_max * tick / tick_count
        x = x_position(value)
        elements.append(
            f'<line class="grid" x1="{x:.2f}" y1="{top - 10:.2f}" '
            f'x2="{x:.2f}" y2="{bottom:.2f}"/>'
        )
        elements.append(
            f'<text class="tick" x="{x:.2f}" y="{bottom + 15:.2f}" '
            f'text-anchor="middle">{value:g}</text>'
        )

    for index, (case, label) in enumerate(zip(AP3_CASES, labels)):
        values = np.asarray(scores[case.name], dtype=np.float64)
        best = float(np.min(values))
        mean = float(np.mean(values))
        worst = float(np.max(values))
        y = top + index * row_height + row_height / 2.0
        escaped_label = html.escape(label)
        elements.append(
            f'<text class="label" x="12" y="{y + 4:.2f}">{escaped_label}</text>'
        )
        elements.append(
            f'<line class="range" x1="{x_position(best):.2f}" y1="{y:.2f}" '
            f'x2="{x_position(worst):.2f}" y2="{y:.2f}"/>'
        )
        elements.append(
            f'<circle class="best" cx="{x_position(best):.2f}" '
            f'cy="{y:.2f}" r="6"/>'
        )
        elements.append(
            f'<circle class="worst" cx="{x_position(worst):.2f}" '
            f'cy="{y:.2f}" r="6"/>'
        )
        diamond_x = x_position(mean)
        elements.append(
            f'<path class="mean" d="M {diamond_x:.2f} {y - 7:.2f} '
            f'L {diamond_x + 7:.2f} {y:.2f} L {diamond_x:.2f} {y + 7:.2f} '
            f'L {diamond_x - 7:.2f} {y:.2f} Z"/>'
        )
        elements.append(
            f'<text class="value" x="530" y="{y + 4:.2f}">'
            f"{best:.1f} / {mean:.1f} / {worst:.1f}</text>"
        )

    elements.extend(
        [
            f'<line x1="{left:.2f}" y1="{bottom:.2f}" '
            f'x2="{right:.2f}" y2="{bottom:.2f}" stroke="#57606a"/>',
            f'<circle class="best" cx="145" cy="454" r="5"/>',
            '<text class="tick" x="156" y="458">Melhor (mínimo)</text>',
            '<path class="mean" d="M 345 449 L 350 454 L 345 459 L 340 454 Z"/>',
            '<text class="tick" x="356" y="458">Média</text>',
            '<circle class="worst" cx="425" cy="454" r="5"/>',
            '<text class="tick" x="436" y="458">Pior melhor-fitness (máximo)</text>',
            '<text class="tick" x="410" y="485" text-anchor="middle">'
            "Melhor fitness final</text>",
            "</svg>",
        ]
    )
    path.write_text("\n".join(elements), encoding="utf-8")


def _paired_comparison(
    ap3_scores: list[float], reference_scores: list[float]
) -> dict[str, float]:
    test = ttest_rel(ap3_scores, reference_scores, alternative="two-sided")
    differences = np.asarray(ap3_scores) - np.asarray(reference_scores)
    difference_mean = float(np.mean(differences))
    standard_error = float(np.std(differences, ddof=1) / np.sqrt(len(differences)))
    margin = float(t.ppf(0.975, df=len(differences) - 1) * standard_error)
    return {
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "difference_mean": difference_mean,
        "ci_low": difference_mean - margin,
        "ci_high": difference_mean + margin,
    }


def _write_csv(path: Path, records: list[RunRecord]) -> None:
    fields = [
        "case",
        "family",
        "variant",
        "run",
        "seed",
        "best_fitness",
        "worst_fitness",
        "best_individual",
        "worst_individual",
        "elapsed_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = asdict(record)
            row["best_individual"] = json.dumps(row["best_individual"])
            row["worst_individual"] = json.dumps(row["worst_individual"])
            writer.writerow(row)


def _format_vector(values: list[float]) -> str:
    return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"


def _write_report(
    path: Path,
    records: list[RunRecord],
    config: AP3Config,
    references: list[PreviousReference],
    master_seed: int,
) -> dict[str, Any]:
    summary = _summary(records)
    best_case = min(
        AP3_CASES, key=lambda case: float(summary[case.name]["mean"])
    )
    best_record = min(
        (record for record in records if record.case == best_case.name),
        key=lambda record: record.best_fitness,
    )
    run_count = len({record.run for record in records})
    alpha = 0.05

    family_tests: list[dict[str, float | str]] = []
    for family in dict.fromkeys(case.family for case in AP3_CASES):
        cases = [case for case in AP3_CASES if case.family == family]
        first_scores = _case_scores(records, cases[0].name)
        second_scores = _case_scores(records, cases[1].name)
        result = _paired_comparison(first_scores, second_scores)
        family_tests.append(
            {
                "family": family,
                "case_1": cases[0].name,
                "case_2": cases[1].name,
                **result,
            }
        )
    family_adjusted = _holm_adjust(
        [float(item["p_value"]) for item in family_tests]
    )
    for item, adjusted in zip(family_tests, family_adjusted):
        item["p_holm"] = adjusted

    candidate_comparisons: list[dict[str, float | str]] = []
    for case in AP3_CASES:
        scores = _case_scores(records, case.name)
        for reference in references:
            result = _paired_comparison(scores, reference.scores)
            candidate_comparisons.append(
                {
                    "case": case.name,
                    "reference": reference.assignment,
                    **result,
                }
            )
    comparison_adjusted = _holm_adjust(
        [float(item["p_value"]) for item in candidate_comparisons]
    )
    for item, adjusted in zip(candidate_comparisons, comparison_adjusted):
        item["p_holm"] = adjusted
    selected_comparisons = [
        item
        for item in candidate_comparisons
        if item["case"] == best_case.name
    ]
    degrees_freedom = len({record.run for record in records}) - 1
    best_reference_values = [
        (reference, min(reference.scores)) for reference in references
    ]

    lines = [
        "# Relatório – Atividade Prática 3: Meta-heurísticas",
        "",
        "**Aluno:** Louis Guilherme Marinho de Resende  ",
        "**Matrícula:** 2025.10204",
        "**Repositório:** [louisgui97/CE](https://github.com/louisgui97/CE)",
        "",
        "## Objetivo e parâmetros comuns",
        "",
        "Foram implementadas quatro famílias de meta-heurísticas para minimizar "
        "a função de Rastrigin com representação real e inicialização aleatória. "
        "Cada família tem dois casos de teste; todos usam o mesmo tamanho de "
        "população e orçamento de gerações.",
        "",
        "| Parâmetro | Valor |",
        "|---|---:|",
        f"| População (Np) | {config.population_size} |",
        f"| Dimensões (n) | {config.dimensions} |",
        f"| Gerações máximas | {config.generations} |",
        f"| Intervalo | [{config.lower_bound}, {config.upper_bound}] |",
        f"| Execuções por caso | {len({record.run for record in records})} |",
        f"| Semente para ordem aleatória | {master_seed} |",
        "",
        "### Justificativa dos parâmetros",
        "",
        "As escolhas são heurísticas para este experimento; não foi realizada "
        "uma busca sistemática de hiperparâmetros. Np=100 fornece uma população "
        "com tamanho manejável para 100 dimensões, e as 300 gerações seguem o "
        "enunciado. O intervalo [-5,12; 5,12] foi interpretado como "
        "[-5.12, 5.12], conforme a função de Rastrigin e as atividades anteriores.",
        "",
        "Na ES, μ=λ=Np mantém o orçamento de descendentes igual à população; "
        "os dois casos isolam a diferença entre seleção com e sem retenção dos "
        "pais. A mutação gaussiana começa com desvio-padrão de 10% da amplitude "
        "e adapta esses desvios por regra log-normal.",
        "",
        "No ACOR, q=0.1 concentra mais a seleção nos melhores ranks que q=0.5; "
        "ξ=0.85 escala a dispersão das amostras e o piso de 0.5% da amplitude "
        "evita distribuição degenerada. No algoritmo clonal, αmax de 0.1 e 0.3 "
        "compara duas intensidades de hipermutação; 20% das soluções são "
        "selecionadas para clonagem e 10% da população é renovada por imigrantes. "
        "No PSO, comparam-se inércia linear decrescente de 0.9 a 0.4 e inércia "
        "constante 0.7; c1=c2=2.05 e o limite de velocidade são mantidos iguais.",
        "",
        "## Métodos e casos de teste",
        "",
        "| Família | Caso | Configuração distintiva |",
        "|---|---|---|",
    ]
    for case in AP3_CASES:
        lines.append(
            f"| {case.family} | {case.name} | {case.variant} |"
        )
    lines.extend(
        [
            "",
            "- **ES:** evolução de estratégias (μ+λ) com seleção entre pais e "
            "descendentes; (μ,λ) seleciona somente descendentes. μ = λ = Np. "
            "Ambos usam mutação gaussiana e auto-adaptação log-normal dos desvios "
            "padrão, inicializados em 10% do intervalo.",
            "- **Colônia de Formigas:** ACOR para domínio contínuo, com arquivo de "
            "Np soluções, Np amostras por geração, ξ = 0,85 e desvio mínimo de "
            "0,5% do intervalo; q controla os pesos por ranking do arquivo.",
            "- **Clonal:** seleção dos 20% melhores, clonagem inversamente "
            "proporcional à posição no ranking (Np clones por geração), "
            "hipermutação gaussiana adaptativa e substituição de 10% da população "
            "por indivíduos aleatórios.",
            "- **PSO:** topologia global, c1 = c2 = 2,05, velocidade limitada a "
            "20% da amplitude por coordenada e velocidade inicial em ±10% da "
            "amplitude; os casos comparam inércia decrescente e constante.",
            "",
            "A ordem dos oito casos foi aleatorizada em cada repetição. As "
            "sementes de cada execução são compartilhadas entre os métodos e "
            "pareadas com as execuções correspondentes das AP1 e AP2. Isso também "
            "faz com que a população inicial aleatória seja a mesma para cada "
            "método dentro de um par.",
            "",
            "## Resultados dos oito casos",
            "",
            "As estatísticas usam o melhor fitness final de cada execução; o "
            "desvio-padrão é amostral.",
            "",
            "| Família | Caso | Melhor fitness | Pior melhor-fitness | Pior fitness da população/arquivo final | Média | Desvio-padrão | Tempo médio (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case in AP3_CASES:
        values = summary[case.name]
        best = values["best"]
        worst = values["worst"]
        worst_population = values["worst_population"]
        assert (
            isinstance(best, RunRecord)
            and isinstance(worst, RunRecord)
            and isinstance(worst_population, RunRecord)
        )
        lines.append(
            f"| {case.family} | {case.name} | {best.best_fitness:.8g} | "
            f"{worst.best_fitness:.8g} | {worst_population.worst_fitness:.8g} | "
            f"{values['mean']:.8g} | "
            f"{values['std']:.8g} | {values['average_seconds']:.4f} |"
        )
    lines.extend(
        [
            "",
            "### Extremos do melhor fitness por execução",
            "",
            "O gráfico apresenta o mínimo, a média e o máximo dos melhores "
            f"fitness finais nas {run_count} execuções de cada caso. Menor fitness é "
            "melhor; o máximo nesta figura é o pior resultado entre os melhores "
            "indivíduos por execução, não o pior indivíduo de uma população.",
            "",
            "![Mínimo, média e máximo do melhor fitness nos oito casos da AP3](extremos-fitness.svg)",
            "",
            "### Indivíduos extremos observados",
            "",
            "Para cada caso, são apresentados o melhor indivíduo encontrado em "
            "qualquer execução, o pior entre os melhores indivíduos das "
            "execuções e o pior indivíduo do conjunto final observado. Para "
            "PSO, esse conjunto é o arquivo das melhores posições pessoais "
            "(pbest) das partículas, não suas posições atuais. Assim, "
            "o pior melhor-fitness não deve ser confundido com o pior indivíduo "
            "final da população ou arquivo.",
            "",
        ]
    )
    for case in AP3_CASES:
        values = summary[case.name]
        best = values["best"]
        worst = values["worst"]
        worst_population = values["worst_population"]
        assert (
            isinstance(best, RunRecord)
            and isinstance(worst, RunRecord)
            and isinstance(worst_population, RunRecord)
        )
        lines.extend(
            [
                f"**{case.name} — melhor indivíduo (execução {best.run}, "
                f"f={best.best_fitness:.8g}):**",
                "",
                f"`{_format_vector(best.best_individual)}`",
                "",
                f"**{case.name} — pior melhor-indivíduo (execução {worst.run}, "
                f"f={worst.best_fitness:.8g}):**",
                "",
                f"`{_format_vector(worst.best_individual)}`",
                "",
                f"**{case.name} — pior indivíduo do conjunto final "
                f"(execução {worst_population.run}, "
                f"f={worst_population.worst_fitness:.8g}):**",
                "",
                f"`{_format_vector(worst_population.worst_individual)}`",
                "",
            ]
        )

    lines.extend(
        [
            "",
            "## Testes t pareados entre os casos da mesma família",
            "",
            "Para cada família, H0: C1 = C2; H1: C1 != C2. Os quatro p-values "
            "foram corrigidos pelo método de Holm; α = 0,05.",
            "",
            f"| Família | Comparação | t({degrees_freedom}) | "
            "p-value | p ajustado (Holm) | Decisão (α=0,05) |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for item in family_tests:
        decision = (
            "Rejeita H0"
            if float(item["p_holm"]) < alpha
            else "Não rejeita H0"
        )
        lines.append(
            f"| {item['family']} | {item['case_1']} − {item['case_2']} | "
            f"{float(item['statistic']):.6g} | {float(item['p_value']):.6g} | "
            f"{float(item['p_holm']):.6g} | {decision} |"
        )
    lines.extend(
        [
            "",
            "## Melhor configuração da AP3",
            "",
            f"A configuração selecionada pela menor média entre os oito casos foi "
            f"**{best_case.name} ({best_case.family}: {best_case.variant})**. "
            f"Seu melhor indivíduo teve fitness {best_record.best_fitness:.8g} "
            f"(execução {best_record.run}). "
            f"A média foi {float(summary[best_case.name]['mean']):.8g}, o "
            f"desvio-padrão {float(summary[best_case.name]['std']):.8g} e o "
            f"tempo médio {float(summary[best_case.name]['average_seconds']):.4f} s.",
            "",
            "## Comparação com as atividades anteriores",
            "",
            "Para cada atividade anterior, a referência é o caso com a menor "
            "média entre suas configurações. O teste pareado compara os "
            f"{run_count} "
            f"fitness finais da configuração selecionada na AP3 com os mesmos "
            f"{run_count} valores da "
            "referência, pareados pela semente; H0: médias iguais; H1: médias "
            "diferentes. Como a vencedora da AP3 foi escolhida entre oito casos, "
            "os p-values ajustados usam Holm sobre todas as 16 comparações "
            "possíveis (oito casos × duas referências), não apenas as duas "
            "comparações exibidas.",
            "",
            f"Como comparação descritiva dos melhores indivíduos de uma única "
            f"execução, o melhor valor da AP3 ({best_record.best_fitness:.8g}) "
            + "; ".join(
                f"versus o melhor valor de {reference.assignment} "
                f"({best_value:.8g})"
                for reference, best_value in best_reference_values
            )
            + ". A conclusão estatística abaixo usa todas as execuções "
            "pareadas, não apenas esses extremos.",
            "",
            f"| Comparação | Média AP3 | Média referência | t({degrees_freedom}) | "
            "p-value | p ajustado (Holm, 16 testes) | Diferença média | "
            "IC 95% da diferença |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for reference, comparison in zip(references, selected_comparisons):
        lines.append(
            f"| {best_case.name} vs. {reference.assignment} "
            f"({reference.best_case}) | "
            f"{float(summary[best_case.name]['mean']):.8g} | "
            f"{np.mean(reference.scores):.8g} | "
            f"{float(comparison['statistic']):.6g} | "
            f"{float(comparison['p_value']):.6g} | "
            f"{float(comparison['p_holm']):.6g} | "
            f"{float(comparison['difference_mean']):.8g} | "
            f"[{float(comparison['ci_low']):.6g}, "
            f"{float(comparison['ci_high']):.6g}] |"
        )
    lines.extend(
        [
            "",
            "A correção "
            "de Holm controla o erro familiar dos testes reportados e considera "
            "a escolha da melhor entre as configurações avaliadas.",
            "",
            "## Discussão e conclusão",
            "",
            f"A melhor configuração observada foi {best_case.name} "
            f"({best_case.family}). O resultado do teste pareado da AP3 contra "
            "as referências é interpretado pelo p-value ajustado: "
            + "; ".join(
                f"versus {reference.assignment}, "
                + (
                    "rejeita-se H0"
                    if float(comparison["p_holm"]) < alpha
                    else "não se rejeita H0"
                )
                + f" (p ajustado = {float(comparison['p_holm']):.6g})"
                for reference, comparison in zip(
                    references, selected_comparisons
                )
            )
            + f", com α = {alpha}. Não rejeitar H0 não demonstra equivalência "
            "entre os métodos.",
            "",
            "Os resultados dependem dos parâmetros e operadores escolhidos; "
            f"cada família foi avaliada com duas configurações e {run_count} "
            "sementes. "
            "A comparação entre famílias também não isola o efeito de um "
            "parâmetro, pois as representações e mecanismos de busca diferem.",
            "",
            "### Desafios de implementação",
            "",
            "Foi necessário adaptar os quatro métodos ao domínio contínuo e "
            "preservar os limites de Rastrigin. ES adapta o tamanho de passo; "
            "ACOR estima distribuições a partir do arquivo; o algoritmo clonal "
            "modula hipermutação e repõe diversidade; PSO limita velocidade e "
            "posição. A mesma semente por repetição permite comparar soluções "
            "sob condições iniciais alinhadas.",
            "",
            "## Reprodutibilidade",
            "",
            f"Referências lidas de `{references[0].path}` e "
            f"`{references[1].path}`. `execucoes.csv` e `resultados.json` "
            "registram os resultados e configurações completos.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "family_tests": family_tests,
        "candidate_comparisons": candidate_comparisons,
        "selected_case": best_case.name,
        "selected_reference_comparisons": selected_comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa ES, ACO, algoritmo clonal e PSO para a AP3."
    )
    parser.add_argument("--runs", type=int, default=30, help="execuções pareadas")
    parser.add_argument("--seed", type=int, help="semente para a ordem de execução")
    parser.add_argument(
        "--ap1-results",
        type=Path,
        default=Path("AP1") / "resultados" / "resultados.json",
        help="resultados da AP1",
    )
    parser.add_argument(
        "--ap2-results",
        type=Path,
        default=Path("AP2") / "resultados" / "resultados.json",
        help="resultados da AP2",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("AP3") / "resultados",
        help="diretório de saída",
    )
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs deve ser pelo menos 2")

    references = [
        load_best_reference(args.ap1_results, "AP1", args.runs),
        load_best_reference(args.ap2_results, "AP2", args.runs),
    ]
    if references[0].seeds != references[1].seeds:
        raise ValueError(
            "as sementes da AP1 e AP2 diferem; nao e possivel manter os pares "
            "alinhados nas comparacoes da AP3"
        )

    master_seed = secrets.randbits(64) if args.seed is None else args.seed
    records = run_experiment(references[0].seeds, master_seed)
    args.output.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output / "execucoes.csv", records)
    _write_fitness_plot(args.output / "extremos-fitness.svg", records)
    comparisons = _write_report(
        args.output / "relatorio.md",
        records,
        AP3Config(),
        references,
        master_seed,
    )
    payload = {
        "master_seed": master_seed,
        "config": asdict(AP3Config()),
        "cases": [asdict(case) for case in AP3_CASES],
        "references": [
            {
                "assignment": reference.assignment,
                "path": str(reference.path),
                "best_case": reference.best_case,
                "seeds": reference.seeds,
                "scores": reference.scores,
            }
            for reference in references
        ],
        "comparisons": comparisons,
        "records": [asdict(record) for record in records],
    }
    (args.output / "resultados.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Experimento concluído. Relatório: {args.output / 'relatorio.md'}")


if __name__ == "__main__":
    main()
