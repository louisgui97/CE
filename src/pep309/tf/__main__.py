from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from pep309.tf.experiment import DEFAULT_BUDGET, DEFAULT_TRAIN_SCENARIOS, run_final_experiment
from pep309.tf.instances import (
    build_instance_sets,
    generate_scenarios,
    save_instance,
    save_scenarios,
)

TEST_SCENARIOS = 1_000
VALIDATION_SCENARIOS = 500


def generate_instance_files(
    directory: Path, master_seed: int, test_scenarios: int, validation_scenarios: int
) -> None:
    calibration, test = build_instance_sets(master_seed)
    seed_rng = np.random.default_rng([master_seed, 1])
    for folder, instances, count, suffix in (
        ("calibracao", calibration, validation_scenarios, "validacao"),
        ("teste", test, test_scenarios, "cenarios"),
    ):
        for instance in instances:
            seed = int(seed_rng.integers(2**31 - 1))
            save_instance(instance, directory / folder / f"{instance.name}.json")
            save_scenarios(
                generate_scenarios(instance, count, seed),
                directory / folder / f"{instance.name}_{suffix}.npz",
                seed,
            )
    print(
        f"{len(calibration)} instancias de calibracao e {len(test)} de teste salvas em {directory}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m pep309.tf",
        description="Trabalho Final: politicas (s,S) com fornecedores otimizadas por AG e ED.",
    )
    parser.add_argument("--seed", type=int, default=309, help="semente mestre")
    parser.add_argument(
        "--instances", type=Path, default=Path("TF") / "instancias", help="diretorio de instancias"
    )
    parser.add_argument(
        "--results", type=Path, default=Path("TF") / "resultados", help="diretorio de resultados"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 2),
        help="processos paralelos",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    instances = commands.add_parser("instancias", help="gera instancias e cenarios fixos")
    instances.add_argument("--test-scenarios", type=int, default=TEST_SCENARIOS)
    instances.add_argument("--validation-scenarios", type=int, default=VALIDATION_SCENARIOS)

    pilot = commands.add_parser("piloto", help="estudo piloto (N treino, orcamento, limites)")
    pilot.add_argument("--runs", type=int, default=5)

    for name, runs, help_text in (
        ("calibracao", 10, "calibracao fatorial do AG e da ED"),
        ("experimento", 30, "experimento final nas instancias de teste"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--runs", type=int, default=runs)
        command.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
        command.add_argument("--train-scenarios", type=int, default=DEFAULT_TRAIN_SCENARIOS)

    figures = commands.add_parser("figuras", help="gera figuras e tabelas do artigo")
    figures.add_argument("--article", type=Path, default=Path("TF") / "artigo")

    args = parser.parse_args()
    if getattr(args, "runs", 2) < 2:
        parser.error("--runs deve ser pelo menos 2")

    if args.command == "instancias":
        generate_instance_files(
            args.instances, args.seed, args.test_scenarios, args.validation_scenarios
        )
    elif args.command == "piloto":
        from pep309.tf.tuning import run_pilot

        run_pilot(args.instances, args.results / "piloto", args.seed, args.runs, args.workers)
    elif args.command == "calibracao":
        from pep309.tf.tuning import run_calibration

        run_calibration(
            args.instances,
            args.results / "calibracao",
            args.seed,
            args.runs,
            args.budget,
            args.train_scenarios,
            args.workers,
        )
    elif args.command == "experimento":
        run_final_experiment(
            args.instances,
            args.results / "calibracao" / "calibracao.json",
            args.results,
            args.seed,
            args.runs,
            args.budget,
            args.train_scenarios,
            args.workers,
        )
    elif args.command == "figuras":
        from pep309.tf.figures import build_article_assets

        build_article_assets(args.results, args.article, args.instances)
    print(f"comando '{args.command}' concluido")


if __name__ == "__main__":
    main()
