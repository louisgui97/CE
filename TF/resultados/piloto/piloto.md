# Trabalho Final - estudo piloto

Aluno: Louis Guilherme Marinho de Resende  
Matrícula: 2025.10204  
Repositório: https://github.com/louisgui97/CE

Configurações de referência: AG(pop=50, cx=blx, mut=1/n); ED(pop=50, DE/rand/1/bin, F=0.5, Cr=0.9). 5 execuções por caso nas instâncias de calibração; custos avaliados nos cenários de validação.

## Erro-padrão relativo da média (heurística, % do custo)

| Instância | CV | N=10 | N=25 | N=50 | N=100 | N=200 |
|---|---:|---:|---:|---:|---:|---:|
| cal_i03_j2_dif | 0.039 | 1.22 | 0.77 | 0.54 | 0.39 | 0.27 |
| cal_i10_j3_dif | 0.020 | 0.63 | 0.40 | 0.28 | 0.20 | 0.14 |
| cal_i30_j5_dif | 0.010 | 0.33 | 0.21 | 0.15 | 0.10 | 0.07 |

## Tamanho do conjunto de treino (AG, 10.000 avaliações)

| Instância | N treino | Custo validação (média ± dp) | Viés treino-validação (%) | Tempo (s) |
|---|---|---:|---:|---:|
| cal_i03_j2_dif | N=25 | 42,192 ± 21 | -0.41 | 4.8 |
| cal_i03_j2_dif | N=50 | 42,186 ± 29 | -0.23 | 7.1 |
| cal_i03_j2_dif | N=100 | 42,174 ± 14 | -0.17 | 9.3 |
| cal_i10_j3_dif | N=25 | 115,772 ± 1,159 | -0.34 | 7.5 |
| cal_i10_j3_dif | N=50 | 117,955 ± 3,101 | -0.15 | 12.0 |
| cal_i10_j3_dif | N=100 | 114,613 ± 139 | -0.01 | 21.0 |
| cal_i30_j5_dif | N=25 | 395,837 ± 7,661 | -0.34 | 16.4 |
| cal_i30_j5_dif | N=50 | 392,678 ± 9,313 | -0.11 | 29.9 |
| cal_i30_j5_dif | N=100 | 395,142 ± 16,834 | 0.09 | 90.4 |

## Orçamento: excesso do melhor custo de treino em relação a 30.000 avaliações (%)

| Instância | Método | 5.000 | 10.000 | 20.000 | 30.000 | Validação final |
|---|---|---:|---:|---:|---:|---:|
| cal_i03_j2_dif | AG | 0.03 | 0.01 | 0.01 | 0.00 | 42,186 |
| cal_i03_j2_dif | ED | 0.01 | 0.00 | 0.00 | 0.00 | 42,183 |
| cal_i10_j3_dif | AG | 1.70 | 0.62 | 0.43 | 0.00 | 116,724 |
| cal_i10_j3_dif | ED | 5.97 | 0.41 | 0.02 | 0.00 | 114,582 |
| cal_i30_j5_dif | AG | 18.89 | 5.96 | 1.62 | 0.00 | 368,579 |
| cal_i30_j5_dif | ED | 40.62 | 26.87 | 8.30 | 0.00 | 377,438 |

## Genes nos limites da decodificação

- Fração média de produtos com s no limite s_max: 0.0000 (máximo por execução 0.0000)
- Fração média de produtos com S - s no limite Q_max: 0.0000 (máximo por execução 0.0000)
