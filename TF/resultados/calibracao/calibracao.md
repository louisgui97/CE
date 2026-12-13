# Trabalho Final - calibração

Aluno: Louis Guilherme Marinho de Resende  
Matrícula: 2025.10204  
Repositório: https://github.com/louisgui97/CE

Fatorial completo, 10 execuções por configuração e instância de calibração, orçamento de 10000 avaliações, 50 cenários de treino e 500 cenários de validação. Critério: menor posto médio do custo médio de validação (desempate pelo RPD médio).

## AG - selecionada: AG(pop=30, cx=blx, mut=1/n)

| Configuração | cal_i03_j2_dif | cal_i10_j3_dif | cal_i30_j5_dif | Posto médio | RPD médio (%) | Tempo (s) |
|---|---:|---:|---:|---:|---:|---:|
| AG(pop=30, cx=blx, mut=1/n) | 42,189 | 116,172 | 396,425 | 2.33 | 0.01 | 18.1 |
| AG(pop=50, cx=blx, mut=1/n) | 42,171 | 118,172 | 402,284 | 2.67 | 1.07 | 18.1 |
| AG(pop=30, cx=blx, mut=3/n) | 42,182 | 118,616 | 398,789 | 3.33 | 0.91 | 18.8 |
| AG(pop=50, cx=blx, mut=3/n) | 42,183 | 118,292 | 407,435 | 4.00 | 1.54 | 17.9 |
| AG(pop=100, cx=blx, mut=1/n) | 42,196 | 116,735 | 448,769 | 4.67 | 4.58 | 25.3 |
| AG(pop=100, cx=blx, mut=3/n) | 42,194 | 117,717 | 452,423 | 5.33 | 5.17 | 25.9 |
| AG(pop=30, cx=aritmetico, mut=3/n) | 42,186 | 122,045 | 451,352 | 5.67 | 6.31 | 18.1 |
| AG(pop=30, cx=aritmetico, mut=1/n) | 42,224 | 127,901 | 491,015 | 8.33 | 11.36 | 17.9 |
| AG(pop=50, cx=aritmetico, mut=3/n) | 42,208 | 128,402 | 511,321 | 8.67 | 13.20 | 17.9 |
| AG(pop=50, cx=aritmetico, mut=1/n) | 42,236 | 132,620 | 543,931 | 10.33 | 17.17 | 17.2 |
| AG(pop=100, cx=aritmetico, mut=3/n) | 42,235 | 137,463 | 575,639 | 10.67 | 21.23 | 24.7 |
| AG(pop=100, cx=aritmetico, mut=1/n) | 42,344 | 151,298 | 591,999 | 12.00 | 26.66 | 25.0 |

## ED - selecionada: ED(pop=50, DE/best/1/bin, F=0.5, Cr=0.3)

| Configuração | cal_i03_j2_dif | cal_i10_j3_dif | cal_i30_j5_dif | Posto médio | RPD médio (%) | Tempo (s) |
|---|---:|---:|---:|---:|---:|---:|
| ED(pop=50, DE/best/1/bin, F=0.5, Cr=0.3) | 42,173 | 117,658 | 380,230 | 4.00 | 0.95 | 17.0 |
| ED(pop=100, DE/best/1/bin, F=0.5, Cr=0.3) | 42,176 | 115,309 | 399,900 | 4.00 | 1.99 | 24.2 |
| ED(pop=30, DE/best/1/bin, F=0.5, Cr=0.3) | 42,176 | 116,518 | 385,696 | 4.33 | 1.10 | 17.4 |
| ED(pop=30, DE/rand/1/bin, F=0.5, Cr=0.3) | 42,180 | 114,416 | 410,017 | 4.67 | 2.62 | 16.9 |
| ED(pop=30, DE/best/1/bin, F=0.8, Cr=0.9) | 42,168 | 123,629 | 439,834 | 6.00 | 7.91 | 16.7 |
| ED(pop=30, DE/rand/1/bin, F=0.5, Cr=0.9) | 42,179 | 116,594 | 414,068 | 6.33 | 3.61 | 17.0 |
| ED(pop=50, DE/best/1/bin, F=0.8, Cr=0.9) | 42,169 | 123,722 | 440,296 | 7.00 | 7.98 | 17.3 |
| ED(pop=50, DE/rand/1/bin, F=0.5, Cr=0.9) | 42,180 | 114,887 | 480,241 | 7.33 | 8.91 | 17.4 |
| ED(pop=100, DE/best/1/bin, F=0.8, Cr=0.9) | 42,173 | 121,101 | 486,524 | 7.67 | 11.27 | 24.4 |
| ED(pop=50, DE/rand/1/bin, F=0.5, Cr=0.3) | 42,184 | 114,954 | 447,931 | 8.67 | 6.10 | 16.7 |
| ED(pop=100, DE/rand/1/bin, F=0.5, Cr=0.3) | 42,182 | 119,713 | 496,178 | 10.33 | 11.72 | 24.5 |
| ED(pop=30, DE/rand/1/bin, F=0.8, Cr=0.9) | 42,183 | 120,346 | 520,057 | 12.00 | 14.00 | 16.9 |
| ED(pop=100, DE/rand/1/bin, F=0.5, Cr=0.9) | 42,183 | 125,156 | 541,763 | 13.33 | 17.30 | 24.2 |
| ED(pop=50, DE/rand/1/bin, F=0.8, Cr=0.9) | 42,180 | 129,331 | 574,612 | 13.67 | 21.40 | 17.0 |
| ED(pop=100, DE/rand/1/bin, F=0.8, Cr=0.9) | 42,176 | 144,062 | 597,809 | 13.67 | 27.72 | 24.2 |
| ED(pop=100, DE/best/1/bin, F=0.5, Cr=0.9) | 42,218 | 135,569 | 514,801 | 14.33 | 18.00 | 24.3 |
| ED(pop=50, DE/best/1/bin, F=0.5, Cr=0.9) | 43,140 | 145,418 | 543,218 | 16.33 | 24.09 | 17.4 |
| ED(pop=30, DE/best/1/bin, F=0.5, Cr=0.9) | 43,478 | 153,639 | 571,363 | 17.33 | 29.22 | 17.3 |
