# Guia do Trabalho Final – PEP309 Computação Evolucionária (2026/02)

**Aluno:** Louis Guilherme Marinho de Resende · **Matrícula:** 2025.10204  
**Enunciado:** [PEP309-2026-02-final-project.pdf](PEP309-2026-02-final-project.pdf) · **Valor:** 40 pontos · **Individual**  
**Prazo de entrega no Moodle:** 14/12/2026

Este guia organiza as decisões e as etapas do trabalho final: problema, implementação,
experimentos e artigo. A apresentação (20–30 min, PDF) será preparada à parte.

---

## 1. Exigências do enunciado e como serão atendidas

| # | Exigência | Como será atendida | Onde |
|---|---|---|---|
| E1 | Problema de livre escolha | Otimização de políticas de reposição para o modelo de estoque estocástico do mestrado | Seção 2 |
| E2 | Implementar uma técnica de Computação Evolucionária | Algoritmo genético com representação real (técnica principal) | `src/pep309/tf/ga.py` |
| E3 | Comparar com a literatura ou, se não for possível, implementar ao menos duas meta-heurísticas e compará-las | Não há benchmark público para esta variante estocástica; compara-se **AG × Evolução Diferencial**, com duas referências adicionais: heurística clássica (s,S) e busca aleatória com o mesmo orçamento | `de.py`, `baselines.py` |
| E4 | Artigo de **8 a 15 páginas** no modelo fornecido, com problema, representação, metodologia, técnica, resultados e discussão | Modelo SBC em [artigo/](artigo/) | Seção 6 |
| E5 | Validar com conjuntos de dados e descrever suas características | Instâncias sintéticas geradas com as distribuições do modelo do mestrado; gerador, sementes e arquivos publicados; tabela de características no artigo | `TF/instancias/` |
| E6 | Descrever a metodologia de definição dos parâmetros | Calibração fatorial em instâncias de calibração separadas das de teste | Fase 5 |
| E7 | Descrever a metodologia de comparação dos resultados | Mesmo orçamento de avaliações, 30 execuções pareadas, cenários de teste independentes e testes não paramétricos com ajuste de Holm | Fase 6 |
| E8 | Entregar artigo (PDF), apresentação (PDF) e código-fonte no Moodle, no prazo | Artigo e código neste repositório; apresentação à parte | Fase 9 |
| E9 | Artigo revisado por colegas | Texto autocontido, reprodutível e com limitações explícitas | Fase 8 |

> **Instâncias sintéticas (E5).** A dissertação já utiliza instâncias sintéticas
> geradas a partir das distribuições dos parâmetros do modelo de estoque. Reutilizar
> essa base mantém continuidade com o projeto de mestrado e permite contextualizar a
> reimplementação e a avaliação das meta-heurísticas sob características de problema
> compatíveis. As instâncias podem ser adaptadas ao escopo deste trabalho, desde que
> distribuições, dimensões, sementes e adaptações sejam descritas no artigo. Essa
> continuidade não deve ser apresentada como comparação direta de desempenho com a
> dissertação, pois a formulação e os métodos avaliados podem diferir.

---

## 2. Decisões do projeto

Cada decisão traz a escolha recomendada, a justificativa e a principal alternativa
descartada. Registre aqui qualquer mudança feita durante a execução.

### D1 – Problema: otimização via simulação de uma política de reposição

- **Escolha:** reimplementar apenas o **sistema de estoque estocástico** do mestrado
  (multiproduto, multifornecedor, demanda i.i.d.) e usar um AE para ajustar uma política
  de reposição estacionária. Para cada produto *i*, o AE escolhe ponto de pedido `s_i`,
  nível máximo `S_i` e fornecedor `j_i`. **Não há MIP, Gurobi nem PPO.**
- **Justificativa:** a política (s,S) é ótima para um item com custo fixo de pedido
  (Scarf, 1960). Aqui, porém, o custo fixo é compartilhado entre os itens de um mesmo
  fornecedor e há seleção de fornecedor, o que elimina uma solução fechada. A função
  objetivo passa a ser uma caixa-preta estocástica avaliada por simulação, cenário
  típico de aplicação de AEs.
- **Alternativa descartada:** um plano de pedidos em malha aberta (`X_ijt` por período).
  Ele ignora o estoque observado, gera cromossomos de tamanho `|I|·|J|·|T|` e se
  comporta mal sob demanda estocástica.

### D2 – Modelo reimplementado

- **Escolha:** um simulador próprio em NumPy, em `src/pep309/tf/simulation.py`, que
  reproduz os parâmetros e a contabilidade de custos de `InventoryEnv.step`. A decisão
  do MIP é substituída pela política. Ver Seção 3.
- **Simplificação:** cada produto compra de um único fornecedor (*single sourcing*),
  enquanto o MIP do mestrado permitia dividir o pedido. Declare isso no artigo.

### D3 – Representação

- **Escolha:** vetor real `x ∈ [0,1]^(3|I|)`, com três genes por produto
  `(u^s_i, u^q_i, u^f_i)`, decodificados como:
  - `s_i = round(u^s_i · s_max)`;
  - `S_i = s_i + round(u^q_i · Q_max)`;
  - `j_i = min(floor(u^f_i · |J|), |J| − 1)` (chave aleatória para o fornecedor).
- **Valores iniciais:** `s_max = 2·d_max = 400` e `Q_max = 4·d_max = 800`, com
  `d_max = 200`. No piloto da Fase 2, verifique se as melhores soluções não ficam presas
  nesses limites.
- **Justificativa:** todo cromossomo gera uma política válida (`S ≥ s`, fornecedor
  existente), sem reparo nem penalidade. Os operadores reais das AP1 e AP2 podem ser
  reaproveitados com limites `[0, 1]`.
- **Alternativa descartada:** codificação inteira com operadores específicos (mais
  código e sem reaproveitamento).

### D4 – Aptidão estocástica

- **Escolha:** aptidão = custo médio em `N_train` cenários de treino, com números
  aleatórios comuns (CRN). Cada cenário contém um estoque inicial e uma matriz de
  demandas. O conjunto é fixo durante uma execução, de modo que a aptidão é determinística
  (aproximação por média amostral, SAA) e o elitismo é consistente.
- **Avaliação final:** a melhor política de cada execução é reavaliada em
  `N_test = 1000` cenários independentes, fixos por instância e compartilhados por todos
  os métodos. **Essa é a métrica principal.** Reporte também a diferença entre o custo de
  treino e o de teste (viés otimista).
- **`N_train`:** comece com 50 e ajuste no piloto, buscando erro-padrão do custo médio
  abaixo de cerca de 1% da média.
- **Alternativa descartada:** reamostrar os cenários a cada geração (AE com ruído).
  Deixe como trabalho futuro e cite Jin & Branke (2005).

### D5 – Técnica principal: algoritmo genético real

- **Escolha:** ranking linear de Baker (pressão 1,7), elitismo de 1 indivíduo, taxa de
  crossover 0,9 e mutação polinomial (η = 20). Esses operadores vêm do Caso 2 da AP1,
  a melhor configuração genética das APs. O tipo de crossover (aritmético × BLX-α) é
  definido na calibração.
- **Reuso:** `linear_ranking_probabilities`, `arithmetic_crossover`,
  `blx_alpha_crossover` e `polynomial_mutation` de `pep309.ap1.ga`, com
  `GAConfig(lower_bound=0, upper_bound=1, dimensions=3|I|)`. O laço de `run_ga` está
  acoplado à Rastrigin, então o TF precisa de um laço próprio com objetivo genérico e
  avaliação da população em lote.

### D6 – Segunda meta-heurística: evolução diferencial

- **Escolha:** ED com estratégias DE/rand/1/bin e DE/best/1/bin como fator de
  calibração. A função `binomial_crossover` de `pep309.ap2.de` é reaproveitada.
- **Avaliação em lote:** a ED da AP2 é síncrona (doadores vêm da população anterior),
  então é possível gerar todos os vetores-teste da geração e avaliá-los de uma vez, sem
  mudar o algoritmo.
- **Opcional:** uma terceira meta-heurística, como CLONALG (melhor caso da AP3), apenas
  se houver tempo. Não é exigida.

### D7 – Métodos de referência

1. **Heurística clássica (s,S)**, determinística e baseada em EOQ e *newsvendor*; ver
   Seção 3.4. Ela ignora o custo fixo compartilhado e o custo fixo de falta, justamente
   o que o AE pode explorar.
2. **Busca aleatória** com o mesmo número de avaliações. Mostra se o AE agrega valor além
   da simples amostragem.

### D8 – Instâncias

- **Escolha:** gerador sintético com as distribuições do mestrado (Seção 3.1) e `T = 20`
  (`env_steps` do mestrado).
- **Conjunto de teste:** 3 classes de tamanho × 2 estruturas de fornecedores ×
  2 réplicas = **12 instâncias**.

  | Classe | `|I|` | `|J|` | Genes (`3|I|`) |
  |---|---:|---:|---:|
  | Pequena (base do mestrado) | 3 | 2 | 9 |
  | Média | 10 | 3 | 30 |
  | Grande | 30 | 5 | 90 |

  - **Estrutura diferenciada:** perfis `SUPPLIER_PROFILES` do mestrado (barato com custo
    fixo alto × caro com custo fixo baixo). Com `|J| > 2`, os perfis se alternam
    (fornecedor ímpar = perfil 1, par = perfil 2), cada um com sorteio próprio.
  - **Estrutura homogênea:** `PRICE_RANGE` e `ORDER_COST_RANGE` originais do mestrado,
    iguais para todos os fornecedores.
- **Calibração:** 3 instâncias extras (uma por classe, estrutura diferenciada), com
  sementes distintas e **nunca** usadas no teste.
- **Nomenclatura sugerida:** `i03_j2_dif_r1`, `i10_j3_hom_r2`, `cal_i30_j5_dif`.
- **Publicação:** parâmetros em JSON e cenários de teste em `.npz`, ambos em
  `TF/instancias/`, com a semente de geração registrada.

### D9 – Orçamento e critério de parada

- **Escolha:** o mesmo número máximo de **avaliações de aptidão** para AG, ED e busca
  aleatória. Valor provisório: 10.000 (por exemplo, população 50 × 200 gerações), a
  definir no piloto pelo platô das curvas de convergência.
- Conte avaliações, não gerações, e registre o melhor custo até cada geração para as
  curvas de convergência e o tempo de cada execução.
- **Estimativa do protótipo** (população 50, `N_train = 50`, `T = 20`, avaliação
  vetorizada): 8, 19 e 43 ms por geração para 3, 10 e 30 produtos, ou seja, cerca de
  1,6 s, 3,7 s e 8,6 s por execução de 200 gerações. O experimento final (12 instâncias
  × 30 execuções × 3 métodos estocásticos) deve levar cerca de 1 a 1,5 h.

### D10 – Definição dos parâmetros (calibração)

- **Escolha:** fatorial completo pequeno por algoritmo, nas 3 instâncias de calibração,
  com 10 execuções por configuração e o mesmo orçamento do experimento final. Escolha a
  configuração de menor **posto médio** entre instâncias (no estilo de Friedman). Os dois
  algoritmos recebem o mesmo esforço de calibração.
- **Alternativa:** `irace` (López-Ibáñez et al., 2016), mais rigoroso, mas que acrescenta
  dependência de R. Cite como possibilidade.

### D11 – Protocolo de comparação

- **Execuções:** 30 por método e instância, pareadas por semente. Na mesma execução, AG,
  ED e busca aleatória usam os mesmos cenários de treino e, quando os tamanhos de
  população coincidem, a mesma população inicial. A ordem dos métodos em cada par é
  aleatorizada, como nas APs.
- **Métricas:**
  - custo médio no conjunto de teste (principal);
  - RPD = 100·(C − C\*)/C\*, em que C\* é o menor custo de teste encontrado por qualquer
    método ou execução na instância (melhor conhecido);
  - taxa de atendimento (*fill rate*);
  - decomposição de custos;
  - tempo.
- **Testes:**
  - por instância, **Wilcoxon pareado bilateral** AG × ED (α = 0,05), com **Holm** sobre
    as 12 instâncias; reporte também a diferença média e o IC de 95%;
  - global, **teste de Friedman** sobre as médias por instância dos 4 métodos, com
    post-hoc contra o controle e ajuste de Holm (Derrac et al., 2011);
  - a heurística é determinística, então entra apenas no RPD e no Friedman.

### D12 – Artigo

- **Formato:** português, com *Abstract* e *Resumo* de até 10 linhas cada na primeira
  página; modelo SBC; `pdflatex` + `bibtex` (MiKTeX instalado); meta de 11 a 13 páginas.
- **Figuras:** PDF vetorial gerado com matplotlib, como dependência opcional
  `tf = ["matplotlib>=3.8"]` no `pyproject.toml`.
- **Tabelas de resultados:** geradas automaticamente pelo script (`.tex`), sem
  transcrição manual.

### D13 – Reprodutibilidade

- **Semente-mestra:** 309, como nas APs.
- **Saídas:** `execucoes.csv`, `resultados.json` e `relatorio.md` em `TF/resultados/`.
- **Testes:** `tests/test_tf.py`.

### Decisões confirmadas (13/12/2026)

- [x] **Prazo:** entrega no Moodle em **14/12/2026**.
- [x] **Instâncias sintéticas (E5):** a dissertação também parte de um conjunto sintético de instâncias.
- [x] **Meta-heurísticas (D6):** apenas duas (AG e ED). Sem terceira meta-heurística.
- [x] Todas as demais decisões (D1–D13) aprovadas.

---

## 3. Modelo de estoque estocástico (reimplementação)

### 3.1 Parâmetros herdados do mestrado

`rng.integers(a, b)` do NumPy exclui `b`, por isso os intervalos abaixo são discretos e
fechados. Os caminhos se referem ao repositório do mestrado, que não é versionado aqui.

| Parâmetro | Símbolo | Distribuição | Origem (`Mestrado/src/rl_inventory/`) |
|---|---|---|---|
| Produtos (base) | `|I|` | 3 | `config.py:8` |
| Fornecedores (base) | `|J|` | 2 | `config.py:9` |
| Períodos | `T` | 20 | `config.py:10` |
| Demanda | `d_it` | U{1, …, 200}, i.i.d. por produto e período | `config.py:16`, `environment.py:106` |
| Preço unitário (diferenciado) | `P_ij` | forn. 1: U{3, …, 7}; forn. 2: U{8, …, 12} | `config.py:26` |
| Custo fixo de pedido (diferenciado) | `O_j` | forn. 1: U{70, …, 100}; forn. 2: U{30, …, 50} | `config.py:26` |
| Preço unitário (homogêneo) | `P_ij` | U{5, …, 10} | `config.py:17` |
| Custo fixo de pedido (homogêneo) | `O_j` | U{51, …, 80} | `config.py:19` |
| Custo de manutenção | `H_i` | U[0, 3) contínuo | `config.py:18`, `environment.py:68` |
| Custo de falta por unidade | `F_i` | U{15, …, 20} | `config.py:20`, `environment.py:69` |
| Custo fixo de falta | `f^F` | U{60, …, 99}, escalar por instância e cobrado por produto em falta no período | `config.py:21`, `environment.py:70,125` |
| Estoque inicial | `S^0_i` | U{1, …, 99}, sorteado em cada cenário | `config.py:22`, `environment.py:162` |

**O que fica de fora:** horizonte de previsão (`lookahead_par`), matriz de demanda
prevista, variáveis e restrições do MIP, pesos α, β, γ, δ e o agente PPO.

### 3.2 Sequência de eventos no período *t* de cada cenário

1. Observa-se o estoque no início do período, `I_it`, com `I_i1 = S^0_i`.
2. **Política:** se `I_it ≤ s_i`, pede-se `q_it = S_i − I_it` ao fornecedor `j_i`; caso
   contrário, `q_it = 0`. O *lead time* é zero, como no ambiente do mestrado.
3. `Y_jt = 1` se algum produto com `j_i = j` tiver `q_it > 0`. O custo fixo `O_j` é
   cobrado **uma vez por fornecedor e período**, o que incentiva pedidos conjuntos.
4. A demanda `d_it` se realiza. As vendas perdidas são
   `L_it = max(0, d_it − I_it − q_it)`, sem *backlog*, como no ambiente do mestrado.
5. O estoque final é `I_i,t+1 = max(0, I_it + q_it − d_it)`.
6. O custo do período é

   `C_t = Σ_i P_{i,j_i}·q_it + Σ_j O_j·Y_jt + Σ_i H_i·I_i,t+1 + Σ_i (F_i·L_it + f^F·1[L_it > 0])`.

- **Objetivo:** `min_θ E_ξ[ Σ_t C_t(θ, ξ) ] ≈ min_θ (1/N) Σ_n C(θ, ξ^n)` (SAA), com
  `θ = (s_i, S_i, j_i)_{i∈I}` e cenário `ξ = (S^0, d)`.
- **Indicador de serviço:** *fill rate* `= 1 − Σ L_it / Σ d_it`.
- **Coerência com o mestrado:** os componentes de custo repetem `environment.py:124-127`,
  ou seja, manutenção sobre o estoque final, falta por unidade mais falta fixa por
  produto, custo de pedido e custo de compra. O estoque no fim do horizonte não tem valor
  residual, também como no mestrado.

### 3.3 Por que o problema é difícil

O custo fixo compartilhado acopla os produtos que usam o mesmo fornecedor. Os perfis
“barato com custo fixo alto” e “caro com custo fixo baixo” criam um *trade-off* na
seleção de fornecedores, e o custo fixo de falta torna a função descontínua. No
protótipo, a melhor de 10.000 políticas aleatórias ficou em 47.786 (3 produtos),
173.020 (10 produtos) e 667.454 (30 produtos), contra médias aleatórias de 86.140,
277.148 e 815.595. Há, portanto, margem para a busca guiada.

### 3.4 Heurística clássica de referência (s,S)

Para cada produto *i*, com demanda média `μ = 100,5`:

1. Para cada fornecedor *j*, calcule o lote econômico
   `Q*_ij = min(Q_max, sqrt(2·O_j·μ / H_i))` (EOQ) e o custo unitário aproximado
   `c_ij = P_ij + O_j/Q*_ij + H_i·Q*_ij/(2μ)`.
2. Escolha `j_i = argmin_j c_ij`.
3. Calcule a razão crítica `CR_i = (F_i − P_{i,j_i}) / (F_i − P_{i,j_i} + H_i)`
   (*newsvendor*: perda líquida por falta contra custo de manutenção).
4. Defina `s_i` como o quantil de U{1, …, 200} em `CR_i` e `S_i = s_i + round(Q*_{i,j_i})`.

**Simplificações a declarar:** ignora o custo fixo compartilhado entre produtos e o custo
fixo de falta. Referência: Silver, Pyke & Thomas (2017).

---

## 4. Arquitetura do código

A estrutura segue as convenções das APs: pacote em `src/pep309/<atividade>/`, saídas na
pasta da atividade e testes em `tests/`.

```text
TF/
├── guia-trabalho-final.md      # este guia
├── PEP309-2026-02-final-project.pdf
├── Template_SBC_LaTeX/         # modelo original (não editar)
├── artigo/                     # artigo.tex, referencias.bib, sbc-template.sty, sbc.bst, figuras/, tabelas/
├── instancias/                 # calibracao/ e teste/ (JSON + cenários .npz)
└── resultados/                 # calibracao/, execucoes.csv, resultados.json, convergencia.csv, relatorio.md
src/pep309/tf/
├── __init__.py, __main__.py
├── instances.py    # gerador de instâncias, leitura/escrita JSON, cenários (CRN)
├── simulation.py   # simulador vetorizado: população × cenários × produtos
├── encoding.py     # decodificação [0,1]^(3|I|) → (s, S, fornecedor)
├── ga.py           # AG (reusa operadores de pep309.ap1.ga)
├── de.py           # ED (reusa binomial_crossover de pep309.ap2.de)
├── baselines.py    # heurística (s,S) EOQ/newsvendor e busca aleatória
├── tuning.py       # calibração fatorial
├── experiment.py   # experimento final, estatística, CSV/JSON/relatório, tabelas .tex
└── figures.py      # convergência, boxplots de RPD, decomposição de custos (PDF)
tests/test_tf.py
```

Comandos previstos (subcomandos de `python -m pep309.tf`):

```powershell
python -m pep309.tf instancias --seed 309 --output TF\instancias
python -m pep309.tf calibracao --seed 309 --instances TF\instancias\calibracao --output TF\resultados\calibracao
python -m pep309.tf experimento --seed 309 --instances TF\instancias\teste --output TF\resultados
python -m pep309.tf figuras --input TF\resultados --output TF\artigo
python -m pytest tests\test_tf.py
```

No `pyproject.toml`, acrescente o script `pep309-tf` e o extra opcional
`tf = ["matplotlib>=3.8"]`.

Testes focados, que falhariam se a implementação estivesse errada:

- custo do simulador em uma instância mínima (1 produto, 1 fornecedor, 2 períodos e
  demanda fixa), comparado a um cálculo manual dos quatro componentes;
- custo fixo cobrado **uma única vez** quando dois produtos pedem ao mesmo fornecedor no
  mesmo período, e nenhum custo fixo quando `q_it = 0`;
- decodificação com `S ≥ s` e fornecedor válido também nos extremos (`u = 1` → `|J| − 1`);
- avaliação vetorizada da população igual à avaliação individual;
- reprodutibilidade (mesma semente, mesmo resultado) e pareamento (os métodos de uma
  execução usam os mesmos cenários de treino);
- gerador respeitando os intervalos e preservando os dados na ida e volta pelo JSON.

---

## 5. Plano de execução

### Fase 1 – Modelo e instâncias

- [x] `instances.py`: dataclass `Instance`, gerador, JSON e geração de cenários.
- [x] `simulation.py`: avaliação vetorizada que retorna custo médio, componentes e
  *fill rate*.
- [x] Testes do simulador e do gerador (`tests/test_tf.py`).
- [x] Gerar `TF/instancias/` (3 de calibração com 500 cenários de validação e 12 de teste
  com 1.000 cenários de teste): `python -m pep309.tf instancias`.
- **Pronto quando:** os testes passam e o custo da instância mínima confere com o cálculo
  manual.

### Fase 2 – Representação, referências e piloto

- [x] `encoding.py` e `baselines.py` (heurística e busca aleatória).
- [x] Piloto 1 (`python -m pep309.tf piloto`, resultados em
  `TF/resultados/piloto/piloto.md`): com `N_train = 50`, o erro-padrão relativo do custo
  médio fica entre 0,15% e 0,54% (meta < 1%) e o viés treino × validação entre −0,41% e
  +0,09%. `N_train = 100` não melhorou o custo de validação e quase dobrou o tempo.
  **Mantido `N_train = 50`.**
- [x] Piloto 2: nenhum gene atingiu `s_max = 400` ou `Q_max = 800` (limites mantidos).
  Com 10.000 avaliações, |I| = 3 convergiu (excesso de 0,01% sobre 30.000 avaliações) e
  |I| = 10 ficou a menos de 0,7%; em |I| = 30 a busca ainda melhora (AG 6%, ED 27%).
  **Mantido o orçamento de 10.000 avaliações**, registrado como limitação no artigo.
- **Pronto quando:** a busca aleatória supera a heurística nas instâncias pequenas, ou a
  diferença é explicada.

### Fase 3 – Algoritmo genético

- [x] `ga.py`: laço genérico com avaliação em lote, contador de avaliações e histórico do
  melhor custo.
- [x] Testes de factibilidade da decodificação, reprodutibilidade e orçamento respeitado.

### Fase 4 – Evolução diferencial

- [x] `de.py`: rand/1/bin e best/1/bin, com geração e avaliação em lote.
- [x] Mesmos testes da Fase 3.

### Fase 5 – Calibração

| Algoritmo | Fator | Níveis |
|---|---|---|
| AG | Tamanho da população | 30, 50, 100 |
| AG | Crossover | aritmético, BLX-α (α = 0,5) |
| AG | Taxa de mutação por gene | 1/n, 3/n |
| ED | Tamanho da população | 30, 50, 100 |
| ED | Estratégia | DE/rand/1/bin, DE/best/1/bin |
| ED | (F, Cr) | (0,5; 0,9), (0,8; 0,9), (0,5; 0,3) |

- **Parâmetros fixos no AG:** taxa de crossover 0,9, pressão do ranking 1,7, elitismo 1
  e η = 20.
- **Tamanho:** AG com 12 configurações e ED com 18, cada uma × 3 instâncias de calibração
  × 10 execuções, totalizando 900 execuções (cerca de 27 min com 11 processos).
- [x] Salvar em `TF/resultados/calibracao/` e escolher a configuração pelo menor posto
  médio.
- [x] Registrar os níveis testados e os escolhidos (Tabela 3 do artigo).
- **Resultado:** AG(pop 30, BLX-α, 1/n) e ED(pop 50, DE/best/1/bin, F = 0,5,
  Cr = 0,3). O BLX-α superou o aritmético em todas as combinações nas classes média e
  grande. Na grande, a ED calibrada (380.230) superou o AG calibrado (396.425), ao
  contrário do piloto com DE/rand/1/bin e Cr = 0,9.

### Fase 6 – Experimento final

- [x] 12 instâncias × 30 execuções pareadas × {AG, ED, busca aleatória}, mais a
  heurística uma vez por instância.
- [x] Reavaliar a melhor política de cada execução nos 1.000 cenários de teste.
- [x] Salvar `execucoes.csv` (instância, método, execução, semente, custo de treino,
  custo de teste, componentes, *fill rate*, avaliações, tempo, política),
  `convergencia.csv`, `resultados.json` e `relatorio.md`.
- [x] Executar os testes estatísticos (D11) e gerar as tabelas `.tex`.
- **Resultado:** 1.080 execuções em cerca de 31 min (11 processos). RPD médio: ED 1,65%,
  AG 3,49%, heurística 14,35%, busca aleatória 43,31%. AG e ED empataram nas instâncias
  pequenas; a ED foi significativamente melhor em 7 das 8 instâncias médias e grandes.
  Friedman: χ² = 32,80 (p = 3,5 × 10⁻⁷); AG × ED no post-hoc com p Holm = 0,058.

### Fase 7 – Análise e figuras

- **Tabela 1:** notação.
- **Tabela 2:** características das instâncias.
- **Tabela 3:** níveis de calibração testados e escolhidos.
- **Tabela 4:** resultados por instância (média ± dp do custo de teste, melhor, RPD
  médio e tempo) para heurística, busca aleatória, AG e ED.
- **Tabela 5:** Wilcoxon AG × ED com Holm, Friedman e post-hoc.
- **Tabela 6:** políticas encontradas por classe e método (fornecedores usados, pedidos
  por período, produtos por pedido, participação do custo fixo, atendimento e fração no
  perfil 1), gerada por `figuras` a partir de `execucoes.csv`.
- **Figura 1:** codificação do cromossomo e fluxo AE ↔ simulador com cenários CRN.
- **Figura 2:** curvas de convergência (melhor custo médio × avaliações) por classe.
- **Figura 3:** boxplots de RPD por método e classe.
- **Figura 4 (opcional):** decomposição de custos e *fill rate* das melhores políticas.
- **Interpretação:** quais fornecedores o AE escolhe, se os pedidos ficam sincronizados
  por fornecedor, o viés de treino × teste e o efeito do tamanho da instância.

### Fase 8 – Redação do artigo

- [x] Seguir a estrutura da Seção 6, preenchendo [artigo/artigo.tex](artigo/artigo.tex).
- [x] Revisar com a lista da Seção 6.3.

### Fase 9 – Revisão e entrega

- [x] Executar o checklist da Seção 8 (restam a apresentação e a entrega no Moodle).

---

## 6. Artigo (modelo SBC, 8–15 páginas)

O esqueleto está em [artigo/artigo.tex](artigo/artigo.tex), com
[referencias.bib](artigo/referencias.bib). Os arquivos `sbc-template.sty` e `sbc.bst`
foram copiados do [modelo](Template_SBC_LaTeX/template-latex/).

- **Já redigido:** estrutura das seções, formulação do problema (Eq. 1–5), representação
  (Eq. 6 e Figura 1 em TikZ), heurística de referência, Tabela 1 (notação), Tabela 2
  (instâncias), níveis da Tabela 3 (calibração), protocolo de comparação e limitações.
- **Pendências:** marcadas com `\pendente{...}` (texto em vermelho no PDF). Nenhuma deve
  restar na versão entregue.
- **Gerado pelo código:** as macros `\tabelagerada` e `\figuragerada` incluem os arquivos
  abaixo quando eles existem e, enquanto não existem, mostram um marcador. O comando
  `python -m pep309.tf figuras` deve gravar:

  | Arquivo | Conteúdo | Formato |
  |---|---|---|
  | `tabelas/resultados.tex` | Tabela 4 | somente o ambiente `tabular` com `booktabs`; legenda e rótulo ficam no `artigo.tex` |
  | `tabelas/estatistica.tex` | Tabela 5 | idem |
  | `figuras/convergencia.pdf` | Figura 2 | PDF vetorial na largura do texto (cerca de 15 cm) |
  | `figuras/rpd.pdf` | Figura 3 | idem |
  | `figuras/custos.pdf` | Figura 4 (opcional) | idem; incluir no `artigo.tex` se usada |

### 6.1 Compilação

```powershell
Set-Location TF\artigo
latexmk -pdf -interaction=nonstopmode artigo.tex
# ou: pdflatex artigo; bibtex artigo; pdflatex artigo; pdflatex artigo
```

> O `sbc-template.tex` original carrega `inputenc` com `utf8` e `latin1` ao mesmo tempo,
> o que causa *Option clash* em compilação estrita. O esqueleto usa somente UTF-8,
> `babel` com `brazilian` e `fix-cm` (fórmulas no título em 16 pt). Os arquivos
> auxiliares (`.aux`, `.log`, `.bbl` etc.) estão no `.gitignore`; versione o `artigo.pdf`
> apenas na entrega final, se desejar.

### 6.2 Estrutura e orçamento de páginas

| Seção | Conteúdo | Páginas |
|---|---|---:|
| Primeira página | Título, autor, *Abstract* e *Resumo* (≤ 10 linhas cada) | 1 |
| 1. Introdução | Contexto (estoques multiproduto e multifornecedor, custo fixo compartilhado, demanda incerta), lacuna, objetivo, contribuições e organização | 1 |
| 2. Fundamentação e trabalhos relacionados | Dimensionamento de lotes com seleção de fornecedores; políticas (s,S) e otimização via simulação/SAA; AEs em reposição conjunta e sob incerteza | 1,5 |
| 3. Descrição do problema | Notação (Tab. 1), sequência de eventos, custos, política e objetivo SAA | 1,5–2 |
| 4. Metodologia | Representação (Fig. 1), aptidão estocástica, AG, ED, referências, instâncias (Tab. 2), calibração (Tab. 3) e protocolo de comparação | 3 |
| 5. Resultados computacionais | Ambiente, calibração, Tab. 4–5, Fig. 2–3 e análise das políticas | 2,5–3 |
| 6. Discussão | Interpretação, *trade-offs* e limitações | 1 |
| 7. Conclusão | Síntese e trabalhos futuros | 0,5 |
| Referências | | 1 |

### 6.3 Lista de revisão do texto

- [x] Todo número vem de `resultados.json` ou das tabelas geradas, sem redigitação
  (tabelas geradas por `figuras`; números do texto conferidos com `resultados.json` e
  `politicas.json`).
- [x] Nenhum `\pendente{...}` restante (procure por `pendente` no `.tex` e por texto
  vermelho no PDF) e nenhuma citação indefinida (`[?]`) no log.
- [x] Características dos dados descritas (E5): distribuições, tamanhos, sementes e onde
  obter as instâncias.
- [x] Metodologia de definição dos parâmetros (E6) e de comparação (E7) explícitas.
- [x] Representação descrita com exemplo de decodificação.
- [x] Limitações declaradas: dados sintéticos, *single sourcing*, política estacionária,
  *lead time* zero, sem valor residual, orçamento fixo e apenas duas meta-heurísticas.
- [x] Nenhuma alegação de otimalidade; conclusões restritas às instâncias testadas.
- [x] Entre 8 e 15 páginas no PDF final, com *Abstract* e *Resumo* na primeira página
  (14 páginas).

---

## 7. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Professor exigir dados da literatura (E5) | Resolvido: instâncias sintéticas aceitas, com a justificativa da dissertação |
| Sobreajuste aos cenários de treino | Conjunto de teste independente e relato do viés treino × teste |
| Limites `s_max`/`Q_max` inadequados | Piloto 2 com a frequência de soluções no limite |
| Comparação injusta | Mesmo orçamento de avaliações, mesmos cenários, mesmo esforço de calibração e ordem aleatorizada |
| Tempo de execução | Avaliação vetorizada; se necessário, reduzir `N_train` ou réplicas |
| Exceder 15 páginas | Tabelas compactas e figuras com vários painéis |

---

## 8. Checklist de entrega

- [x] Artigo em PDF com 8 a 15 páginas no modelo SBC, *Abstract* e *Resumo* na primeira
  página.
- [x] O artigo cobre problema, representação, metodologia, técnica, resultados,
  discussão, dados, calibração e comparação.
- [x] Código-fonte completo, `python -m pytest` passando e seção “Trabalho Final” no
  README com os comandos.
- [x] Resultados reproduzíveis com `--seed 309`.
- [ ] Apresentação em PDF (preparada à parte).
- [x] Declaração de uso de IAGen atualizada no README (Resolução CONPEP nº 144).

---

## 9. Referências-base

As entradas estão em [artigo/referencias.bib](artigo/referencias.bib). Os dados
bibliográficos foram conferidos no Crossref, em páginas de editoras ou em PDFs primários.
Antes de citar, confira em cada fonte as afirmações específicas atribuídas a ela.

| Tema | Chaves | Uso no artigo |
|---|---|---|
| Lotes com seleção de fornecedores | `basnet2005`, `cardenas2015`, `purohit2016` | Seção 2: problema determinístico de origem e extensão estocástica |
| Políticas e otimização via simulação | `scarf1960`, `silver2017`, `kleywegt2002` | Otimalidade de (s,S) para um item, heurística EOQ/*newsvendor* e SAA |
| AEs em reposição e estoques | `khouja2000`, `wang2012jrp`, `wang2012sjrp`, `jackson2018` | Seção 2: AG e ED em reposição conjunta; simulação + AG em estoque estocástico |
| Computação evolucionária | `eiben2015`, `jin2005`, `baker1985`, `deb2001`, `deb1995`, `storn1997` | Fundamentos, aptidão ruidosa, ranking linear, mutação polinomial, SBX (se usado) e ED |
| Calibração e estatística | `lopez2016`, `derrac2011`, `holm1979` | irace (alternativa), Friedman/Wilcoxon e ajuste de Holm |

**Cuidados:**

- `scarf1960`, `holm1979` e `baker1985` foram conferidas apenas em fontes secundárias
  (OpenAlex, Open Library e catálogos). Se possível, confira no JSTOR (Holm), no dblp
  (`conf/icga/Baker85`) e em um catálogo de biblioteca (Scarf).
- Use `deb2001` para a mutação polinomial. `deb1995` trata do crossover SBX.
- Os intervalos de geração de instâncias de Basnet & Leung (2005) **não** foram
  verificados (artigo pago). Não cite números desse artigo sem lê-lo.
- **Benchmark público:** nenhum foi encontrado para a variante estocástica tratada aqui.
  Declare no artigo que as instâncias foram geradas pelo autor e são publicadas com o
  código.
- Leia ao menos os resumos de `basnet2005`, `cardenas2015`, `purohit2016`, `khouja2000`,
  `wang2012jrp`, `wang2012sjrp` e `jackson2018` antes de completar a Seção 2. O texto
  atual se apoia nos títulos, no resumo de `jackson2018` e, para `basnet2005`, na
  descrição usual do problema (demanda determinística e custo fixo por fornecedor), que
  deve ser confirmada na fonte.
