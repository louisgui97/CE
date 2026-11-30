# PEP309 – Computação Evolucionária

Implementações, experimentos e relatórios das atividades práticas da disciplina.

**Aluno:** Louis Guilherme Marinho de Resende · **Matrícula:** 2025.10204

## Estrutura

- `AP<n>/`: enunciado, resultados e relatório de cada atividade prática.
- `src/pep309/ap<n>/`: implementação de cada atividade prática.
- `tests/`: testes automatizados.

Cada atividade pode usar um método evolucionário diferente; seus comandos,
parâmetros e resultados ficam documentados na respectiva seção abaixo.

## Preparação

Requer Python 3.10 ou superior:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Atividades

### AP1 – Algoritmos Genéticos

Enunciado: [AP1/PEP309-2026-02-assignment-001-ga.pdf](AP1/PEP309-2026-02-assignment-001-ga.pdf).

```powershell
python -m pep309.ap1 --seed 309 --output AP1\resultados
```

### AP2 – Evolução Diferencial

Enunciado: [AP2/PEP309-2026-02-assignment-002-de.pdf](AP2/PEP309-2026-02-assignment-002-de.pdf).
O experimento pareia as sementes com a AP1 e compara os dois casos de DE com o
Caso 2 do algoritmo genético.

```powershell
python -m pep309.ap2 --seed 309 --output AP2\resultados
```

### AP3 – ES, Colônia de Formigas, Clonal e PSO

Enunciado: [AP3/PEP309-2026-02-assignment-003-muli.pdf](AP3/PEP309-2026-02-assignment-003-muli.pdf).
Implementa dois casos de teste para cada uma das quatro famílias; destaca a
melhor configuração e compara-a às melhores médias das AP1 e AP2.
As implementações estão separadas em `es.py`, `ant_colony.py`, `clonal.py` e
`pso.py`.

```powershell
python -m pep309.ap3 --seed 309 --output AP3\resultados
```

Os resultados da AP1 e AP2 são necessários para as comparações pareadas
(`--ap1-results` e `--ap2-results` permitem alterar seus caminhos). Sem
`--seed`, a ordem dos casos é aleatória. Os scripts salvam execuções em CSV,
resultados estruturados em JSON e o relatório em `relatorio.md`; a AP3 também
gera a figura comparativa `extremos-fitness.svg`.

## Testes

Os testes automatizados verificam componentes dos algoritmos e aspectos
essenciais dos experimentos, como factibilidade das soluções, reprodutibilidade
e pareamento das execuções. Eles ajudam a detectar regressões e dão confiança
de que mudanças na implementação preservam o comportamento esperado.

```powershell
python -m pytest
```

## Declaração de Uso de Inteligência Artificial Generativa (IAGen)

Em conformidade com as diretrizes da Resolução CONPEP nº 144 da UFOP, declaro
que utilizei ferramentas de Inteligência Artificial Generativa como recurso de
apoio ao longo das atividades deste repositório.

### Detalhes do Uso por Atividade / Etapa

#### 1. Suporte à Revisão de Código e Interpretação

* **Ferramenta:** Assistente de IA via Copilot SDK no Visual Studio Code
  (versão Copilot Free "modelo Auto").
* **Etapas de aplicação:** Apoio à interpretação crítica dos enunciados das
  atividades e à revisão de código Python, incluindo sugestões de otimização.
* **Exemplo de prompt / comando:** Solicitar a análise de um trecho de código
  Python ou de um enunciado, apontando possíveis melhorias ou ambiguidades e
  justificando as sugestões.
* **Critério de validação:** Todo código gerado ou sugerido pela ferramenta foi
  testado, depurado e validado manualmente, verificando sua correção e
  adequação aos enunciados. As sugestões foram tratadas criticamente, e a
  responsabilidade pelas decisões e pelo conteúdo final é do estudante.

---

*Nota: Assumo total responsabilidade pela integridade, correção e autoria
intelectual do conteúdo final entregue neste repositório.*
