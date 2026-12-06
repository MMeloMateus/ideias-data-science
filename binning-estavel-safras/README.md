# Binning estável ao longo de safras

## O problema

O `OptimalBinning` encontra os cortes que melhor separam o alvo **na base agregada**. Só que, quando os dados se acumulam ao longo do tempo, a base vira uma pilha de safras com mix e nível de risco diferentes. Um binning ótimo no agregado pode ter bins que **cruzam** em algumas safras: o bin "mais arriscado" vira o "menos arriscado" num período e volta no outro. Aí a ordenação dos bins não é confiável.

**Cruzamento** aqui = em uma safra, dois bins vizinhos invertem a ordem de taxa de evento em relação à tendência agregada (ou ficam a menos de `min_gap` de distância).

## Duas abordagens testadas

**Ideia 3: `SBOptimalBinning` (estocástico, já existe no OptBinning).**
Fica em `optbinning.binning.uncertainty`. É uma otimização estocástica por cenários: cada safra vira um cenário, e ele busca **um** conjunto de cortes que maximiza o IV esperado entre todos. Com `monotonic_trend`, a ordenação é imposta em cada cenário.

```python
from optbinning.binning.uncertainty import SBOptimalBinning
sb = SBOptimalBinning(max_n_bins=6, min_bin_size=0.05, monotonic_trend="descending")
sb.fit([x[safra == t] for t in safras], [y[safra == t] for t in safras])
sb.splits
```

Não confundir com o `OptimalBinningSketch`, que é para *streaming*/base grande e não trata estabilidade.

**Ideia 4: força bruta ([`stable_binning.py`](stable_binning.py)).**
- Gera pré-bins por quantil e testa **todas** as combinações de agrupamento, até `max_bins`.
- Usa contagens acumuladas por safra × pré-bin, então cada candidato custa uma subtração.
- Critério lexicográfico: primeiro menos cruzamentos, depois maior IV.
- Restrições por safra: `min_bin_pct`, `min_bads`, `min_gap`.

**Ideia 4b: busca local a partir de um rascunho (`local_search_binning`).**
É a versão mais próxima do processo manual. Parte de cortes iniciais, mesmo "furados": pode ser a saída do OptBinning ou quintis. A cada passo, testa todos os movimentos e aplica o melhor:
- **mover** um corte `±step` (padrão: 1/50 da faixa entre os percentis 5 e 95; dá para passar 100 de salário, por exemplo);
- **remover** um corte, juntando dois bins;
- **dividir** um bin, inserindo um novo pré-bin nos quartis dos dados daquele bin.

Para quando nenhum movimento melhora o critério (células inválidas, cruzamentos, -IV). Por ser busca local, pode parar num ótimo local, então vale rodar com mais de um rascunho.

## Teste com dado real: acidentes aeronáuticos (CENIPA)

- **Fonte:** [dados.gov.br, CENIPA – Ocorrências Aeronáuticas na Aviação Civil Brasileira](https://dados.gov.br/dados/conjuntos-dados/ocorrencias-aeronauticas-da-aviacao-civil-brasileira). O script baixa os CSVs sozinho.
- **Alvo:** aeronave com dano SUBSTANCIAL ou DESTRUÍDA, contra NENHUM ou LEVE. São 14.461 aeronaves.
- **Safras:** biênios do ano da ocorrência. 2007–2022 é treino (8 safras); 2023–2026 é fora do tempo (OOT, 2 safras).
- **Drift de brinde:** a partir de 2023 o volume de incidentes notificados explode, e a taxa do alvo cai de 31,5% para 8,7%. É um bom teste de mudança de mix ao longo do tempo.

| Variável | Método | Bins | IV treino | Cruzamentos treino | IV OOT | Cruzamentos OOT |
|---|---|---|---|---|---|---|
| peso máx. decolagem | OptBinning padrão | 6 | 1.633 | 9 / 40 | 4.621 | 3 / 10 |
| | OptBinning monotônico | 6 | 1.626 | 4 / 40 | 4.763 | 1 / 10 |
| | **SBOptimalBinning (3)** | 3 | **1.359** | 0 / 16 | 3.459 | 0 / 4 |
| | Força bruta (4) | 3 | 1.280 | 0 / 16 | 3.062 | 0 / 4 |
| | Busca local, rascunho OptBinning (4b) | 3 | 1.257 | 0 / 16 | 2.979 | 0 / 4 |
| | Busca local, rascunho quintis (4b) | 3 | 1.258 | 0 / 16 | 3.085 | 0 / 4 |
| idade da aeronave | OptBinning padrão/monotônico | 6 | 0.148 | 11 / 40 | 0.612 | 2 / 10 |
| | SBOptimalBinning (3) | 3 | 0.127 | 0 / 16 | 0.488 | 0 / 4 |
| | Força bruta (4) | 4 | 0.133 | 0 / 24 | 0.596 | 1 / 6 |
| | Força bruta, gap 2pp (4) | 3 | 0.128 | 0 / 16 | 0.581 | 0 / 4 |
| | Busca local, rascunho OptBinning (4b) | 3 | 0.129 | 0 / 16 | 0.476 | 1 / 4 |
| | **Busca local, rascunho quintis (4b)** | 3 | **0.130** | 0 / 16 | **0.602** | 0 / 4 |
| assentos | OptBinning padrão/monotônico | 6 | 1.661 | 2 / 40 | 4.535 | 1 / 10 |
| | **SBOptimalBinning (3)** | 4 | **1.454** | 0 / 24 | 3.526 | 0 / 6 |
| | Força bruta (4) | 4 | 1.357 | 0 / 24 | 3.472 | 0 / 6 |
| | Busca local, rascunho OptBinning (4b) | 4 | 1.447 | 0 / 24 | 3.525 | 0 / 6 |
| | **Busca local, rascunho quintis (4b)** | 4 | **1.454** | 0 / 24 | 3.526 | 0 / 6 |

"Cruzamentos" mostra quantos pares de bins vizinhos inverteram, sobre o total de pares (safras × pares de bins). A tabela completa, com os cortes, está em [`resultados_cenipa.csv`](resultados_cenipa.csv).

## Vencedor

**🏆 `SBOptimalBinning` (ideia 3).**

| Critério | SBOptimalBinning (3) | Busca local, rascunho quintis (4b) | Força bruta (4) | OptBinning padrão |
|---|---|---|---|---|
| Zero cruzamento no treino (3 variáveis) | ✅ 3/3 | ✅ 3/3 | ✅ 3/3 | ❌ 0/3 |
| Zero cruzamento no OOT (3 variáveis) | ✅ 3/3 | ✅ 3/3 | ⚠️ 2/3 | ❌ 0/3 |
| Maior IV treino entre os estáveis | 2 de 3 (peso, assentos*) | 2 de 3 (idade, assentos*) | 0 de 3 | (não é estável) |
| Código próprio necessário | nenhum | ~50 linhas | ~25 linhas | nenhum |

\* empate em assentos (IV 1.454).

- **Por que o SBOptimalBinning venceu:** zerou os cruzamentos em tudo, liderou no IV e já vem pronto na biblioteca, sem código para manter. Na variável de peso, onde os dois discordam, ficou bem à frente (IV 1.359 contra 1.258).
- **Vice: busca local (4b), partindo de quintis.** Empatou nos cruzamentos e foi a melhor na idade. É a opção quando você precisa de uma regra que o OptBinning não oferece, ou quer refinar um binning feito na mão.
- **Força bruta (4):** fica como ferramenta de auditoria, para contar cruzamentos de qualquer binning, e não como método principal.

**Recomendação prática:** rodar o SBOptimalBinning e conferir os cortes com `violations()` em safras OOT. Se sobrar cruzamento ou faltar uma regra específica, refinar com a busca local usando os cortes dele como rascunho.

## Conclusões

1. **O OptBinning comum cruza mesmo com `monotonic_trend`,** porque ele só olha o agregado. Na idade da aeronave foram 11 de 40 pares invertidos.
2. **O `SBOptimalBinning` zerou os cruzamentos em todas as variáveis, no treino e no OOT,** e ainda teve o maior IV entre os métodos estáveis. Deve ser o padrão.
3. **O preço da estabilidade é menos bins e menos IV no treino,** cerca de 10–20% a menos. Quando a ordenação precisa se manter no tempo, costuma valer a pena.
4. **A busca local (4b) empatou com o SBOptimalBinning em assentos e foi a melhor em idade:** sem cruzamentos no treino nem no OOT, com o maior IV OOT. No peso, ficou atrás. O resultado depende do rascunho: partindo do OptBinning, ela consertou os cruzamentos do treino, mas na idade ainda cruzou uma vez no OOT. Rodar com vários rascunhos e ficar com o melhor é barato.
5. **A força bruta perde um pouco de IV,** porque os pré-bins por quantil são grosseiros. Vale como:
   - **auditoria:** contar cruzamentos de *qualquer* binning, inclusive um feito na mão;
   - **regras próprias:** gap mínimo, peso maior para safras recentes, penalidade de PSI;
   - **seleção extra:** o `min_gap` de 2pp eliminou o único cruzamento OOT que sobrava na idade.
6. **Sempre valide em safras OOT.** Escolher cortes estáveis no treino por sorte é fácil.

## Rodar

```bash
uv run --with numpy --with pandas --with optbinning python cenipa_experiment.py
uv run --with numpy --with pandas --with optbinning python stable_binning.py   # teste sintético
```

## Limitações / próximos passos

- Missing e valores especiais não são tratados: o script remove essas linhas antes.
- A força bruta é exponencial em `max_bins`. Para grades finas, trocar por programação dinâmica.
- Contar cruzamento com tolerância estatística (IC da taxa por bin), não só pela diferença bruta.
- Repetir com outras bases públicas com safras.
