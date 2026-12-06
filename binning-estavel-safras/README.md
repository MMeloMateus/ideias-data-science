# Binning estável ao longo de safras

## O problema

O `OptimalBinning` encontra os cortes que melhor separam o alvo **na base agregada**. Só que, quando os dados se acumulam ao longo do tempo, a base vira uma pilha de safras com mix e nível de risco diferentes. Um binning ótimo no agregado pode ter bins que **cruzam** em algumas safras: o bin "mais arriscado" vira o "menos arriscado" num período e volta no outro. Aí a ordenação dos bins não é confiável.

**Cruzamento** aqui: ordenamos os bins pela taxa de evento na base agregada. Em cada safra, cada par de bins vizinhos nessa ordem que se inverte (ou fica a menos de `min_gap`) conta como um cruzamento. A regra vale para relação monotônica e também para formatos em U. Células safra × bin com menos de 30 observações não entram na conta.

## Onde está cada coisa

| Arquivo | O que tem |
|---|---|
| [`ALGORITMOS.md`](ALGORITMOS.md) | Explicação detalhada dos algoritmos 4 e 4b: pseudocódigo, custo, garantias, limites e possíveis evoluções |
| [`scripts/metricas.py`](scripts/metricas.py) | Métricas comuns: contagem por safra × bin, IV, cruzamentos, tamanho mínimo |
| [`scripts/metodo_3_sboptimalbinning.py`](scripts/metodo_3_sboptimalbinning.py) | **Método 3:** chamada ao `SBOptimalBinning` do OptBinning |
| [`scripts/metodo_4_forca_bruta.py`](scripts/metodo_4_forca_bruta.py) | **Método 4:** força bruta sobre a grade de pré-bins |
| [`scripts/metodo_4b_busca_local.py`](scripts/metodo_4b_busca_local.py) | **Método 4b:** busca local (mover corte, juntar bins, dividir bin) |
| [`scripts/experimentos.py`](scripts/experimentos.py) | Experimento completo: baixa as 3 bases, roda os 9 métodos e gera o placar |
| [`scripts/teste_sintetico.py`](scripts/teste_sintetico.py) | Teste rápido com dados sintéticos |
| [`resultados/`](resultados/) | Saídas do experimento: `resultados.csv` (por variável e método) e `placar.csv` |

## Abordagens testadas

**Ideia 3: `SBOptimalBinning` (estocástico, já existe no OptBinning; [`scripts/metodo_3_sboptimalbinning.py`](scripts/metodo_3_sboptimalbinning.py)).**
Fica em `optbinning.binning.uncertainty`. É uma otimização estocástica por cenários: cada safra vira um cenário, e ele busca **um** conjunto de cortes que maximiza o IV esperado entre todos. Com `monotonic_trend`, a tendência monotônica é imposta.

```python
from optbinning.binning.uncertainty import SBOptimalBinning
sb = SBOptimalBinning(max_n_bins=6, min_bin_size=0.05, monotonic_trend="descending")
sb.fit([x[safra == t] for t in safras], [y[safra == t] for t in safras])
sb.splits
```

Não confundir com o `OptimalBinningSketch`, que é para *streaming*/base grande e não trata estabilidade.

**Ideia 4: força bruta ([`scripts/metodo_4_forca_bruta.py`](scripts/metodo_4_forca_bruta.py)).**
- Gera pré-bins por quantil e testa **todas** as combinações de agrupamento, até `max_bins`.
- Usa contagens acumuladas por safra × pré-bin, então cada candidato custa uma subtração.
- Critério lexicográfico: primeiro menos cruzamentos, depois maior IV.
- Restrições: `min_bin_pct` e `min_bads` (eventos e não-eventos) na base agregada, mais `min_gap` entre bins vizinhos em cada safra.

**Ideia 4b: busca local a partir de um rascunho ([`scripts/metodo_4b_busca_local.py`](scripts/metodo_4b_busca_local.py)).**
É a versão mais próxima do processo manual. Parte de cortes iniciais, mesmo "furados": pode ser a saída do OptBinning ou quintis. A cada passo, testa todos os movimentos e aplica o melhor:
- **mover** um corte `±step` (padrão: 1/50 da faixa entre os percentis 5 e 95; dá para passar 100 de salário, por exemplo);
- **remover** um corte, juntando dois bins;
- **dividir** um bin, inserindo um novo pré-bin nos quartis dos dados daquele bin.

Para quando nenhum movimento melhora o critério (bins pequenos demais, cruzamentos, -IV). Por ser busca local, pode parar num ótimo local, então vale rodar com mais de um rascunho.

## Experimento: 3 bases públicas com safras, 15 variáveis, 9 métodos

| Base | Alvo | Safras (treino → OOT) | Linhas | Variáveis |
|---|---|---|---|---|
| [CENIPA – ocorrências aeronáuticas](https://dados.gov.br/dados/conjuntos-dados/ocorrencias-aeronauticas-da-aviacao-civil-brasileira) | dano substancial/destruída | biênios 2007–2022 (8) → 2023–2026 (2) | 14.461 | peso máx. decolagem, idade da aeronave, assentos, hora, latitude |
| [Beijing PM2.5 (UCI)](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) | PM2.5 > 75 µg/m³ na hora | trimestres 2010–2013 (16) → 2014 (4) | 41.757 | ponto de orvalho, temperatura, pressão, vento acumulado, hora |
| [Bike Sharing (UCI)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | demanda na hora acima da mediana | meses 2011-01–2012-06 (18) → 2012-07–12 (6) | 17.379 | temperatura, sensação térmica, umidade, vento, hora |

Há drift de propósito:
- **CENIPA:** a partir de 2023 as notificações de incidentes explodem, e a taxa do alvo cai de 31,5% para 8,7%.
- **Bike Sharing:** a demanda cresce em 2012, e a taxa do alvo sobe de 50% para 65%.
- **Beijing e Bike:** as variáveis climáticas são sazonais e mudam de distribuição a cada safra.

Configuração igual para todos os métodos: até 6 bins e no mínimo 5% da base por bin. Os scripts baixam todos os dados sozinhos.

### Placar

| Método | Rodou em | Zero cruz. treino | Zero cruz. OOT | Taxa de cruz. OOT | IV OOT vs melhor | Vitórias |
|---|---|---|---|---|---|---|
| OptBinning padrão | 15/15 | 7% | 13% | 22,8% | 95% | 3 |
| OptBinning monotônico | 15/15 | 7% | 13% | 22,2% | 89% | 0 |
| SBOptimalBinning (3) | **11/15** | 100% | 91% | 2,8% | 58% | 1 |
| SBOptimalBinning gap 2pp (3) | **11/15** | 100% | 100% | 0,0% | 51% | 0 |
| Força bruta (4) | 15/15 | 93% | 60% | 12,9% | 79% | 2 |
| Força bruta gap 2pp (4) | 15/15 | 93% | 67% | 9,9% | 78% | 3 |
| **Busca local, rascunho quintis (4b)** | 15/15 | 73% | 67% | **6,0%** | 78% | 3 |
| Busca local, rascunho OptBinning (4b) | 15/15 | 87% | 60% | 11,5% | 80% | 3 |
| Busca local, rascunho SB (3+4b) | 11/15 | 100% | 91% | 2,5% | 64% | 0 |

Como ler o placar:
- **Taxa de cruz. OOT:** cruzamentos sobre pares avaliados, na média das variáveis.
- **IV OOT vs melhor:** o IV fora do tempo dividido pelo maior IV que qualquer método conseguiu naquela variável.
- **Vitória:** em cada variável, ganha a menor taxa de cruzamento no OOT; no empate, o maior IV OOT.

O SBOptimalBinning quebra com erro interno em 4 variáveis sazonais, com relação em U: temperatura e ponto de orvalho em Beijing, temperatura e sensação térmica em Bike.

**Comparação justa, só nas 11 variáveis em que o SB roda:**

| Método | Zero cruz. OOT | Taxa de cruz. OOT | IV OOT vs melhor |
|---|---|---|---|
| OptBinning padrão | 9% | 20,2% | 99% |
| SBOptimalBinning (3) | 91% | 2,8% | 58% |
| SBOptimalBinning gap 2pp (3) | 100% | 0,0% | 51% |
| Força bruta (4) | 82% | 2,8% | **81%** |
| Busca local, rascunho quintis (4b) | 82% | **1,7%** | 70% |
| Busca local, rascunho OptBinning (4b) | 82% | 3,4% | 81% |

Detalhes por variável, com os cortes, estão em [`resultados/resultados.csv`](resultados/resultados.csv); o placar está em [`resultados/placar.csv`](resultados/placar.csv).

## Vencedor

**🏆 Busca local a partir de quintis (ideia 4b).** Força bruta (4) e SBOptimalBinning (3) vêm logo atrás, cada um com seu nicho.

- **Por que a busca local:**
  - roda em todas as 15 variáveis, inclusive as sazonais e em U;
  - tem a menor taxa de cruzamento fora do tempo entre os métodos que rodam em tudo: 6,0%, contra 22,8% do OptBinning;
  - nas variáveis em que dá para comparar com o SB, cruza menos que ele (1,7% contra 2,8%) e com mais IV (70% contra 58% do melhor).
- **Força bruta (4):** a mesma estabilidade do SB (2,8%) com o maior IV entre os métodos estáveis (81%). É a melhor escolha quando o IV pesa mais.
- **SBOptimalBinning (3):** é o mais conservador. Com gap de 2pp, zerou os cruzamentos fora do tempo em tudo o que rodou, mas entrega cerca de metade do IV e falha em 27% das variáveis.
- **OptBinning padrão:** maximiza o IV, mas cruza em quase todas as variáveis. Não serve quando a ordenação precisa se manter.

As diferenças entre as variantes 4 e 4b são pequenas. A lição maior: **um critério explícito de "zero cruzamento por safra" entrega quase a estabilidade do SB, perdendo bem menos IV, e não depende da variável ser monotônica.**

**Recomendação prática:**
1. Rodar a busca local partindo de quintis e a partir do OptBinning, e ficar com o melhor dos dois.
2. Usar a força bruta quando o IV pesa mais.
3. Usar o SB com gap quando a prioridade absoluta for zero cruzamento e a variável for monotônica.
4. Em qualquer caso, conferir os cortes com `crossings()` (em `scripts/metricas.py`) em safras fora do tempo.

## Conclusões

1. **O OptBinning comum cruza muito** (só 13% das variáveis sem cruzamento fora do tempo), mesmo com `monotonic_trend`, porque olha só o agregado.
2. **Estabilidade custa IV:** os métodos estáveis ficam entre 51% e 81% do melhor IV. A curva de troca é clara: SB com gap, SB, busca local, força bruta, OptBinning.
3. **O SB não serve para relação não monotônica:** quebrou em 4 de 15 variáveis.
4. **O rascunho importa na busca local.** Partir de quintis deu mais estabilidade; partir do OptBinning deu mais IV. Rodar os dois é barato (menos de 1 s por variável).
5. **Um resultado anterior, só com o CENIPA, apontava o SB como vencedor.** Com mais bases e uma métrica de cruzamento que vale também fora do caso monotônico, o quadro mudou. Um teste em uma base só não basta.
6. **Sempre valide em safras OOT.**

## Rodar

```bash
cd scripts
uv run --with numpy --with pandas --with optbinning python experimentos.py    # ~2 min; baixa os dados em ../dados
uv run --with numpy --with pandas --with optbinning python teste_sintetico.py # teste rápido
```

## Limitações / próximos passos

- Missing e valores especiais não são tratados: as linhas são removidas antes.
- A força bruta é exponencial em `max_bins`. Para grades finas, trocar por programação dinâmica.
- Contar cruzamento com tolerância estatística (intervalo de confiança da taxa por bin), e não só pela diferença bruta.
- Investigar o erro do `SBOptimalBinning` nas variáveis sazonais; talvez dê para contornar com `monotonic_trend="peak"/"valley"`.
