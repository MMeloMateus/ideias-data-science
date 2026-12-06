# Algoritmos 4 e 4b

Dois algoritmos criados aqui para achar um binning que **não cruza entre safras** e que, entre os estáveis, separa o melhor possível. O método 3 (`SBOptimalBinning`) é da biblioteca OptBinning e só aparece aqui como comparação.

## Definições comuns ([`scripts/metricas.py`](scripts/metricas.py))

Uma variável `x`, um alvo binário `y` (evento = 1) e uma safra `t` por linha. Um binning é uma lista ordenada de cortes `c1 < c2 < … < ck`, o que gera `k+1` bins.

**Tabela de contagens.** `n[t, b]` é o número de linhas e `bad[t, b]` o número de eventos da safra `t` no bin `b`. A taxa de evento é `r[t, b] = bad[t, b] / n[t, b]`.

**Cruzamento** (`crossings`):
1. Ordena os bins pela taxa de evento **agregada** (todas as safras juntas): `b(1), b(2), …, b(k+1)`.
2. Em cada safra `t`, para cada par vizinho nessa ordem, conta um cruzamento se `r[t, b(i+1)] - r[t, b(i)] <= min_gap`, ou seja, se a ordem inverte ou a distância fica abaixo do mínimo.
3. Ignora o par se alguma das duas células tiver menos de `min_n` linhas (padrão 30), porque com pouca amostra a taxa é ruído.

A ordem vem dos dados e não de uma tendência imposta. Por isso a definição vale para relação monotônica e também para formatos em U.

**IV** (`iv`): o Information Value do binning na base agregada, com suavização de 0,5 para evitar `log(0)`.

**Restrições de tamanho** (`too_small`), sempre na base agregada:
- cada bin tem pelo menos `min_bin_pct` das linhas (padrão 5%);
- cada bin tem pelo menos `min_bads` eventos e `min_bads` não-eventos (padrão 20).

Não se exige tamanho mínimo por safra. Com variáveis sazonais, um bin pode quase sumir em certas safras; nesse caso a célula só sai da contagem de cruzamentos.

**Critério de escolha** (lexicográfico, o mesmo nos dois algoritmos):
1. menos bins violando as restrições de tamanho (só a busca local usa este nível; a força bruta descarta esses candidatos);
2. menos cruzamentos no treino;
3. maior IV agregado.

Ou seja, estabilidade vem antes de poder de separação, e o IV só desempata.

---

## Algoritmo 4: força bruta ([`scripts/metodo_4_forca_bruta.py`](scripts/metodo_4_forca_bruta.py))

**Ideia:** fixar uma grade de cortes candidatos e testar **todas** as combinações. O resultado é o ótimo exato dentro dessa grade.

```
candidatos ← quantis de x (n_prebins-1 cortes; padrão 20 pré-bins)
N[t, j], B[t, j] ← contagens por safra × pré-bin
CN, CB ← somas acumuladas de N e B ao longo dos pré-bins
para k = 1 … max_bins-1:
    para cada combinação de k cortes entre os candidatos:
        n, bad ← CN[:, fim] - CN[:, início]   (uma subtração por bin)
        se too_small(n, bad): pular
        chave ← (cruzamentos(n, bad), -IV(n, bad))
        guardar se chave < melhor
devolver cortes do melhor, cruzamentos, IV
```

**O truque das somas acumuladas.** Juntar os pré-bins `i…j` num bin só equivale a calcular `CN[:, j] - CN[:, i-1]`. A base de dados é lida **uma vez**; depois disso, cada candidato custa `O(T × k)`, sem voltar a ela.

**Custo:** são `Σ C(P-1, k)` candidatos para `k = 1 … max_bins-1`, com `P` pré-bins. Com `P = 20` e `max_bins = 6`, dá cerca de 16 mil candidatos, menos de 2 s por variável. O custo cresce de forma combinatória: com `P = 50`, passa de 2 milhões.

**Parâmetros:**

| Parâmetro | Padrão | O que faz |
|---|---|---|
| `n_prebins` | 20 | Tamanho da grade. Maior = cortes mais finos, mas custo combinatório. |
| `max_bins` | 6 | Máximo de bins. |
| `min_bin_pct` | 0,05 | Fração mínima da base por bin (agregado). |
| `min_bads` | 20 | Mínimo de eventos e de não-eventos por bin (agregado). |
| `min_gap` | 0 | Distância mínima de taxa entre bins vizinhos em cada safra. Com 0,02, diferenças abaixo de 2pp contam como cruzamento. |

**Garantias e limites:**
- ✅ É ótimo **dentro da grade**: não existe combinação de candidatos com menos cruzamentos, ou com os mesmos cruzamentos e mais IV.
- ✅ É determinístico e não depende de rascunho.
- ❌ A grade por quantis é grosseira. O ótimo verdadeiro pode estar entre dois candidatos, e por isso a força bruta perde um pouco de IV para a busca local em algumas variáveis.
- ❌ O custo explode com grades finas ou muitos bins.

---

## Algoritmo 4b: busca local ([`scripts/metodo_4b_busca_local.py`](scripts/metodo_4b_busca_local.py))

**Ideia:** imitar o ajuste manual. Parte de um rascunho de cortes, mesmo "furado" (com cruzamentos ou bins pequenos demais), e vai melhorando com pequenos movimentos até nenhum ajudar mais.

```
cortes ← rascunho (quintis, saída do OptBinning, do SB, um binning manual…)
nota ← (too_small, cruzamentos, -IV) de cortes
repetir até max_iter:
    vizinhos ← todos os movimentos possíveis a partir de cortes:
        • mover o corte i em -step ou +step (sem atravessar os cortes vizinhos)
        • remover o corte i (juntar dois bins), se sobrar pelo menos 1 corte
        • dividir o bin b inserindo um corte nos quartis 25/50/75 dos dados de b,
          se ainda couber (bins < max_bins)
    melhor_vizinho ← o de menor nota
    se melhor_vizinho não melhora a nota: parar
    cortes ← melhor_vizinho
se ainda houver bin pequeno demais: erro
devolver cortes, cruzamentos, IV
```

**Detalhes:**
- **`step`:** o padrão é 1/50 da faixa entre os percentis 5 e 95 da variável. Dá para passar em unidades da variável, por exemplo `step=100`.
- **Divisão de bin:** é o "adicionar um pré-bin dentro do bin". Os candidatos são os quartis **dos dados do próprio bin**, então a divisão se adapta à densidade local.
- **Melhor melhoria:** a cada passo, todos os vizinhos são avaliados e aplica-se o melhor.
- **Pode partir de um rascunho inválido.** Como "bins pequenos demais" é o primeiro nível do critério, a busca primeiro conserta o tamanho dos bins, depois os cruzamentos e por fim o IV.

**Custo:** cada passo avalia cerca de `3k + 3(k+1)` vizinhos, e cada avaliação recontabiliza a base (`O(N)`). No experimento, foram de 0,3 a 0,7 s por variável.

**Garantias e limites:**
- ✅ Não fica preso a uma grade: os cortes podem cair em qualquer valor, por isso costuma ter mais IV que a força bruta.
- ✅ Roda em qualquer formato de relação e qualquer rascunho.
- ❌ Para em **ótimo local**. O resultado depende do rascunho: no experimento, partir de quintis deu mais estabilidade, e partir do OptBinning deu mais IV.
- ❌ Um `step` fixo pode ser grande demais (pula o ótimo) ou pequeno demais (anda devagar).

---

## Possíveis evoluções

### Para os dois
- **Tolerância estatística no cruzamento:** contar a inversão só quando for significativa, por exemplo com intervalo de Wilson das duas taxas ou teste z. Hoje, uma inversão de 0,1pp numa célula com 30 linhas conta igual a uma de 10pp.
- **Pesos por safra:** safras recentes pesando mais, ou peso proporcional ao volume.
- **Fronteira de Pareto em vez de critério lexicográfico:** devolver todas as soluções não dominadas (cruzamentos × IV) e deixar o analista escolher o ponto da troca. Hoje 1 cruzamento a menos sempre vence, mesmo custando metade do IV.
- **Outras métricas de estabilidade:** PSI da distribuição dos bins entre safras, ou desvio da taxa por bin ao longo do tempo, como penalidade.
- **Missing e valores especiais** como bins próprios, como faz o OptBinning.
- **Variáveis categóricas:** agrupar categorias em vez de cortar um eixo numérico. Para a força bruta isso vira um problema de partição; para a busca local, de mover uma categoria entre grupos.
- **Validação cruzada temporal:** escolher os parâmetros (`min_gap`, `max_bins`) por janelas deslizantes de safras, e não com um único corte treino/OOT.

### Força bruta (4)
- **Programação dinâmica:** quando a ordem de risco é a ordem do eixo (caso monotônico), os cruzamentos se somam por pares de bins vizinhos. Aí dá para resolver em `O(P² × max_bins × T)` em vez de combinatório, o que permite grades de 100+ pré-bins.
- **Poda (branch and bound):** montar as combinações corte a corte e abandonar um prefixo assim que ele já tiver mais cruzamentos que a melhor solução achada.
- **Pré-bins melhores:** cortes de árvore (CART) ou a união dos cortes ótimos de cada safra, em vez de quantis.
- **Formulação MIP:** escrever "zero cruzamento por safra, sem impor tendência" como restrição de um programa inteiro, no estilo do OptBinning. Seria um SB que funciona para relações em U.

### Busca local (4b)
- **Multi-start:** rodar a partir de vários rascunhos (quintis, OptBinning, SB, aleatórios) e ficar com o melhor. É a evolução mais barata e a que mais ajuda.
- **Escapar de ótimos locais:** busca local iterada (perturbar e reotimizar) ou *simulated annealing*, que aceita pioras pequenas no início.
- **Passo adaptativo:** começar com passo grande e reduzir quando nada melhora (do grosso para o fino), ou medir o passo em quantis em vez de unidades.
- **Avaliação incremental:** um movimento só altera 1 ou 2 bins. Com somas acumuladas sobre uma grade fina, cada vizinho sairia por `O(T)`, sem recontar a base.
- **Primeira melhoria:** aplicar o primeiro vizinho que melhora, em vez de avaliar todos. É mais rápido em bases grandes.
- **Cortes "redondos":** depois de convergir, aproximar cada corte para um valor legível (100, 1.000, 0,5) se isso não piorar a nota.
- **Reparo de binning manual:** usar um binning feito à mão como rascunho, para só consertar os cruzamentos. Já funciona hoje; falta um exemplo documentado.
