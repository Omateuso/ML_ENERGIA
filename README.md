# Previsão de carga de energia do SIN a partir do clima

[![testes](https://github.com/Omateuso/ML_ENERGIA/actions/workflows/testes.yml/badge.svg)](https://github.com/Omateuso/ML_ENERGIA/actions/workflows/testes.yml)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
![licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

Prevê a carga diária de energia (MWmed) dos quatro subsistemas do Sistema
Interligado Nacional — Norte, Nordeste, Sul e Sudeste/Centro-Oeste — mais o
agregado nacional, usando apenas clima e calendário.

O projeto é organizado em torno de uma pergunta: **a previsão está mesmo
apoiada no clima, ou está reciclando a carga observada que também serve de
gabarito?** Toda a estrutura de features, modos de previsão e avaliação existe
para tornar essa pergunta respondível.

![Carga versus temperatura por subsistema](docs/carga_vs_temperatura.png)

*A relação que o modelo aprende. O Sul tem curva em U (aquecimento à esquerda,
refrigeração à direita), o Sudeste sobe acima de 22 °C, e o Norte é quase
plano — por ser dominado por carga eletrointensiva, que não responde a
temperatura. Azul é dia útil, laranja é fim de semana.*

---

## Fontes de dados

Todas públicas e baixadas por `scripts/01_coletar.py`.

| Fonte | Conteúdo | Granularidade |
|---|---|---|
| **ONS** — Carga de Energia | Carga por subsistema (só como alvo) | Diária |
| **INMET** — Dados históricos | Temperatura, umidade, radiação, vento, chuva | Horária, por estação |

---

## O modelo: só clima e calendário

As entradas do modelo são **apenas calendário e clima**. Nenhuma carga
observada entra como insumo — nem a de ontem, nem a do ano anterior, nem o
consumo industrial (que é um componente da própria carga). A carga aparece só
como alvo no treino. É o modelo que responde "quanto esta região gasta com
este clima".

```
carga = nível_base        +  resposta_climática
        └─ média do treino   └─ XGBoost sobre clima e calendário
```

**Consequência honesta:** sem nenhuma carga como entrada, o modelo não enxerga
o crescimento de carga entre o ano de treino e o de previsão. Esse viés aparece
nas métricas (coluna `viés`), em vez de ser escondido.

### O que foi removido, e por quê

Versões anteriores tinham três vazamentos de carga que inflavam os resultados:

| Removido | Por que era injusto |
|---|---|
| Modos `delta_d1` e `delta_recursivo` | Usavam `carga_ontem`, `carga_lag7` e `media_7d`. O recursivo ainda era semeado com os 7 primeiros dias **observados** do ano de teste e comparado com baselines "sem carga observada". |
| Série industrial da EPE (`industrial_mwmed`, `industrial_var_anual`) | Consumo industrial é parte da carga. Entrava com dados reais do próprio ano de teste (defasados 2 meses, mas a interpolação entre meses antecipava ~1 mês), e `industrial_var_anual` comparava com o ano anterior. No Norte, era isso que sustentava o resultado. |
| Climatologia contendo o ano projetado | A projeção de "ano normal" de 2025 usava medianas de clima que incluíam 2025. Agora a climatologia de um ano usa só anos anteriores a ele. |

---

## Como as garantias são impostas

**Grupos de features.** `CALENDARIO` e `CLIMA` em
[features.py](src/energia/features.py) são as únicas entradas do modelo.

**Testes de invariância.** Em
[test_sem_contaminacao.py](tests/test_sem_contaminacao.py): as features não
mudam quando a carga muda, e a previsão do ano de teste não muda quando se
zera a carga observada dele.

**Baselines sem carga do teste.** Média do treino e climatologia de carga do
treino; o ganho é medido contra o melhor deles.

**Teste de contaminação.** Embaralha grupos inteiros de features e mede o
estrago. Se embaralhar o clima quase não muda o erro, a previsão não está
apoiada em clima.

---

## Resultados (treino em 2024, teste em 2025)

MAE em MWmed. Ganho medido contra o melhor baseline (média do treino ou
climatologia). Viés = média prevista / média observada − 1.

| Região | MAE | MAPE | R² | viés | ganho |
|---|---|---|---|---|---|
| Norte | 641,9 | 7,6% | −0,5 | −7,7% | **−13,1%** |
| Nordeste | 436,1 | 3,2% | 0,6 | −2,3% | +39,1% |
| Sul | 673,1 | 4,8% | 0,8 | −2,6% | +54,7% |
| Sudeste/C-Oeste | 1.463,2 | 3,2% | 0,8 | −1,8% | +56,8% |
| SIN (modelo dedicado) | 2.631,2 | 3,2% | 0,7 | −2,7% | +50,3% |
| **SIN (soma dos 4)** | **2.578,0** | **3,1%** | 0,8 | −2,6% | +51,3% |

Comparado à versão anterior (que usava a série industrial), tirar a carga das
entradas **melhorou** Nordeste, Sul, Sudeste e SIN — a regressão linear sobre o
consumo industrial extrapolava mal. O **Norte** piorou (MAE 252 → 642) e fica
abaixo dos baselines: sua carga é dominada por eletrointensivos que não
respondem ao clima, e o crescimento de ~8% em 2025 só era "previsto" porque o
consumo industrial observado de 2025 entrava como insumo. Esse é o resultado
justo.

### Teste de contaminação — piora do MAE ao embaralhar cada grupo

| Região | clima | calendário |
|---|---|---|
| Norte | +0,3% | +5,5% |
| Nordeste | +54,9% | +61,1% |
| Sul | +87,0% | +124,3% |
| Sudeste/C-Oeste | +113,5% | +98,0% |
| SIN | +75,9% | +104,4% |

Fora do Norte, a previsão depende de fato do clima. No Norte, quase nada no
clima ou no calendário explica a carga — falta uma variável exógena (atividade
industrial *prevista*, não observada) para modelá-lo de forma justa.


---

## Interface gráfica

```bash
streamlit run app/app.py
```

Abre em `http://localhost:8501`. Cinco abas:

**Simulador** — escolha subsistema, data e clima nos controles laterais. Retorna
a carga prevista decomposta em *nível de base* (média do treino) e *resposta
climática* (quanto o clima e o calendário somam ou tiram), com um histograma
mostrando onde a previsão cai frente aos dias históricos da mesma época.

![Simulador](docs/app_simulador.png)

**Resposta térmica** — varre a temperatura mantendo o resto fixo e desenha a
curva de sensibilidade da região, sobreposta aos dias observados. É o gráfico
que mostra a curva em U do Sul e a subida do Sudeste acima de 22 °C.

![Resposta térmica](docs/app_resposta_termica.png)

**Projeção anual** — escolhe um ano e devolve a **carga média do ano em MWmed**
e a **energia em TWh**, por subsistema e para o SIN, com o perfil mensal. O
clima vem da climatologia (ano normal) ou do clima observado, quando existe.

![Projeção anual](docs/app_projecao_anual.png)

Backtest de 2025, projetando com o clima real e comparando com o observado:

| Região | Projetado (MWmed) | Observado | Erro |
|---|---|---|---|
| Norte | 7.671 | 8.312 | −7,7% |
| Nordeste | 12.963 | 13.267 | −2,3% |
| Sul | 13.448 | 13.804 | −2,6% |
| Sudeste/C-Oeste | 43.440 | 44.226 | −1,8% |
| SIN (modelo dedicado) | 77.448 | 79.609 | −2,7% |
| SIN (soma dos 4) | 77.522 | 79.609 | −2,6% |

**Como ler esse número.** A média anual é dominada pelo *patamar* de carga, não
pelo clima: projetar 2025 com o clima observado ou com a climatologia de 2024
deu resultados próximos (−2,7% e −1,8% no SIN), porque as anomalias de
temperatura se compensam ao longo de 365 dias. O clima é o que explica a
variação **diária** — embaralhá-lo piora o erro diário em 55–114% (fora o
Norte). Para o total do ano, quem manda é o crescimento da carga, que o modelo
não vê por construção.

O viés é sistematicamente negativo porque nenhuma carga entra como insumo e o
modelo foi treinado só em 2024: ele não tem como saber que 2025 cresceu.

**Prever a partir de dados meteorológicos do INMET.** A projeção anual aceita,
como fonte de clima, os dados medidos do INMET do ano — pela opção *"Dados
meteorológicos do INMET"* na interface ou por linha de comando:

```bash
python scripts/06_projetar_ano.py --ano 2026 --clima-inmet              # baixa se preciso
python scripts/06_projetar_ano.py --ano 2026 --clima-inmet --atualizar  # rebaixa (ano corrente)
```

Nenhuma carga do ano é lida. Os dias que o INMET ainda não publicou são
completados pela climatologia dos anos anteriores.

Teste fora da amostra em 2026 — modelo treinado em 2024, clima do INMET de
jan–nov/2026, comparado depois com a carga do ONS (334 dias):

| Região | Viés | Acurácia diária (100 − MAPE) |
|---|---|---|
| Sudeste/C-Oeste | −1,8% | 96,6% |
| Sul | −5,4% | 93,8% |
| Nordeste | −6,1% | 93,9% |
| Norte | −12,1% | 88,0% |
| SIN | −4,3% | 95,5% |

![Previsão vs. carga real em 2026](docs/previsao_vs_real_2026.png)

O viés cresce porque são dois anos de crescimento de carga que o modelo não
vê; retreinar com o ano mais recente o reduz sem usar carga como entrada.

**Previsão em lote** — envie um **CSV ou Excel** (`.xlsx`, `.xlsm`, `.xls`,
`.tsv`) e receba **exatamente os mesmos indicadores da projeção anual**: carga
média em MWmed, mínima, máxima, energia em TWh, fator de carga, decomposição
média entre nível de base e resposta climática, série diária, perfil mensal e
confronto com o observado quando o período já aconteceu. As duas abas usam o
mesmo bloco de resultado, então não divergem. Há arquivos de exemplo nos dois
formatos na própria aba.

A leitura é tolerante ao que uma planilha real traz:

| Variação | Tratamento |
|---|---|
| `;` como separador, vírgula decimal, latin-1 | Detectados automaticamente |
| Coluna `Região`, `Temperatura Média`, `Data`… | Mapeadas por lista de sinônimos |
| Região por extenso (`Nordeste`) ou sigla (`NE`) | Ambas aceitas |
| `Centro-Oeste` | Lido como `SE`, o subsistema do ONS a que pertence |
| Data `05/03/2026` | Interpretada como dia primeiro |
| Excel com várias abas | Seletor de planilha na interface |

Obrigatórias só a região e a data; qualquer variável de clima ausente usa a
mediana histórica da região. O **SIN** é aceito como região (`SIN`, `Brasil`,
`Nacional`, `Total`). Arquivo corrompido, protegido por senha ou com extensão
que não bate com o conteúdo produz mensagem explicando o problema.

**Arquivo que não cobre o período todo.** Marque *"Completar o período com a
climatologia histórica"* e escolha até quando prever. Os dias informados por
você são preservados; os demais recebem o clima típico da região naquele dia do
ano — mediana histórica suavizada por janela circular de 15 dias, para o
31/dez ser vizinho do 1/jan. A coluna `origem` marca cada linha como `arquivo`
ou `climatologia`, e o gráfico destaca os dias que vieram do seu arquivo.

Assim um arquivo com cinco dias de janeiro vira uma projeção do ano inteiro,
com resumo de carga média, mínima, máxima e energia total em TWh.

**Desempenho do modelo** — acurácia por região, métricas completas, teste de
contaminação e as séries de 2025.

![Desempenho do modelo](docs/app_desempenho.png)

A interface usa **apenas o modo `climatico`**: nenhum campo pede carga
observada, então não há como contaminar uma previsão feita por ela.

O Norte quase não responde ao clima — coerente com a carga industrial dominante.

---

## Estrutura

```
.
├── data/
│   ├── raw/{ons,inmet}/         baixado, imutável
│   ├── interim/                 cache do clima agregado
│   └── processed/               dataset_modelo.parquet
├── src/energia/
│   ├── config.py                caminhos, constantes, mapeamento de regiões
│   ├── coleta.py                download das fontes (ONS, INMET)
│   ├── clima.py                 INMET horário → diário por subsistema
│   ├── features.py              montagem do dataset, grupos de features
│   ├── modelo.py                ModeloClimatico
│   ├── avaliacao.py             métricas, baselines, teste de contaminação
│   └── previsao.py              API de previsão usada pela interface
├── app/app.py                   interface Streamlit
├── docs/                        imagens do README
├── .github/workflows/           CI (pytest em 3.12, 3.13 e 3.14)
├── scripts/                     01_coletar → 06_projetar_ano
├── tests/                       92 testes
├── modelos/                     .joblib por região
└── output/                      métricas, previsões, gráficos
```

---

## Como executar

Requer **Python 3.12 ou superior** — `numpy 2.5` não publica distribuição
para versões anteriores.

**Nenhum dado vem no repositório.** Ele guarda só o código; os ~195 MB de
dados brutos são baixados das fontes oficiais pelo `01_coletar.py`, que é a
única forma sancionada de obtê-los. Isso mantém o clone leve e garante que
todo mundo trabalhe sobre os arquivos originais do ONS e do INMET, sem
cópias intermediárias de procedência duvidosa.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/01_coletar.py           # baixa ~195 MB; ver detalhes abaixo
python scripts/02_construir_dataset.py
python scripts/03_treinar.py
python scripts/04_avaliar.py
python scripts/05_visualizar.py
python scripts/06_projetar_ano.py --ano 2026
python scripts/06_projetar_ano.py --ano 2025 --com-clima-observado   # backtest
python scripts/06_projetar_ano.py --ano 2026 --clima-inmet           # clima do INMET

streamlit run app/app.py               # interface gráfica
pytest                                 # 92 testes
```

### Coleta dos dados

`01_coletar.py` baixa as duas fontes e as deposita em `data/raw/`, que é
tratado como camada imutável — nada além do script escreve ali.

| Fonte | O que baixa | Tamanho | Destino |
|---|---|---|---|
| ONS | `CARGA_ENERGIA_<ano>.csv` — carga diária por subsistema | ~55 KB/ano | `data/raw/ons/` |
| INMET | `<ano>.zip` — séries horárias de todas as estações | ~90 MB/ano | `data/raw/inmet/` |

```bash
python scripts/01_coletar.py                       # anos padrão (2024 e 2025)
python scripts/01_coletar.py --anos 2022 2023 2024 2025    # mais histórico
```

O script é idempotente: arquivo já presente não é rebaixado. Use `--forcar`
para rebaixar mesmo assim.

**O que dá para apagar depois.** Concluída a coleta, `02_construir_dataset.py`
grava um cache agregado do clima em `data/interim/` (~300 KB). A partir daí os
CSVs extraídos do INMET (~750 MB) não são mais lidos e podem ser removidos —
os `.zip` bastam para reprocessar. Apenas `data/interim/` e `data/processed/`
são necessários para treinar, prever e rodar a interface.

**Reprocessar do zero:** `python scripts/02_construir_dataset.py --sem-cache`
(reextrai dos zips e reagrega o clima horário).

Outros anos: `python scripts/01_coletar.py --anos 2023 2024 2025`, depois
`03_treinar.py --ano-treino 2024` e `04_avaliar.py --ano-teste 2025`.

---

## Detalhes de processamento do INMET

- **Centro-Oeste → subsistema SE.** O INMET rotula pelas 5 macrorregiões do
  IBGE; o ONS opera 4 subsistemas, e o "Sudeste" do ONS é na verdade
  "Sudeste/Centro-Oeste". Sem esse mapeamento, 96 estações ficam órfãs e somem
  no merge.
- **Graus-dia por estação, não sobre a média regional.** Como `max(0, T − 22)`
  é não-linear, calculá-lo depois de promediar apagaria a contribuição das
  estações quentes — justamente o sinal que move o ar condicionado.
- **Deduplicação.** O INMET republica arquivos com o período no nome
  (`..._A_30-11-2025` e `..._A_31-12-2025`). Acumular downloads na mesma pasta
  duplica estações; a extração usa diretório limpo por ano.
- **Controle de qualidade.** Leituras fora de limites físicos viram NaN, e um
  dia só vale com pelo menos 18 horas de medição.

---

## Dados e o histórico do git

`data/` está no `.gitignore` — tudo é reprodutível via `01_coletar.py`.

O que fica em disco depois da coleta:

| Caminho | Tamanho | Precisa manter? |
|---|---|---|
| `data/raw/inmet/*.zip` | 186 MB | Sim — camada bruta; sem eles, reprocessar o clima exige novo download |
| `data/raw/ons/` | ~110 KB | Sim |
| `data/interim/clima_*.parquet` | 304 KB | Cache; regenerável a partir dos zips |
| `data/processed/` | 536 KB | Regenerável por `02_construir_dataset.py` |

Os CSVs extraídos do INMET (~750 MB) **não** são mantidos: `02_construir_dataset.py`
lê o cache em `data/interim/`. Para reprocessar do zero, rode `01_coletar.py`
(reextrai dos zips) e depois `02_construir_dataset.py --sem-cache`.

O diretório `dataset/` do projeto antigo (1,1 GB) foi removido da árvore, mas
**continua no histórico do git** — o pack ainda pesa ~258 MB. Tirá-lo do
histórico exigiria `git filter-repo`, que reescreve todos os commits e quebra
clones existentes; ficou deliberadamente de fora.

---

## Licença

MIT — veja [LICENSE](LICENSE).
