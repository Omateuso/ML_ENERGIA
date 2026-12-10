"""Avalia o modelo climatico no ano de teste, contra baselines, com teste de contaminacao.

Nem o modelo nem os baselines leem qualquer carga do ano de teste, e o modelo
tambem nao le a carga do ano anterior como entrada: so clima e calendario.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

import _caminho  # noqa: F401
from energia.avaliacao import baselines, metricas, teste_contaminacao
from energia.config import (ANO_TESTE, ANO_TREINO, MODELOS, NOMES_REGIOES,
                            PROCESSADO, SAIDA, SIN, SUBSISTEMAS,
                            garantir_diretorios)
from energia.features import ALVO, CALENDARIO, CLIMA

GRUPOS = {"clima": CLIMA, "calendario": CALENDARIO}


def main(ano_treino: int, ano_teste: int) -> None:
    garantir_diretorios()
    df = pd.read_parquet(PROCESSADO / "dataset_modelo.parquet")
    treino_todo = df[df["ano"] == ano_treino]
    teste_todo = df[df["ano"] == ano_teste]

    linhas, contaminacao, series = [], [], []

    for sigla, nome in NOMES_REGIOES.items():
        treino = treino_todo[treino_todo["id_subsistema"] == sigla]
        teste = (teste_todo[teste_todo["id_subsistema"] == sigla]
                 .sort_values("din_instante").reset_index(drop=True))
        if teste.empty:
            continue

        base = baselines(treino, teste)
        for bnome, bpred in base.items():
            linhas.append({"regiao": nome, "modo": f"[baseline] {bnome}",
                           **metricas(teste[ALVO], bpred)})

        s = teste[["din_instante", "id_subsistema", ALVO]].copy()
        s["regiao"] = nome
        s["baseline_climatologia"] = base["climatologia"]

        cam = MODELOS / f"climatico_{sigla}.joblib"
        if cam.exists():
            m = joblib.load(cam)["modelo"]
            p = m.predict(teste)
            s["previsao_climatico"] = p
            linhas.append({"regiao": nome, "modo": "climatico",
                           **metricas(teste[ALVO], p),
                           "vies_%": (p.mean() / teste[ALVO].mean() - 1) * 100})
            c = teste_contaminacao(m, teste, GRUPOS)
            c.insert(0, "regiao", nome)
            contaminacao.append(c)
        series.append(s)

    serie = pd.concat(series, ignore_index=True)

    # Modelo dedicado ao SIN vs. somar as previsoes dos quatro subsistemas.
    # Vale medir: no agregado os erros regionais podem se cancelar.
    partes = serie[serie["id_subsistema"].isin(SUBSISTEMAS)]
    real_sin = serie[serie["id_subsistema"] == SIN].set_index("din_instante")[ALVO]
    if "previsao_climatico" in partes.columns and not real_sin.empty:
        dias_completos = (partes.groupby("din_instante")["id_subsistema"].nunique()
                          == len(SUBSISTEMAS))
        soma = partes.groupby("din_instante")["previsao_climatico"].sum()[dias_completos]
        real = real_sin.reindex(soma.index)
        linhas.append({"regiao": NOMES_REGIOES[SIN], "modo": "climatico (soma dos 4)",
                       **metricas(real, soma),
                       "vies_%": (soma.mean() / real.mean() - 1) * 100})

    res = pd.DataFrame(linhas)
    cont = pd.concat(contaminacao, ignore_index=True) if contaminacao else pd.DataFrame()

    SAIDA.mkdir(parents=True, exist_ok=True)
    res.to_csv(SAIDA / "metricas.csv", index=False)
    cont.to_csv(SAIDA / "teste_contaminacao.csv", index=False)
    serie.to_csv(SAIDA / f"previsoes_{ano_teste}.csv", index=False)

    fmt = lambda x: f"{x:,.1f}" if isinstance(x, float) else str(x)
    pd.set_option("display.width", 200, "display.max_columns", 30)

    print(f"\n{'=' * 80}")
    print(f"DESEMPENHO EM {ano_teste} (treino em {ano_treino}) - MWmed")
    print("Ganho medido contra o melhor baseline (nenhum le carga do ano de teste).")
    print("=" * 80)
    for nome in res["regiao"].unique():
        r = res[res["regiao"] == nome].copy()
        eh_base = r["modo"].str.startswith("[baseline]")
        ref = r.loc[eh_base, "mae"].min()
        r["ganho_%"] = np.where(eh_base, np.nan, (1 - r["mae"] / ref) * 100)
        print(f"\n--- {nome} ---")
        print(r[["modo", "mae", "rmse", "mape", "r2", "vies_%", "ganho_%"]]
              .to_string(index=False, float_format=fmt, na_rep="-"))

    if not cont.empty:
        print(f"\n{'=' * 80}")
        print("TESTE DE CONTAMINACAO - quanto o erro piora ao embaralhar cada grupo")
        print("Clima com piora alta = a previsao esta mesmo apoiada no clima.")
        print("=" * 80)
        piv = cont.pivot_table(index="regiao", columns="grupo", values="piora_%")
        print(piv.to_string(float_format=lambda x: f"{x:+.1f}%"))

    print(f"\nArquivos salvos em {SAIDA}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ano-treino", type=int, default=ANO_TREINO)
    p.add_argument("--ano-teste", type=int, default=ANO_TESTE)
    a = p.parse_args()
    main(a.ano_treino, a.ano_teste)
