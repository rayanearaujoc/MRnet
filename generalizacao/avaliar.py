"""Etapa E4: avaliação no dataset externo sem retreinar (H1 e H2).

Compara, nos MESMOS exames do dataset externo:
    mrnet_<versão>   o modelo do MRNet do plano correspondente, sem retreinar, em cada versão da entrada
                     (KneeMRI: bruta, recortada, uniformizada; ver adaptador.py)
    proprio          o modelo treinado no próprio dataset externo (E3), na entrada em que foi treinado;
                     entre os candidatos treinados, o de maior AUC média no ajuste (regra fixada antes do teste)
    proprio_<x>      (fastMRI) os outros candidatos, avaliados como análise de sensibilidade

H1: queda de desempenho do MRNet fora de Stanford (mrnet_bruta x o mesmo modelo no MRNet, e x proprio).
H2: quanto a uniformização da entrada recupera (bruta -> recortada: geometria;
    recortada -> uniformizada: intensidade).

Métricas: AUC, acurácia e F1 (limiar 0,5) com IC 95% por bootstrap (2.000 reamostragens de exames)
e diferenças de AUC PAREADAS (as mesmas reamostragens para todos os modelos).

--subset todos avalia SÓ o modelo do MRNet em todos os volumes do dataset externo: ele nunca viu
nenhum rótulo desse dataset (e as versões da entrada foram escolhidas sem rótulos), então todos os
volumes são externos para ele; o modelo próprio fica de fora (foi treinado e escolhido em parte deles).
Isso dá intervalos de confiança mais estreitos para a queda (H1) e para a uniformização (H2).

O teste só é usado uma vez, no fim: rodar com --subset teste exige --confirmar-teste e deixa
registrado em teste_usado.txt quando foi avaliado.

Uso (na pasta do repositório):
    python generalizacao/avaliar.py --dataset kneemri --subset ajuste
    python generalizacao/avaliar.py --dataset kneemri --subset teste --confirmar-teste
    python generalizacao/avaliar.py --dataset kneemri --subset todos
    python generalizacao/avaliar.py --dataset fastmri --subset todos      (idem para ajuste e teste)

Saídas em generalizacao/saidas/e4_<dataset>/<subset>/:
    predicoes.csv        probabilidade de cada modelo por exame + rótulo
    metricas.csv         AUC, acurácia e F1 com IC 95% de cada modelo (+ referência no próprio MRNet)
    diferencas.csv       diferenças de AUC pareadas com IC 95% e p (bootstrap, bicaudal)
    extras.csv           AUC por subgrupo (KneeMRI: saudável x parcial, saudável x completa; em "todos",
                         também por subconjunto treino/ajuste/teste)
    roc.png              curvas ROC
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

PASTA = Path(__file__).resolve().parent
REPO = PASTA.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "treinamento"))

from modelo import ResNetLSTM  # noqa: E402

N_BOOT = 2000
LIMIAR = 0.5


# ==========================================================================
# Datasets externos
# ==========================================================================
def kneemri_dados(subset, versao):
    from adaptador import KneeMRIDataset
    from kneemri import carregar_metadados
    return KneeMRIDataset(carregar_metadados(), None if subset == "todos" else subset, versao=versao)


def kneemri_extras(meta_subset, preds, y):
    """AUC de cada modelo separando o grau da ruptura (os dois contra os saudáveis)."""
    grau = meta_subset["aclDiagnosis"].to_numpy()
    linhas = []
    for nome, p in preds.items():
        for g, rotulo in [(1, "saudável x parcial"), (2, "saudável x completa")]:
            m = (grau == 0) | (grau == g)
            linhas.append({"modelo": nome, "tarefa": "LCA", "subgrupo": rotulo, "n_positivos": int((grau == g).sum()),
                           "auc": roc_auc_score(y[m, 0], p[m, 0])})
        if meta_subset["subset"].nunique() > 1:  # avaliação em todos os volumes: AUC de cada subconjunto
            for sub in ["treino", "ajuste", "teste"]:
                m = (meta_subset["subset"] == sub).to_numpy()
                linhas.append({"modelo": nome, "tarefa": "LCA", "subgrupo": f"subconjunto {sub}",
                               "n_positivos": int(y[m, 0].sum()), "auc": roc_auc_score(y[m, 0], p[m, 0])})
    return pd.DataFrame(linhas)


def fastmri_dados(subset, versao):
    from adaptador_fastmri import FastMRIDataset
    from fastmri import carregar_metadados
    return FastMRIDataset(carregar_metadados(), None if subset == "todos" else subset, versao=versao)


def fastmri_extras(meta_subset, preds, y):
    """AUC por aquisição (PD x PD com supressão de gordura) e do LCA incluindo lesões de grau baixo."""
    tarefas = ["anormal", "LCA", "menisco"]
    acq = meta_subset["acquisition"].to_numpy()
    y_baixo = meta_subset["lca_com_baixo"].to_numpy()
    linhas = []

    def auc_em(nome, p, m, subgrupo):
        for j, t in enumerate(tarefas):
            if len(np.unique(y[m, j])) == 2:
                linhas.append({"modelo": nome, "tarefa": t, "subgrupo": subgrupo,
                               "n_positivos": int(y[m, j].sum()), "auc": roc_auc_score(y[m, j], p[m, j])})

    for nome, p in preds.items():
        for a in ["CORPD_FBK", "CORPDFS_FBK"]:
            auc_em(nome, p, acq == a, a)
        linhas.append({"modelo": nome, "tarefa": "LCA", "subgrupo": "LCA incluindo grau baixo",
                       "n_positivos": int(y_baixo.sum()), "auc": roc_auc_score(y_baixo, p[:, 1])})
        if meta_subset["subset"].nunique() > 1:
            for sub in ["treino", "ajuste", "teste"]:
                auc_em(nome, p, (meta_subset["subset"] == sub).to_numpy(), f"subconjunto {sub}")
    return pd.DataFrame(linhas)


DATASETS = {
    "kneemri": {
        "dados": kneemri_dados, "extras": kneemri_extras,
        "plano": "sagittal", "tarefas": ["LCA"], "saidas_mrnet": [1],  # índice do LCA nas saídas do MRNet
        "versoes": ["bruta", "recortada", "uniformizada"], "id": "volumeFilename",
        "candidatos_proprio": ["kneemri_proprio", "kneemri_proprio_recorte", "kneemri_proprio_recorte_congelada"],
    },
    "fastmri": {
        "dados": fastmri_dados, "extras": fastmri_extras,
        "plano": "coronal", "tarefas": ["anormal", "LCA", "menisco"], "saidas_mrnet": [0, 1, 2],
        "versoes": ["bruta", "uniformizada"], "id": "file",
        "candidatos_proprio": ["fastmri_proprio", "fastmri_proprio_congelada"],
        # decisão D3 do grupo: avaliar os dois candidatos; o escolhido no ajuste é o principal ("proprio"),
        # o outro entra como sensibilidade ("proprio_congelada"), sem trocar o principal depois do teste
        "avaliar_todos_proprios": True,
    },
}


def escolher_proprio(cfg):
    """Regra fixada antes do teste: entre os modelos próprios treinados, o de maior AUC média no ajuste."""
    aucs = {}
    for nome in cfg["candidatos_proprio"]:
        arq = PASTA / "saidas" / nome / "metricas_finais.csv"
        if arq.exists():
            m = pd.read_csv(arq)
            aucs[nome] = float(m.loc[(m["conjunto"] == "ajuste") & (m["tarefa"] == "média"), "auc"].iloc[0])
    if not aucs:
        raise FileNotFoundError(f"nenhum modelo próprio treinado entre {cfg['candidatos_proprio']}")
    melhor = max(aucs, key=aucs.get)
    return PASTA / "saidas" / melhor / "melhor_modelo.pt", melhor, aucs


def nome_sensibilidade(nome):
    """fastmri_proprio_congelada -> proprio_congelada (candidato não escolhido, avaliado como sensibilidade)."""
    return "proprio_" + nome.split("_proprio_")[-1] if "_proprio_" in nome else f"proprio_{nome}"


TAREFAS_MRNET = ["anormal", "LCA", "menisco"]


# ==========================================================================
# Predição
# ==========================================================================
@torch.no_grad()
def prever(modelo, ds, dispositivo, batch=4, workers=4, desc=""):
    """Probabilidades (N, saídas) e rótulos de todos os exames do dataset."""
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                    pin_memory=dispositivo.type == "cuda")
    probs, rotulos, t0 = [], [], time.time()
    for x, y in dl:
        with torch.autocast(dispositivo.type, dtype=torch.float16, enabled=dispositivo.type == "cuda"):
            logits = modelo(x.to(dispositivo, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        rotulos.append(y.numpy())
    print(f"   {desc}: {len(ds)} exames em {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(probs), np.concatenate(rotulos)


# ==========================================================================
# Métricas com bootstrap
# ==========================================================================
def _metricas(y, p):
    pred = (p >= LIMIAR).astype(int)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return {"auc": auc, "acuracia": accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0)}


def reamostragens(y, n=N_BOOT, semente=0):
    """Índices das reamostragens (com reposição), as mesmas para todos os modelos (pareadas).

    Reamostragens em que alguma tarefa fica sem as duas classes são descartadas (sem AUC).
    """
    y = y.reshape(len(y), -1)
    rng = np.random.RandomState(semente)
    idx = []
    while len(idx) < n:
        i = rng.randint(0, len(y), len(y))
        if all(len(np.unique(y[i, j])) == 2 for j in range(y.shape[1])):
            idx.append(i)
    return idx


def tabela_metricas(y, preds, tarefas, idx_boot):
    """Uma linha por modelo e tarefa; com mais de uma tarefa, também a "média" (a métrica do MRNet)."""
    linhas = []
    for nome, p in preds.items():
        pontos = [_metricas(y[:, j], p[:, j]) for j in range(len(tarefas))]
        boots = [pd.DataFrame([_metricas(y[i, j], p[i, j]) for i in idx_boot]) for j in range(len(tarefas))]
        itens = [(t, pontos[j], boots[j], int(y[:, j].sum())) for j, t in enumerate(tarefas)]
        if len(tarefas) > 1:
            media = {m: float(np.mean([pt[m] for pt in pontos])) for m in ["auc", "acuracia", "f1"]}
            itens.append(("média", media, sum(boots) / len(boots), np.nan))
        for tarefa, ponto, boot, positivos in itens:
            linha = {"modelo": nome, "tarefa": tarefa, "n": len(y), "positivos": positivos}
            for m in ["auc", "acuracia", "f1"]:
                lo, hi = np.nanpercentile(boot[m], [2.5, 97.5])
                linha.update({m: ponto[m], f"{m}_ic_inf": lo, f"{m}_ic_sup": hi})
            linhas.append(linha)
    return pd.DataFrame(linhas)


def tabela_diferencas(y, preds, tarefas, pares, idx_boot):
    """Diferença de AUC (a - b) com IC 95% e p bicaudal, nas mesmas reamostragens."""
    linhas = []
    for a, b, significado in pares:
        if a not in preds or b not in preds:
            continue
        difs = [roc_auc_score(y[:, j], preds[a][:, j]) - roc_auc_score(y[:, j], preds[b][:, j])
                for j in range(len(tarefas))]
        boots = [np.array([roc_auc_score(y[i, j], preds[a][i, j]) - roc_auc_score(y[i, j], preds[b][i, j])
                           for i in idx_boot]) for j in range(len(tarefas))]
        itens = list(zip(tarefas, difs, boots))
        if len(tarefas) > 1:
            itens.append(("média", float(np.mean(difs)), np.mean(boots, axis=0)))
        for tarefa, dif, boot in itens:
            p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            linhas.append({"comparacao": f"{a} - {b}", "significado": significado, "tarefa": tarefa,
                           "dif_auc": dif, "ic_inf": lo, "ic_sup": hi, "p_bootstrap": p})
    return pd.DataFrame(linhas)


def referencia_mrnet(plano, tarefas, saidas_mrnet):
    """O MESMO modelo no próprio MRNet (validação oficial): o ponto de partida da queda da H1."""
    arq = REPO / "treinamento" / "saidas" / plano / "predicoes_valid_oficial.csv"
    if not arq.exists():
        return None
    df = pd.read_csv(arq)
    nomes = [TAREFAS_MRNET[k] for k in saidas_mrnet]
    y = df[[f"y_{t}" for t in nomes]].to_numpy()
    p = df[[f"p_{t}" for t in nomes]].to_numpy()
    tab = tabela_metricas(y, {f"mrnet no próprio MRNet ({plano}, validação oficial)": p}, tarefas,
                          reamostragens(y))
    return tab


# ==========================================================================
# Execução
# ==========================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--subset", required=True, choices=["ajuste", "teste", "todos"])
    p.add_argument("--confirmar-teste", action="store_true", help="obrigatório para avaliar no teste")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--saida", default=str(PASTA / "saidas"))
    args = p.parse_args()
    if args.subset == "teste" and not args.confirmar_teste:
        sys.exit("O teste é usado uma única vez, no fim. Se é a hora, rode de novo com --confirmar-teste.")

    cfg = DATASETS[args.dataset]
    tarefas = cfg["tarefas"]
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saida = Path(args.saida) / f"e4_{args.dataset}" / args.subset
    saida.mkdir(parents=True, exist_ok=True)

    print(f"E4 | {args.dataset} | {args.subset} | modelo do MRNet: {cfg['plano']} | tarefas {tarefas}")
    mrnet = ResNetLSTM.carregar(REPO / "treinamento" / "saidas" / cfg["plano"] / "melhor_modelo.pt", dispositivo)
    preds, y, ids = {}, None, None
    for versao in cfg["versoes"]:
        ds = cfg["dados"](args.subset, versao)
        prob, rot = prever(mrnet, ds, dispositivo, args.batch, args.workers, f"mrnet_{versao}")
        preds[f"mrnet_{versao}"] = prob[:, cfg["saidas_mrnet"]]
        y = rot if y is None else y
        assert np.array_equal(y, rot), "a ordem dos exames mudou entre as versões"
        ids = ds.df[cfg["id"]].to_numpy()
        meta_subset = ds.df

    if args.subset != "todos":  # o modelo próprio viu o treino e foi escolhido no ajuste
        caminho, escolhido, aucs = escolher_proprio(cfg)
        resumo = ", ".join(f"{k} {v:.3f}" for k, v in aucs.items())
        print(f"   modelo próprio: {escolhido} (AUC média no ajuste: {resumo})")
        (saida / "modelo_proprio.txt").write_text(f"escolhido: {escolhido}\nAUC média no ajuste: {resumo}\n",
                                                  encoding="utf-8")
        modelos = {"proprio": escolhido}
        if cfg.get("avaliar_todos_proprios"):
            modelos.update({nome_sensibilidade(n): n for n in aucs if n != escolhido})
        for chave, nome in modelos.items():
            caminho = PASTA / "saidas" / nome / "melhor_modelo.pt"
            ckpt = torch.load(caminho, map_location="cpu", weights_only=True)
            proprio = ResNetLSTM.carregar(caminho, dispositivo)
            ds = cfg["dados"](args.subset, ckpt["versao"])
            prob, rot = prever(proprio, ds, dispositivo, args.batch, args.workers, f"{chave} = {nome} ({ckpt['versao']})")
            assert np.array_equal(y, rot)
            preds[chave] = prob
            del proprio
    del mrnet
    torch.cuda.empty_cache()

    # Predições
    tab_pred = pd.DataFrame({cfg["id"]: ids})
    for j, t in enumerate(tarefas):
        tab_pred[f"y_{t}"] = y[:, j].astype(int)
        for nome, pr in preds.items():
            tab_pred[f"p_{t}_{nome}"] = pr[:, j]
    tab_pred.to_csv(saida / "predicoes.csv", index=False)

    # Métricas
    print("Bootstrap (2.000 reamostragens pareadas)...")
    idx_boot = reamostragens(y)
    metricas = tabela_metricas(y, preds, tarefas, idx_boot)
    ref = referencia_mrnet(cfg["plano"], tarefas, cfg["saidas_mrnet"])
    if ref is not None:
        metricas = pd.concat([ref, metricas], ignore_index=True)
    metricas.round(4).to_csv(saida / "metricas.csv", index=False)

    v = cfg["versoes"]
    pares = [("proprio", f"mrnet_{v[0]}", "H1: treinar no próprio hospital x levar o MRNet como está")]
    pares += [(f"mrnet_{b}", f"mrnet_{a}", f"H2: efeito de {a} -> {b}") for a, b in zip(v[:-1], v[1:])]
    if len(v) > 2:
        pares += [(f"mrnet_{v[-1]}", f"mrnet_{v[0]}", "H2: efeito total da uniformização")]
    pares += [("proprio", f"mrnet_{v[-1]}", "distância que a uniformização não fecha")]
    for alt in [k for k in preds if k.startswith("proprio_")]:  # sensibilidade: o outro candidato
        pares += [(alt, f"mrnet_{v[0]}", "H1 (sensibilidade): outro candidato do modelo próprio x MRNet"),
                  ("proprio", alt, "candidato escolhido x outro candidato")]
    difs = tabela_diferencas(y, preds, tarefas, pares, idx_boot)
    difs.round(4).to_csv(saida / "diferencas.csv", index=False)
    extras = cfg["extras"](meta_subset, preds, y)
    extras.round(4).to_csv(saida / "extras.csv", index=False)

    # Curvas ROC
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(tarefas), figsize=(5.2 * len(tarefas), 4.8), squeeze=False)
    for j, (ax, t) in enumerate(zip(axs[0], tarefas)):
        for nome, pr in preds.items():
            fpr, tpr, _ = roc_curve(y[:, j], pr[:, j])
            ax.plot(fpr, tpr, lw=1.8, ls="--" if nome.startswith("proprio") else "-",
                    label=f"{nome} (AUC {roc_auc_score(y[:, j], pr[:, j]):.3f})")
        ax.plot([0, 1], [0, 1], color="0.7", lw=0.8)
        ax.set_title(f"{args.dataset} {args.subset}: {t} ({int(y[:, j].sum())} positivos de {len(y)})")
        ax.set_xlabel("1 - especificidade")
        ax.set_ylabel("sensibilidade")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(saida / "roc.png", dpi=130)
    plt.close(fig)

    if args.subset == "teste":
        with open(saida / "teste_usado.txt", "a", encoding="utf-8") as f:
            f.write(f"teste avaliado em {datetime.now():%Y-%m-%d %H:%M}\n")

    pd.set_option("display.width", 200)
    cols = ["modelo", "tarefa", "auc", "auc_ic_inf", "auc_ic_sup", "acuracia", "f1"]
    print("\nMétricas (limiar 0,5 para acurácia e F1):\n" + metricas[cols].round(3).to_string(index=False))
    print("\nDiferenças de AUC pareadas:\n"
          + difs[["comparacao", "tarefa", "dif_auc", "ic_inf", "ic_sup", "p_bootstrap"]].round(3).to_string(index=False))
    print("\nPor subgrupo:\n" + extras.round(3).to_string(index=False))
    print(f"\nSaídas em {saida}")


if __name__ == "__main__":
    main()
