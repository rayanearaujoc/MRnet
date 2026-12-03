"""Etapa E1 do estudo de generalização: descrever os datasets e a mudança de domínio.

Compara o plano sagital do MRNet (onde o modelo foi treinado) com o KneeMRI (dataset externo).

Uso (na pasta do repositório, depois de `python generalizacao/kneemri.py extrair` e `dividir`):
    python generalizacao/explorar.py

Saídas em generalizacao/resultados/:
    tabelas/datasets.csv             origem, aquisição, geometria, intensidade e rótulos de cada dataset
    tabelas/kneemri_divisao.csv      volumes por subconjunto e grau da lesão do LCA
    figuras/e1_01_exemplos.png       fatias dos dois datasets, saudáveis e com ruptura
    figuras/e1_02_intensidade.png    histogramas de intensidade, brutos e depois da normalização do modelo
    figuras/e1_03_geometria.png      nº de fatias por exame
    figuras/e1_04_orientacao.png     joelhos esquerdo e direito do KneeMRI ao lado do MRNet
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PASTA = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA.parent))

from kneemri import carregar_metadados, carregar_volume, pasta_volumes  # noqa: E402
from preprocessamento import carregar_exames, normalizar_intensidade, root_dados  # noqa: E402

BINS = np.linspace(0, 1, 65)


def volume_mrnet(r, plano="sagittal"):
    return np.load(root_dados() / r["split"] / plano / f"{int(r['id']):04d}.npy")


def volume_kneemri(r):
    return carregar_volume(pasta_volumes() / r["volumeFilename"])


def fatia_central(vol):
    return vol[vol.shape[0] // 2]


def perfil_intensidade(vol):
    """Histograma normalizado (densidade) da intensidade depois da normalização do modelo."""
    h, _ = np.histogram(normalizar_intensidade(vol), bins=BINS, density=True)
    return h


def estatisticas(vol):
    """Resumo de um volume, para não precisar guardar todos na memória."""
    return {"fatias": vol.shape[0], "altura": vol.shape[1], "largura": vol.shape[2], "tipo": str(vol.dtype),
            "max": int(vol.max()), "p99": float(np.percentile(vol, 99))}


def descrever(nome, est, rotulo_lca, extras):
    est = pd.DataFrame(est)
    matriz = est[["altura", "largura"]].drop_duplicates()
    return {
        "dataset": nome, **extras,
        "volumes": len(rotulo_lca),
        "matriz": f"{matriz.iloc[0, 0]}x{matriz.iloc[0, 1]}" if len(matriz) == 1 else "variável",
        "fatias_min": int(est["fatias"].min()), "fatias_mediana": float(est["fatias"].median()),
        "fatias_max": int(est["fatias"].max()),
        "tipo": "/".join(est["tipo"].unique()),
        "intensidade_max": int(est["max"].max()),
        "intensidade_p99_mediana": float(est["p99"].median()),
        "LCA_ruptura_%": round(100 * float(np.mean(rotulo_lca)), 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--amostra", type=int, default=150, help="exames por dataset nos histogramas")
    p.add_argument("--saida", default=str(PASTA / "resultados"))
    p.add_argument("--semente", type=int, default=0)
    args = p.parse_args()
    saida = Path(args.saida)
    (saida / "tabelas").mkdir(parents=True, exist_ok=True)
    (saida / "figuras").mkdir(parents=True, exist_ok=True)

    mrnet = carregar_exames()
    kmri = carregar_metadados()
    assert "subset" in kmri, "rode antes: python generalizacao/kneemri.py dividir"

    # ---------------- Tabelas ----------------
    rng = np.random.RandomState(args.semente)
    idx_m = set(rng.choice(len(mrnet), min(args.amostra, len(mrnet)), replace=False))
    idx_k = set(rng.choice(len(kmri), min(args.amostra, len(kmri)), replace=False))
    print("Lendo todos os volumes do KneeMRI e o plano sagital do MRNet...")
    est_m, est_k, vols_m, vols_k = [], [], [], []  # vols_*: só a amostra dos histogramas
    for i, (_, r) in enumerate(mrnet.iterrows()):
        vol = volume_mrnet(r)
        est_m.append(estatisticas(vol))
        if i in idx_m:
            vols_m.append(vol)
    for i, (_, r) in enumerate(kmri.iterrows()):
        vol = volume_kneemri(r)
        est_k.append(estatisticas(vol))
        if i in idx_k:
            vols_k.append(vol)
    tabela = pd.DataFrame([
        descrever("MRNet (sagital)", est_m, mrnet["acl"],
                  {"origem": "Stanford, EUA", "aquisicao": "sagital T2, GE 1,5/3 T"}),
        descrever("KneeMRI", est_k, kmri["lca"],
                  {"origem": "Rijeka, Croácia", "aquisicao": "sagital PD com supressão de gordura, Siemens 1,5 T"}),
    ]).set_index("dataset")
    tabela.to_csv(saida / "tabelas" / "datasets.csv")
    divisao = pd.crosstab(kmri["subset"], kmri["grau"], margins=True, margins_name="total")
    divisao.to_csv(saida / "tabelas" / "kneemri_divisao.csv")
    print(tabela.T.to_string())
    print("\nKneeMRI por subconjunto e grau:\n" + divisao.to_string())

    # ---------------- Figura 1: exemplos ----------------
    def sorteia(df, cond):
        return df[cond].iloc[rng.randint(cond.sum())]

    exemplos = [
        ("MRNet: LCA íntegro", volume_mrnet(sorteia(mrnet, mrnet["acl"] == 0)), None),
        ("MRNet: LCA rompido", volume_mrnet(sorteia(mrnet, mrnet["acl"] == 1)), None),
        ("MRNet: LCA rompido", volume_mrnet(sorteia(mrnet, mrnet["acl"] == 1)), None),
    ]
    for grau, titulo in [(0, "saudável"), (1, "ruptura parcial"), (2, "ruptura completa")]:
        r = sorteia(kmri, kmri["aclDiagnosis"] == grau)
        exemplos.append((f"KneeMRI: {titulo}", volume_kneemri(r), r))
    fig, axs = plt.subplots(2, 3, figsize=(12, 8.5))
    for ax, (titulo, vol, r) in zip(axs.flat, exemplos):
        # no KneeMRI, a fatia do meio da ROI anotada (onde está o LCA); no MRNet, a fatia central
        z = int(r["roiZ"] + r["roiDepth"] // 2) if r is not None else vol.shape[0] // 2
        ax.imshow(vol[min(z, vol.shape[0] - 1)], cmap="gray")
        ax.set_title(f"{titulo}\n{vol.shape[0]} fatias, {vol.shape[1]}x{vol.shape[2]}, {vol.dtype}", fontsize=10)
        if r is not None:
            ax.add_patch(plt.Rectangle((r["roiX"], r["roiY"]), r["roiWidth"], r["roiHeight"],
                                       fill=False, ec="tab:orange", lw=1.2))
        ax.axis("off")
    fig.suptitle("Plano sagital: MRNet (T2) x KneeMRI (PD com supressão de gordura). Laranja: ROI do LCA anotada")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(saida / "figuras" / "e1_01_exemplos.png", dpi=130)
    plt.close(fig)

    # ---------------- Figura 2: intensidade ----------------
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, vols, nome, cor, faixa in [(axs[0], vols_m, "MRNet (sagital)", "tab:blue", 256),
                                       (axs[1], vols_k, "KneeMRI", "tab:orange", 4096)]:
        for vol in vols[:40]:
            h, b = np.histogram(vol, bins=128, range=(0, np.percentile(vol, 99.9)), density=True)
            ax.plot(b[:-1], h, color=cor, alpha=0.15, lw=0.8)
        ax.set_title(f"{nome}: intensidade bruta (40 exames)")
        ax.set_xlabel(f"valor do pixel ({'8' if faixa == 256 else '12'} bits)")
        ax.set_yscale("log")
    for vols, nome, cor in [(vols_m, "MRNet (sagital)", "tab:blue"), (vols_k, "KneeMRI", "tab:orange")]:
        perfis = np.array([perfil_intensidade(vol) for vol in vols])
        centro = (BINS[:-1] + BINS[1:]) / 2
        axs[2].plot(centro, np.median(perfis, 0), color=cor, lw=2, label=nome)
        axs[2].fill_between(centro, *np.percentile(perfis, [10, 90], axis=0), color=cor, alpha=0.2)
    axs[2].set_title("Após a normalização do modelo\n(mediana e faixa 10–90%)")
    axs[2].set_xlabel("intensidade normalizada [0, 1]")
    axs[2].set_yscale("log")
    axs[2].legend()
    fig.tight_layout()
    fig.savefig(saida / "figuras" / "e1_02_intensidade.png", dpi=130)
    plt.close(fig)

    # ---------------- Figura 3: geometria ----------------
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist([e["fatias"] for e in est_m], bins=range(10, 66, 2), alpha=0.6, density=True, label="MRNet (sagital)")
    ax.hist([e["fatias"] for e in est_k], bins=range(10, 66, 2), alpha=0.6, density=True, label="KneeMRI")
    ax.axvline(32, color="k", ls="--", lw=1, label="32 (entrada do modelo)")
    ax.set_xlabel("nº de fatias do exame")
    ax.set_ylabel("proporção de exames")
    ax.legend()
    fig.tight_layout()
    fig.savefig(saida / "figuras" / "e1_03_geometria.png", dpi=130)
    plt.close(fig)

    # ---------------- Figura 4: orientação ----------------
    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    paineis = [("MRNet", volume_mrnet(mrnet.iloc[rng.randint(len(mrnet))]))]
    paineis += [("MRNet", volume_mrnet(mrnet.iloc[rng.randint(len(mrnet))]))]
    for lado in [0, 1]:
        r = sorteia(kmri, kmri["kneeLR"] == lado)
        paineis.append((f"KneeMRI kneeLR={lado}", volume_kneemri(r)))
    for ax, (titulo, vol) in zip(axs, paineis):
        ax.imshow(fatia_central(vol), cmap="gray")
        ax.set_title(titulo)
        ax.axis("off")
    fig.suptitle("Orientação da fatia central: a frente do joelho deve ficar do mesmo lado nos dois datasets")
    fig.tight_layout()
    fig.savefig(saida / "figuras" / "e1_04_orientacao.png", dpi=110)
    plt.close(fig)
    print(f"\nTabelas e figuras em {saida}")


if __name__ == "__main__":
    main()
