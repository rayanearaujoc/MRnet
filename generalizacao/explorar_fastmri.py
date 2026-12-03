"""Etapa E1 (fastMRI+): descrever o terceiro dataset e a mudança de domínio em relação ao MRNet.

Compara o plano CORONAL do MRNet (o modelo usado na transferência para o fastMRI) com o fastMRI+.
Usa os volumes já convertidos (rode de novo depois de converter o train para atualizar tudo).

Uso (na pasta do repositório, depois de `python generalizacao/fastmri.py converter` e `rotulos`):
    python generalizacao/explorar_fastmri.py

Saídas em generalizacao/resultados/:
    tabelas/datasets.csv             acrescenta as linhas "MRNet (coronal)" e "fastMRI+"
    tabelas/fastmri_rotulos.csv      prevalência das 3 tarefas por aquisição (e por subconjunto, se houver)
    figuras/e1f_01_exemplos.png      MRNet coronal x fastMRI+ (PD e PD-FS), com as caixas do fastMRI+
    figuras/e1f_02_intensidade.png   histogramas de intensidade, brutos e depois da normalização do modelo
    figuras/e1f_03_geometria.png     nº de fatias por exame
    figuras/e1f_04_orientacao.png    atlas de bordas: MRNet, fastMRI como gravado e invertido
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PASTA = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA.parent))

from adaptador_fastmri import orientar, testar_orientacao, volumes_mrnet_coronal  # noqa: E402
from fastmri import TAREFAS, carregar_metadados, carregar_volume, pasta_volumes, root_fastmri  # noqa: E402
from preprocessamento import carregar_exames, normalizar_intensidade, root_dados  # noqa: E402

SAIDA = PASTA / "resultados"
BINS = np.linspace(0, 1, 65)
ROTULO_EXEMPLO = {"lca": "Ligament - ACL High Grade Sprain", "menisco": "Meniscus Tear"}


def volume_mrnet(r):
    return np.load(root_dados() / r["split"] / "coronal" / f"{int(r['id']):04d}.npy")


def volume_fastmri(r):
    return carregar_volume(pasta_volumes() / f"{r['file']}.npy")


def perfil(vol):
    return np.histogram(normalizar_intensidade(vol), bins=BINS, density=True)[0]


def linha_tabela(nome, fatias, matriz, tipo, prevalencias, extras):
    return {"dataset": nome, **extras, "volumes": len(fatias), "matriz": matriz,
            "fatias_min": int(np.min(fatias)), "fatias_mediana": float(np.median(fatias)),
            "fatias_max": int(np.max(fatias)), "tipo": tipo,
            **{f"{t}_%": round(100 * float(np.mean(v)), 1) for t, v in prevalencias.items()}}


def main():
    (SAIDA / "tabelas").mkdir(parents=True, exist_ok=True)
    (SAIDA / "figuras").mkdir(parents=True, exist_ok=True)
    mrnet = carregar_exames()
    fm = carregar_metadados()
    anot = pd.read_csv(root_fastmri() / "anotacoes" / "knee.csv")
    print(f"fastMRI+: {len(fm)} volumes convertidos e rotulados, {fm['patient_id'].nunique()} pacientes")

    # ---------------- Tabelas ----------------
    linhas = [
        linha_tabela("MRNet (coronal)", mrnet["fatias_coronal"], "256x256", "uint8",
                     {"anormal": mrnet["abnormal"], "LCA_ruptura": mrnet["acl"], "menisco": mrnet["meniscus"]},
                     {"origem": "Stanford, EUA", "aquisicao": "coronal T1, GE 1,5/3 T"}),
        linha_tabela("fastMRI+ (coronal)", fm["fatias"], "320x320", "float16 (de float32)",
                     {"anormal": fm["anormal"], "LCA_ruptura": fm["lca"], "menisco": fm["menisco"]},
                     {"origem": "NYU Langone, EUA",
                      "aquisicao": "coronal PD e PD com supressão de gordura, Siemens 1,5/3 T"}),
    ]
    arq = SAIDA / "tabelas" / "datasets.csv"
    tabela = pd.read_csv(arq, index_col="dataset") if arq.exists() else pd.DataFrame()
    novas = pd.DataFrame(linhas).set_index("dataset")
    tabela = pd.concat([tabela.drop(index=novas.index, errors="ignore"), novas])
    tabela.to_csv(arq)
    print(tabela.T.to_string())

    grupos = ["acquisition"] + (["subset"] if "subset" in fm else [])
    rot = []
    for g in grupos:
        t = fm.groupby(g)[TAREFAS + ["lca_com_baixo"]].mean().mul(100).round(1)
        t.insert(0, "volumes", fm.groupby(g).size())
        t.insert(1, "pacientes", fm.groupby(g)["patient_id"].nunique())
        rot.append(t.rename(index=lambda i, g=g: f"{g}={i}"))
    rot = pd.concat(rot)
    rot.to_csv(SAIDA / "tabelas" / "fastmri_rotulos.csv")
    print("\nPrevalência (%) por grupo:\n" + rot.to_string())

    # ---------------- Figura 1: exemplos com as caixas do fastMRI+ ----------------
    rng = np.random.RandomState(0)

    def sorteia(df, cond):
        return df[cond].iloc[rng.randint(cond.sum())]

    fig, axs = plt.subplots(2, 3, figsize=(12, 8.6))
    normal = mrnet["abnormal"] == 0
    for ax, (titulo, cond) in zip(axs[0], [("normal", normal), ("LCA rompido", mrnet["acl"] == 1),
                                           ("menisco rompido", mrnet["meniscus"] == 1)]):
        vol = volume_mrnet(sorteia(mrnet, cond))
        ax.imshow(vol[vol.shape[0] // 2], cmap="gray")
        ax.set_title(f"MRNet coronal T1: {titulo}\n{vol.shape[0]} fatias", fontsize=10)
        ax.axis("off")
    casos = [("normal", sorteia(fm, fm["anormal"] == 0), None)]
    for tarefa in ["lca", "menisco"]:
        r = sorteia(fm, fm[tarefa] == 1)
        caixas = anot[(anot["file"] == r["file"]) & (anot["label"] == ROTULO_EXEMPLO[tarefa])]
        casos.append((ROTULO_EXEMPLO[tarefa], r, caixas))
    for ax, (titulo, r, caixas) in zip(axs[1], casos):
        vol = orientar(volume_fastmri(r))
        if caixas is not None and len(caixas):
            z = int(caixas["slice"].median())
            for _, c in caixas[caixas["slice"] == z].iterrows():
                ax.add_patch(plt.Rectangle((c["x"], c["y"]), c["width"], c["height"],
                                           fill=False, ec="tab:orange", lw=1.4))
        else:
            z = vol.shape[0] // 2
        # orientar() também inverte a ordem das fatias: a fatia z da anotação é a vol.shape[0]-1-z
        ax.imshow(vol[vol.shape[0] - 1 - z], cmap="gray", vmax=np.percentile(vol, 99.5))
        ax.set_title(f"fastMRI+ {r['acquisition']}: {titulo}\nfatia {z} de {vol.shape[0]} (invertida)", fontsize=10)
        ax.axis("off")
    fig.suptitle("Plano coronal: MRNet x fastMRI+. Laranja: caixa da lesão anotada pelo fastMRI+")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(SAIDA / "figuras" / "e1f_01_exemplos.png", dpi=120)
    plt.close(fig)

    # ---------------- Figura 2: intensidade ----------------
    vols_m = [volume_mrnet(r) for _, r in mrnet.sample(80, random_state=0).iterrows()]
    vols_f = {acq: [volume_fastmri(r) for _, r in fm[fm["acquisition"] == acq].sample(
        min(60, (fm["acquisition"] == acq).sum()), random_state=0).iterrows()] for acq in ["CORPD_FBK", "CORPDFS_FBK"]}
    cores = {"CORPD_FBK": "tab:orange", "CORPDFS_FBK": "tab:red"}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    for vol in vols_m[:40]:
        h, b = np.histogram(vol, bins=128, range=(0, 255), density=True)
        axs[0].plot(b[:-1], h, color="tab:blue", alpha=0.15, lw=0.8)
    axs[0].set_title("MRNet coronal: intensidade bruta (40 exames)")
    axs[0].set_xlabel("valor do pixel (8 bits)")
    for acq, vols in vols_f.items():
        for vol in vols[:20]:
            h, b = np.histogram(vol, bins=128, range=(0, np.percentile(vol, 99.9)), density=True)
            axs[1].plot(b[:-1] / b[-2], h, color=cores[acq], alpha=0.2, lw=0.8)
    axs[1].set_title("fastMRI+: intensidade bruta (20 exames por aquisição)")
    axs[1].set_xlabel("valor do pixel / percentil 99,9 do exame")
    centro = (BINS[:-1] + BINS[1:]) / 2
    for vols, nome, cor in [(vols_m, "MRNet coronal (T1)", "tab:blue"),
                            (vols_f["CORPD_FBK"], "fastMRI+ PD", cores["CORPD_FBK"]),
                            (vols_f["CORPDFS_FBK"], "fastMRI+ PD-FS", cores["CORPDFS_FBK"])]:
        perfis = np.array([perfil(v) for v in vols])
        axs[2].plot(centro, np.median(perfis, 0), color=cor, lw=2, label=nome)
        axs[2].fill_between(centro, *np.percentile(perfis, [10, 90], axis=0), color=cor, alpha=0.15)
    axs[2].set_title("Após a normalização do modelo\n(mediana e faixa 10–90%)")
    axs[2].set_xlabel("intensidade normalizada [0, 1]")
    axs[2].legend()
    for ax in axs:
        ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(SAIDA / "figuras" / "e1f_02_intensidade.png", dpi=130)
    plt.close(fig)

    # ---------------- Figura 3: geometria ----------------
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(mrnet["fatias_coronal"], bins=range(10, 66, 2), alpha=0.6, density=True, label="MRNet (coronal)")
    ax.hist(fm["fatias"], bins=range(10, 66, 2), alpha=0.6, density=True, label="fastMRI+")
    ax.axvline(32, color="k", ls="--", lw=1, label="32 (entrada do modelo)")
    ax.set_xlabel("nº de fatias do exame")
    ax.set_ylabel("proporção de exames")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SAIDA / "figuras" / "e1f_03_geometria.png", dpi=130)
    plt.close(fig)

    # ---------------- Figura 4: orientação pelos atlas de bordas ----------------
    corr, am, atlas = testar_orientacao(fm, volumes_mrnet_coronal())
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, (titulo, a) in zip(axs, [("MRNet coronal (100 exames)", am),
                                     (f"fastMRI+ como gravado\ncorrelação {corr['como_gravado']:.2f}", atlas["como_gravado"]),
                                     (f"fastMRI+ invertido\ncorrelação {corr['invertido']:.2f}", atlas["invertido"])]):
        ax.imshow(a, cmap="magma")
        ax.set_title(titulo)
        ax.axis("off")
    fig.suptitle("Atlas de bordas (média da magnitude do gradiente nas fatias centrais)")
    fig.tight_layout()
    fig.savefig(SAIDA / "figuras" / "e1f_04_orientacao.png", dpi=110)
    plt.close(fig)
    print(f"\nOrientação: correlação como gravado {corr['como_gravado']:.3f} x invertido {corr['invertido']:.3f}")
    print(f"Tabelas e figuras em {SAIDA}")


if __name__ == "__main__":
    main()
