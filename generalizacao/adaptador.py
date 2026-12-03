"""Etapa E2: adaptador do KneeMRI para o formato de entrada do modelo do MRNet.

Entrega cada volume do KneeMRI exatamente como o MRNetDataset entrega um exame do MRNet:
x = (32 fatias, 3, 224, 224) com a normalização do ImageNet, e y = [LCA] (ruptura parcial ou completa).

Duas versões da entrada (hipótese H2):

    bruta          o mínimo para o modelo funcionar: completa a imagem até ficar quadrada,
                   redimensiona 320 -> 256 px (a matriz do MRNet) e normaliza a intensidade
                   por percentis, como no treino do MRNet.
    uniformizada   além disso, aproxima o sinal do KneeMRI do sinal do MRNet:
                   1. recorte central, para o joelho ocupar uma fração da imagem parecida com a do MRNet;
                   2. casamento de histograma: a distribuição de intensidade de cada volume é
                      transformada na distribuição média do plano sagital do MRNet.

Nenhuma das duas usa rótulo nem anotação do KneeMRI. A referência de intensidade vem só do
treino do MRNet, e o recorte é escolhido comparando a fração de tecido das imagens, sem rótulos.

Uso (na pasta do repositório):
    python generalizacao/adaptador.py      calcula a referência, escolhe o recorte, confere e gera figuras

Saídas em generalizacao/resultados/:
    uniformizacao.json             recorte escolhido e parâmetros
    referencia_mrnet_sagittal.npy  quantis da intensidade normalizada do MRNet (referência do casamento)
    figuras/e2_01_versoes.png      a mesma fatia nas versões bruta e uniformizada, ao lado do MRNet
    figuras/e2_02_histogramas.png  histogramas antes e depois da uniformização
    figuras/e2_03_recorte.png      fração de tecido x recorte (como o recorte foi escolhido)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

PASTA = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA.parent))

from kneemri import carregar_metadados, carregar_volume, pasta_volumes  # noqa: E402
from preprocessamento import (augmentation, carregar_exames, fixar_fatias, normalizar_intensidade,  # noqa: E402
                              para_resnet, root_dados)

LADO = 256                                   # matriz do MRNet
NIVEIS = np.linspace(0, 1, 1001)             # níveis dos quantis usados no casamento de histograma
RESULTADOS = PASTA / "resultados"
ARQ_CONFIG = RESULTADOS / "uniformizacao.json"


# ==========================================================================
# Geometria
# ==========================================================================
def quadrado(vol):
    """Completa com fundo (zeros) até a imagem ficar quadrada, centralizada. 6 volumes não são 320x320."""
    s, h, w = vol.shape
    lado = max(h, w)
    saida = np.zeros((s, lado, lado), dtype=vol.dtype)
    y0, x0 = (lado - h) // 2, (lado - w) // 2
    saida[:, y0:y0 + h, x0:x0 + w] = vol
    return saida


def recortar_centro(vol, fracao):
    """Mantém o quadrado central com lado = fracao x lado original (fracao = 1 não recorta)."""
    if fracao >= 1:
        return vol
    lado = vol.shape[1]
    n = int(round(lado * fracao))
    a = (lado - n) // 2
    return vol[:, a:a + n, a:a + n]


def redimensionar(vol, lado=LADO):
    """Redimensiona cada fatia para lado x lado (bilinear com antialiasing, para não criar serrilhado)."""
    t = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None]
    t = F.interpolate(t, size=(lado, lado), mode="bilinear", antialias=True, align_corners=False)
    return t[0].numpy()


def fracao_tecido(vol01, limiar=0.03):
    """Fração dos pixels das fatias centrais acima do limiar (tecido, e não fundo). vol01 em [0, 1].

    O limiar é baixo (0,03) de propósito: só o fundo preto fica abaixo dele. Com limiares maiores,
    tecidos escuros (músculo) também contam como fundo, e como o contraste muda entre os datasets,
    o critério passaria a medir contraste em vez de geometria.
    """
    s = vol01.shape[0]
    centro = vol01[s // 4: 3 * s // 4]
    return float((centro > limiar).mean())


# ==========================================================================
# Intensidade
# ==========================================================================
def quantis(vol01):
    return np.quantile(vol01, NIVEIS)


def casar_histograma(vol01, quantis_ref):
    """Casamento de histograma: leva a distribuição do volume para a da referência.

    Cada pixel é trocado pelo valor que ocupa a mesma posição (o mesmo quantil) na distribuição
    de referência. Ex.: um pixel mais claro que 70% do volume vira o valor que é mais claro que
    70% dos pixels do MRNet. A transformação é crescente, então a ordem de brilho dos tecidos
    dentro do exame não muda; só a escala.
    """
    q_vol = quantis(vol01)
    q_vol, idx = np.unique(q_vol, return_index=True)  # np.interp exige pontos crescentes
    return np.interp(vol01, q_vol, quantis_ref[idx]).astype(np.float32)


def referencia_mrnet(n=200, semente=0, recalcular=False, plano="sagittal"):
    """Quantis da intensidade normalizada de um plano do MRNet (só exames de treino)."""
    arquivo = RESULTADOS / f"referencia_mrnet_{plano}.npy"
    if arquivo.exists() and not recalcular:
        return np.load(arquivo)
    exames = carregar_exames()
    treino = exames[exames["subset"] == "treino"].sample(n, random_state=semente)
    qs = []
    for _, r in treino.iterrows():
        vol = np.load(root_dados() / r["split"] / plano / f"{int(r['id']):04d}.npy")
        qs.append(quantis(normalizar_intensidade(vol)))
    ref = np.mean(qs, axis=0)  # média dos quantis: a distribuição "típica" de um exame do MRNet
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    np.save(arquivo, ref)
    return ref


def config_uniformizacao():
    if not ARQ_CONFIG.exists():
        raise FileNotFoundError(f"{ARQ_CONFIG} não existe. Rode antes: python generalizacao/adaptador.py")
    return json.loads(ARQ_CONFIG.read_text(encoding="utf-8"))


# ==========================================================================
# As duas versões
# ==========================================================================
VERSOES = ("bruta", "recortada", "uniformizada")


def preparar_kneemri(vol, versao="bruta", recorte=1.0, quantis_ref=None):
    """Volume uint16 (fatias, H, W) -> float32 (fatias, 256, 256) em [0, 1].

    bruta: só quadrado + redimensionamento; recortada: + recorte central (sem casar histograma);
    uniformizada: + recorte + casamento de histograma com o MRNet.
    """
    vol = quadrado(vol)
    if versao in ("recortada", "uniformizada"):
        vol = recortar_centro(vol, recorte)
    vol = normalizar_intensidade(redimensionar(vol))
    if versao == "uniformizada":
        vol = casar_histograma(vol, quantis_ref)
    return vol


class KneeMRIDataset(Dataset):
    """Um item = um volume do KneeMRI no formato do MRNetDataset.

    x : float32 (n_fatias, 3, 224, 224)
    y : float32 (1,) = [LCA]   (1 = ruptura parcial ou completa)
    """

    def __init__(self, meta, subset, versao="bruta", treino=False, n_fatias=32):
        assert versao in VERSOES
        self.df = meta[meta["subset"] == subset].reset_index(drop=True) if subset else meta.reset_index(drop=True)
        self.versao = versao
        self.n_fatias = n_fatias
        self.transformacao = augmentation(treino)
        self.pasta = pasta_volumes()
        if versao == "uniformizada":
            self.recorte = config_uniformizacao()["recorte"]
            self.quantis_ref = referencia_mrnet()
        elif versao == "recortada":
            self.recorte, self.quantis_ref = config_uniformizacao()["recorte"], None
        else:
            self.recorte, self.quantis_ref = 1.0, None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        vol = preparar_kneemri(carregar_volume(self.pasta / r["volumeFilename"]),
                               self.versao, self.recorte, self.quantis_ref)
        if self.n_fatias:
            vol = fixar_fatias(vol, self.n_fatias)
        x = para_resnet(self.transformacao(torch.from_numpy(np.ascontiguousarray(vol))))
        y = torch.tensor([float(r["lca"])])
        return x, y


# ==========================================================================
# Escolha do recorte e conferência
# ==========================================================================
def escolher_recorte(meta, fracoes=np.round(np.arange(1.0, 0.49, -0.05), 2), n=100, semente=0):
    """Escolhe o recorte que deixa a fração de tecido do KneeMRI igual à do MRNet (sem rótulos).

    Usa exames de TREINO dos dois datasets. O critério é só a imagem: quanto da fatia é tecido
    e quanto é fundo preto. No MRNet o campo de visão é mais fechado no joelho.
    """
    exames = carregar_exames()
    amostra_m = exames[exames["subset"] == "treino"].sample(n, random_state=semente)
    alvo = np.median([fracao_tecido(normalizar_intensidade(
        np.load(root_dados() / r["split"] / "sagittal" / f"{int(r['id']):04d}.npy")))
        for _, r in amostra_m.iterrows()])
    amostra_k = meta[meta["subset"] == "treino"].sample(n, random_state=semente)
    vols = [quadrado(carregar_volume(pasta_volumes() / f)) for f in amostra_k["volumeFilename"]]
    medianas = {float(fr): float(np.median([fracao_tecido(normalizar_intensidade(redimensionar(
        recortar_centro(v, fr)))) for v in vols])) for fr in fracoes}
    melhor = min(medianas, key=lambda fr: abs(medianas[fr] - alvo))
    return melhor, alvo, medianas


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (RESULTADOS / "figuras").mkdir(parents=True, exist_ok=True)
    meta = carregar_metadados()
    assert "subset" in meta, "rode antes: python generalizacao/kneemri.py dividir"

    print("1. Referência de intensidade do MRNet (200 exames de treino, plano sagital)...")
    ref = referencia_mrnet(recalcular=True)

    print("2. Escolhendo o recorte pela fração de tecido (100 exames de treino de cada dataset)...")
    recorte, alvo, medianas = escolher_recorte(meta)
    config = {"recorte": recorte, "fracao_tecido_mrnet": round(alvo, 4),
              "fracao_tecido_kneemri_por_recorte": {str(k): round(v, 4) for k, v in medianas.items()},
              "limiar_tecido": 0.03, "matriz": LADO}
    ARQ_CONFIG.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"   fração de tecido no MRNet: {alvo:.3f}; recorte escolhido: {recorte} "
          f"(KneeMRI passa de {medianas[1.0]:.3f} para {medianas[recorte]:.3f})")

    print("3. Conferindo o formato que o modelo recebe...")
    for versao in ["bruta", "uniformizada"]:
        ds = KneeMRIDataset(meta, "treino", versao)
        t = time.time()
        x, y = ds[0]
        print(f"   {versao}: x {tuple(x.shape)} {x.dtype}, valores {x.min():.2f} a {x.max():.2f}, "
              f"y {y.tolist()}, {time.time() - t:.2f}s por volume")
        assert x.shape == (32, 3, 224, 224) and torch.isfinite(x).all()

    # Figura 1: a mesma fatia nas duas versões, ao lado do MRNet
    exames = carregar_exames()
    rng = np.random.RandomState(1)
    r_m = exames[exames["subset"] == "treino"].iloc[rng.randint(904)]
    vol_m = normalizar_intensidade(np.load(root_dados() / r_m["split"] / "sagittal" / f"{int(r_m['id']):04d}.npy"))
    linhas = meta[meta["subset"] == "treino"].iloc[rng.choice(642, 2, replace=False)]
    fig, axs = plt.subplots(2, 3, figsize=(12, 8.4))
    for ax_l, (_, r) in zip(axs, linhas.iterrows()):
        bruto = carregar_volume(pasta_volumes() / r["volumeFilename"])
        z = int(r["roiZ"] + r["roiDepth"] // 2)
        for ax, (titulo, img) in zip(ax_l, [
                ("KneeMRI bruto", preparar_kneemri(bruto, "bruta")[z]),
                (f"KneeMRI uniformizado (recorte {recorte})", preparar_kneemri(bruto, "uniformizada", recorte, ref)[z]),
                ("MRNet (referência)", vol_m[vol_m.shape[0] // 2])]):
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_title(titulo)
            ax.axis("off")
    fig.suptitle("Entrada do modelo (256x256, intensidade em [0, 1]) antes do recorte central de 224 px")
    fig.tight_layout(h_pad=2)
    fig.savefig(RESULTADOS / "figuras" / "e2_01_versoes.png", dpi=120)
    plt.close(fig)

    # Figura 2: histogramas antes e depois
    bins = np.linspace(0, 1, 65)
    centro = (bins[:-1] + bins[1:]) / 2
    amostra = meta[meta["subset"] == "treino"].sample(60, random_state=2)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    perfis_m = [np.histogram(normalizar_intensidade(np.load(root_dados() / r["split"] / "sagittal"
                                                            / f"{int(r['id']):04d}.npy")), bins, density=True)[0]
                for _, r in exames[exames["subset"] == "treino"].sample(60, random_state=2).iterrows()]
    ax.plot(centro, np.median(perfis_m, 0), lw=2.5, color="tab:blue", label="MRNet (referência)")
    for versao, cor in [("bruta", "tab:orange"), ("uniformizada", "tab:green")]:
        perfis = [np.histogram(preparar_kneemri(carregar_volume(pasta_volumes() / f), versao, recorte, ref),
                               bins, density=True)[0] for f in amostra["volumeFilename"]]
        ax.plot(centro, np.median(perfis, 0), lw=2, color=cor, label=f"KneeMRI {versao}")
    ax.set_yscale("log")
    ax.set_xlabel("intensidade normalizada [0, 1]")
    ax.set_ylabel("densidade (mediana de 60 exames)")
    ax.set_title("Distribuição de intensidade antes e depois da uniformização")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTADOS / "figuras" / "e2_02_histogramas.png", dpi=130)
    plt.close(fig)

    # Figura 3: escolha do recorte
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(list(medianas), list(medianas.values()), "o-", color="tab:orange", label="KneeMRI (mediana)")
    ax.axhline(alvo, color="tab:blue", ls="--", label="MRNet (mediana)")
    ax.axvline(recorte, color="k", lw=0.8, ls=":")
    ax.invert_xaxis()
    ax.set_xlabel("fração do lado mantida no recorte central")
    ax.set_ylabel("fração de tecido na fatia")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTADOS / "figuras" / "e2_03_recorte.png", dpi=130)
    plt.close(fig)
    print(f"\nConfiguração em {ARQ_CONFIG}\nFiguras em {RESULTADOS / 'figuras'}")


if __name__ == "__main__":
    main()
