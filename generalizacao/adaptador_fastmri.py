"""Etapa E2 (fastMRI+): adaptador do fastMRI para o formato de entrada do modelo CORONAL do MRNet.

Entrega cada volume como o MRNetDataset entrega um exame: x = (32 fatias, 3, 224, 224) com a
normalização do ImageNet, e y = [anormal, LCA, menisco] (a mesma ordem das saídas do modelo).

Orientação: os volumes do fastMRI vêm de cabeça para baixo em relação ao MRNet (fêmur embaixo).
A inversão vertical faz parte do formato (como completar a imagem até ficar quadrada no KneeMRI):
sem ela o modelo recebe uma imagem que nunca viu nem no treino com augmentation. Duas evidências,
nenhuma com rótulo: (1) o atlas de bordas do fastMRI só coincide com o do MRNet depois de invertido
(figura e1f_04); (2) as caixas do fastMRI+ só caem sobre a anatomia na imagem invertida.
Esquerda/direita não importa: o treino do MRNet já usa flip horizontal.
A ordem das fatias também é invertida (a do fastMRI é a oposta da do MRNet; ver orientar()).

Duas versões da entrada (hipótese H2):

    bruta          inversão vertical, redimensiona 320 -> 256 px e normaliza a intensidade por percentis.
    uniformizada   além disso: (1) ajuste de escala para a anatomia ocupar na imagem o mesmo espaço
                   que no MRNet, escolhido pela correlação entre atlas de bordas (sem rótulos);
                   (2) casamento de histograma com o plano coronal do MRNet.

Limite conhecido: o coronal do MRNet é ponderado em T1 e o fastMRI é PD ou PD com supressão de
gordura. O casamento de histograma é uma transformação crescente: aproxima a distribuição, mas não
inverte o contraste de um tecido (a gordura escura do PD-FS continua escura). Por isso a análise
da H2 separa os resultados por aquisição.

Uso (na pasta do repositório, depois de `python generalizacao/fastmri.py converter` e `rotulos`):
    python generalizacao/adaptador_fastmri.py

Saídas em generalizacao/resultados/:
    uniformizacao_fastmri.json      orientação, escala escolhida e correlações
    referencia_mrnet_coronal.npy    quantis da intensidade do coronal do MRNet (referência do casamento)
    figuras/e2f_01_versoes.png      a mesma fatia como gravada, bruta e uniformizada, ao lado do MRNet
    figuras/e2f_02_histogramas.png  histogramas por aquisição, antes e depois da uniformização
    figuras/e2f_03_escala.png       correlação dos atlas x escala (como a escala foi escolhida)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_gradient_magnitude
from torch.utils.data import Dataset

PASTA = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA.parent))

from adaptador import LADO, RESULTADOS, casar_histograma, recortar_centro, redimensionar, referencia_mrnet  # noqa: E402
from fastmri import TAREFAS, carregar_metadados, carregar_volume, pasta_volumes  # noqa: E402
from preprocessamento import (augmentation, carregar_exames, fixar_fatias, normalizar_intensidade,  # noqa: E402
                              para_resnet, root_dados)

ARQ_CONFIG = RESULTADOS / "uniformizacao_fastmri.json"
ESCALAS = np.round(np.arange(1.0, 0.79, -0.025), 3)  # fração do campo do MRNet que o fastMRI mostra
VERSOES = ("bruta", "uniformizada")


# ==========================================================================
# Geometria
# ==========================================================================
def orientar(vol):
    """Inversão vertical (fêmur em cima, como no MRNet e nas caixas do fastMRI+) e da ordem das fatias.

    A ordem das fatias coronais do fastMRI é a oposta da do MRNet: o perfil de bordas por fatia
    coincide com o do MRNet só com as fatias invertidas (correlação 0,985 contra -0,477; 99 de 100
    volumes do treino preferem a ordem invertida). A Bi-LSTM é sensível à ordem da sequência.
    """
    return np.ascontiguousarray(vol[::-1, ::-1])


def ampliar_campo(vol01, fator):
    """Afasta a câmera: completa com fundo preto até o lado ficar fator x maior (fator >= 1).

    Depois do redimensionamento de volta para 256 px, a anatomia fica 1/fator do tamanho.
    """
    if fator <= 1:
        return vol01
    s, h, w = vol01.shape
    n = int(round(h * fator))
    saida = np.zeros((s, n, n), dtype=vol01.dtype)
    a = (n - h) // 2
    saida[:, a:a + h, a:a + w] = vol01
    return saida


def mapa_bordas(vol01):
    """Magnitude do gradiente (suavizada) das 3 fatias centrais, dividida pela média.

    Bordas dependem pouco do contraste (T1, PD ou PD-FS): marcam onde estão ossos, articulação e pele.
    """
    s = vol01.shape[0]
    centro = vol01[max(s // 2 - 1, 0): s // 2 + 2]
    g = np.stack([gaussian_gradient_magnitude(x, 2.0) for x in centro]).mean(0)
    return g / g.mean()


def correlacao(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def volumes_mrnet_coronal(n=100, semente=0):
    exames = carregar_exames()
    treino = exames[exames["subset"] == "treino"].sample(n, random_state=semente)
    return [normalizar_intensidade(np.load(root_dados() / r["split"] / "coronal" / f"{int(r['id']):04d}.npy"))
            for _, r in treino.iterrows()]


def amostra_fastmri(meta, n=100, semente=0):
    """Amostra só do treino quando a divisão já existe (as escolhas da E2 não olham ajuste/teste)."""
    base = meta[meta["subset"] == "treino"] if "subset" in meta else meta
    return base.sample(min(n, len(base)), random_state=semente)


def atlas_mrnet(vols_m, recorte=1.0):
    return np.mean([mapa_bordas(redimensionar(recortar_centro(v, recorte))) for v in vols_m], 0)


def atlas_fastmri(meta, inverter=True, n=100, semente=0):
    atlas = []
    for f in amostra_fastmri(meta, n, semente)["file"]:
        vol = carregar_volume(pasta_volumes() / f"{f}.npy")
        vol = orientar(vol) if inverter else vol
        atlas.append(mapa_bordas(normalizar_intensidade(redimensionar(vol))))
    return np.mean(atlas, 0)


def testar_orientacao(meta, vols_m=None):
    """Correlação entre o atlas de bordas do MRNet coronal e o do fastMRI, como gravado e invertido."""
    vols_m = vols_m if vols_m is not None else volumes_mrnet_coronal()
    am = atlas_mrnet(vols_m)
    atlas = {"como_gravado": atlas_fastmri(meta, inverter=False), "invertido": atlas_fastmri(meta, inverter=True)}
    return {k: correlacao(am, a) for k, a in atlas.items()}, am, atlas


def escolher_escala(meta, vols_m=None):
    """Que fração do campo do MRNet o fastMRI (invertido) mostra? A de maior correlação entre os atlas.

    Recortar o centro do MRNet em c equivale a ver o mesmo campo que o fastMRI; o fastMRI é depois
    ampliado por 1/c para ficar na escala do MRNet.
    """
    vols_m = vols_m if vols_m is not None else volumes_mrnet_coronal()
    af = atlas_fastmri(meta, inverter=True)
    curva = {float(c): correlacao(atlas_mrnet(vols_m, c), af) for c in ESCALAS}
    return max(curva, key=curva.get), curva


def config_uniformizacao():
    if not ARQ_CONFIG.exists():
        raise FileNotFoundError(f"{ARQ_CONFIG} não existe. Rode antes: python generalizacao/adaptador_fastmri.py")
    return json.loads(ARQ_CONFIG.read_text(encoding="utf-8"))


# ==========================================================================
# As duas versões
# ==========================================================================
def preparar_fastmri(vol, versao="bruta", escala=1.0, quantis_ref=None):
    """Volume float32 (fatias, 320, 320) como gravado -> float32 (fatias, 256, 256) em [0, 1]."""
    vol = normalizar_intensidade(redimensionar(orientar(vol)))
    if versao == "uniformizada":
        vol = redimensionar(ampliar_campo(vol, 1 / escala))
        vol = casar_histograma(vol, quantis_ref)
    return vol


class FastMRIDataset(Dataset):
    """Um item = um volume do fastMRI+ no formato do MRNetDataset (plano coronal).

    x : float32 (n_fatias, 3, 224, 224)
    y : float32 (3,) = [anormal, LCA, menisco]   (LCA = lesão de grau alto)
    """

    def __init__(self, meta, subset, versao="bruta", treino=False, n_fatias=32):
        assert versao in VERSOES
        self.df = meta[meta["subset"] == subset].reset_index(drop=True) if subset else meta.reset_index(drop=True)
        self.versao = versao
        self.n_fatias = n_fatias
        self.transformacao = augmentation(treino)
        self.pasta = pasta_volumes()
        if versao == "uniformizada":
            self.escala = config_uniformizacao()["escala"]
            self.quantis_ref = referencia_mrnet(plano="coronal")
        else:
            self.escala, self.quantis_ref = 1.0, None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        vol = preparar_fastmri(carregar_volume(self.pasta / f"{r['file']}.npy"),
                               self.versao, self.escala, self.quantis_ref)
        if self.n_fatias:
            vol = fixar_fatias(vol, self.n_fatias)
        x = para_resnet(self.transformacao(torch.from_numpy(np.ascontiguousarray(vol))))
        y = torch.tensor(r[TAREFAS].to_numpy(dtype=np.float32))
        return x, y


# ==========================================================================
# Escolhas e conferência
# ==========================================================================
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (RESULTADOS / "figuras").mkdir(parents=True, exist_ok=True)
    meta = carregar_metadados()
    print(f"{len(meta)} volumes do fastMRI+ convertidos e rotulados"
          + ("" if "subset" in meta else " (divisão ainda não feita: usando todos nas escolhas)"))

    print("1. Referência de intensidade do MRNet (200 exames de treino, plano coronal)...")
    ref = referencia_mrnet(recalcular=True, plano="coronal")

    print("2. Orientação e escala pelos atlas de bordas (100 exames de cada dataset)...")
    vols_m = volumes_mrnet_coronal()
    orient, _, _ = testar_orientacao(meta, vols_m)
    escala, curva = escolher_escala(meta, vols_m)
    config = {"inverter_vertical": orient["invertido"] > orient["como_gravado"],
              "correlacao_orientacao": {k: round(v, 4) for k, v in orient.items()},
              "escala": escala, "correlacao_por_escala": {str(k): round(v, 4) for k, v in curva.items()},
              "volumes_usados": int(len(amostra_fastmri(meta))), "matriz": LADO}
    assert config["inverter_vertical"], "o atlas indicou que a inversão vertical NÃO é necessária: revisar"
    ARQ_CONFIG.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"   correlação como gravado {orient['como_gravado']:.3f} x invertido {orient['invertido']:.3f}")
    print(f"   escala escolhida: o fastMRI mostra {escala:.3f} do campo do MRNet "
          f"(correlação {curva[escala]:.3f}; sem ajuste {curva[1.0]:.3f})")

    print("3. Conferindo o formato que o modelo recebe...")
    for versao in VERSOES:
        ds = FastMRIDataset(meta, None, versao)
        t = time.time()
        x, y = ds[0]
        print(f"   {versao}: x {tuple(x.shape)} {x.dtype}, valores {x.min():.2f} a {x.max():.2f}, "
              f"y {y.tolist()}, {time.time() - t:.2f}s por volume")
        assert x.shape == (32, 3, 224, 224) and y.shape == (3,) and torch.isfinite(x).all()

    # Figura 1: a mesma fatia como gravada, bruta e uniformizada, ao lado do MRNet
    rng = np.random.RandomState(1)
    fig, axs = plt.subplots(2, 4, figsize=(15.5, 8.2))
    for ax_l, acq, vm in zip(axs, ["CORPD_FBK", "CORPDFS_FBK"], [vols_m[0], vols_m[1]]):
        r = meta[meta["acquisition"] == acq].iloc[rng.randint((meta["acquisition"] == acq).sum())]
        bruto = carregar_volume(pasta_volumes() / f"{r['file']}.npy")
        z = bruto.shape[0] // 2
        for ax, (titulo, img) in zip(ax_l, [
                (f"fastMRI como gravado ({acq})", normalizar_intensidade(bruto)[z]),
                ("bruta (invertida)", preparar_fastmri(bruto, "bruta")[z]),
                (f"uniformizada (escala {escala})", preparar_fastmri(bruto, "uniformizada", escala, ref)[z]),
                ("MRNet coronal (referência)", vm[vm.shape[0] // 2])]):
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.set_title(titulo, fontsize=10)
            ax.axis("off")
    fig.suptitle("Entrada do modelo (256x256, intensidade em [0, 1]) antes do recorte central de 224 px")
    fig.tight_layout(h_pad=2)
    fig.savefig(RESULTADOS / "figuras" / "e2f_01_versoes.png", dpi=110)
    plt.close(fig)

    # Figura 2: histogramas por aquisição, antes e depois
    bins = np.linspace(0, 1, 65)
    centro = (bins[:-1] + bins[1:]) / 2
    perfis_m = [np.histogram(v, bins, density=True)[0] for v in vols_m[:60]]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, acq in zip(axs, ["CORPD_FBK", "CORPDFS_FBK"]):
        ax.plot(centro, np.median(perfis_m, 0), lw=2.5, color="tab:blue", label="MRNet coronal (referência)")
        amostra = amostra_fastmri(meta[meta["acquisition"] == acq], n=40, semente=2)
        for versao, cor in [("bruta", "tab:orange"), ("uniformizada", "tab:green")]:
            perfis = [np.histogram(preparar_fastmri(carregar_volume(pasta_volumes() / f"{f}.npy"), versao, escala, ref),
                                   bins, density=True)[0] for f in amostra["file"]]
            ax.plot(centro, np.median(perfis, 0), lw=2, color=cor, label=f"fastMRI {versao}")
        ax.set_yscale("log")
        ax.set_title(f"{acq} ({len(amostra)} exames)")
        ax.set_xlabel("intensidade normalizada [0, 1]")
        ax.legend(fontsize=9)
    axs[0].set_ylabel("densidade (mediana)")
    fig.tight_layout()
    fig.savefig(RESULTADOS / "figuras" / "e2f_02_histogramas.png", dpi=130)
    plt.close(fig)

    # Figura 3: escolha da escala
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(list(curva), list(curva.values()), "o-", color="tab:orange")
    ax.axvline(escala, color="k", lw=0.8, ls=":")
    ax.invert_xaxis()
    ax.set_xlabel("fração do campo do MRNet (recorte central)")
    ax.set_ylabel("correlação entre os atlas de bordas")
    ax.set_title("Escala do fastMRI em relação ao MRNet coronal")
    fig.tight_layout()
    fig.savefig(RESULTADOS / "figuras" / "e2f_03_escala.png", dpi=130)
    plt.close(fig)
    print(f"\nConfiguração em {ARQ_CONFIG}\nFiguras em {RESULTADOS / 'figuras'}")


if __name__ == "__main__":
    main()
