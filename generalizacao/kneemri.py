"""KneeMRI (Hospital Clínico de Rijeka, Croácia): leitura segura, rótulos e divisão 70/15/15.

Dataset: 917 volumes sagitais de densidade de prótons com supressão de gordura (Siemens Avanto 1,5 T),
12 bits, rótulo do LCA em 3 níveis (0 saudável, 1 ruptura parcial, 2 ruptura completa).
Fonte: Zenodo 14789903, licença CC BY-NC-ND 4.0. Citar Štajduhar et al. (2017).

Uso (na pasta do repositório):
    python generalizacao/kneemri.py extrair      descompacta o volumetric_data.7z
    python generalizacao/kneemri.py dividir      cria o split.csv (70/15/15 por exame)

A pasta dos dados é KNEEMRI_ROOT (variável de ambiente) ou S:/dados_psi/kneemri.
"""
import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_PADRAO = Path("S:/dados_psi/kneemri")
FRACOES = {"treino": 0.70, "ajuste": 0.15, "teste": 0.15}
GRAUS = {0: "saudável", 1: "parcial", 2: "completa"}


def root_kneemri(root=None):
    return Path(root or os.environ.get("KNEEMRI_ROOT") or ROOT_PADRAO)


# ==========================================================================
# Leitura segura dos .pck
# ==========================================================================
class _UnpicklerSeguro(pickle.Unpickler):
    """Só aceita o necessário para reconstruir um array do NumPy.

    Um pickle comum pode executar qualquer código ao ser aberto; este bloqueia tudo
    que não seja array, dtype ou a codificação de bytes usada pelo NumPy.
    """
    PERMITIDOS = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                  ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}

    def find_class(self, modulo, nome):
        if (modulo, nome) in self.PERMITIDOS:
            return super().find_class(modulo, nome)
        raise pickle.UnpicklingError(f"objeto bloqueado no .pck: {modulo}.{nome}")


def carregar_volume(caminho):
    """Lê um .pck e devolve o volume (fatias, 320, 320) em uint16 (valores de 12 bits)."""
    with open(caminho, "rb") as f:
        vol = _UnpicklerSeguro(f, encoding="latin1").load()
    if not isinstance(vol, np.ndarray) or vol.ndim != 3:
        raise ValueError(f"{caminho}: esperado um array 3D, veio {type(vol)} {getattr(vol, 'shape', '')}")
    return vol


def pasta_volumes(root=None):
    return root_kneemri(root) / "volumes"


# ==========================================================================
# Metadados e rótulos
# ==========================================================================
def carregar_metadados(root=None):
    """metadata.csv com as colunas extras: lca (0/1, ruptura parcial ou completa), grau e split (se existir)."""
    root = root_kneemri(root)
    meta = pd.read_csv(root / "metadata.csv")
    meta["lca"] = (meta["aclDiagnosis"] >= 1).astype(int)
    meta["grau"] = meta["aclDiagnosis"].map(GRAUS)
    split = root / "split.csv"
    if split.exists():
        meta = meta.merge(pd.read_csv(split), on="volumeFilename", how="left")
    return meta


def dividir(root=None, semente=42):
    """Divide em treino/ajuste/teste (70/15/15) por EXAME, estratificado pelo pior grau do exame.

    Alguns exames têm mais de um volume (séries diferentes); eles ficam sempre no mesmo subconjunto,
    para o mesmo joelho não aparecer no treino e no teste.
    """
    root = root_kneemri(root)
    meta = carregar_metadados(root)
    exames = meta.groupby("examId")["aclDiagnosis"].max().reset_index()
    rng = np.random.RandomState(semente)
    subset = {}
    for _, grupo in exames.groupby("aclDiagnosis"):
        ids = rng.permutation(np.sort(grupo["examId"].to_numpy()))
        n_tr = int(round(len(ids) * FRACOES["treino"]))
        n_aj = int(round(len(ids) * FRACOES["ajuste"]))
        subset.update({i: "treino" for i in ids[:n_tr]})
        subset.update({i: "ajuste" for i in ids[n_tr:n_tr + n_aj]})
        subset.update({i: "teste" for i in ids[n_tr + n_aj:]})
    split = pd.DataFrame({"volumeFilename": meta["volumeFilename"], "subset": meta["examId"].map(subset)})
    split.to_csv(root / "split.csv", index=False)
    return split


# ==========================================================================
# Extração do .7z
# ==========================================================================
def extrair(root=None):
    """Descompacta o volumetric_data.7z em <root>/volumes (só arquivos .pck, sem subpastas)."""
    import py7zr

    root = root_kneemri(root)
    destino = pasta_volumes(root)
    destino.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(root / "volumetric_data.7z", "r") as arq:
        nomes = [n for n in arq.getnames() if n.lower().endswith(".pck")]
        print(f"{len(nomes)} arquivos .pck no .7z")
        arq.extract(path=destino / "_tmp", targets=nomes)
    for caminho in (destino / "_tmp").rglob("*.pck"):
        caminho.replace(destino / caminho.name)
    for pasta in sorted((destino / "_tmp").rglob("*"), reverse=True):
        pasta.rmdir()
    (destino / "_tmp").rmdir()
    faltando = set(carregar_metadados(root)["volumeFilename"]) - {p.name for p in destino.glob("*.pck")}
    print(f"{len(list(destino.glob('*.pck')))} volumes em {destino}; faltando do metadata.csv: {len(faltando)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("comando", choices=["extrair", "dividir"])
    p.add_argument("--root", help="pasta do KneeMRI (padrão: KNEEMRI_ROOT ou S:/dados_psi/kneemri)")
    args = p.parse_args()
    if args.comando == "extrair":
        extrair(args.root)
    else:
        split = dividir(args.root)
        meta = carregar_metadados(args.root)
        print(pd.crosstab(meta["subset"], meta["grau"], margins=True).to_string())


if __name__ == "__main__":
    main()
