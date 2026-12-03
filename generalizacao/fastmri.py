"""fastMRI+ (NYU Langone, EUA): conversão dos arquivos baixados e rótulos a partir das anotações.

Dados: fastMRI joelho singlecoil (train + val), plano coronal, densidade de prótons com e sem
supressão de gordura (atributo "acquisition": CORPD_FBK / CORPDFS_FBK), 1,5 e 3 T.
Rótulos: anotações do fastMRI+ (caixas por fatia, um radiologista), licença MIT.
Uso das imagens: termo de compartilhamento do fastMRI (pesquisa interna/educação, sem redistribuir).
Citar Knoll et al. (2020) e Zhao et al. (2022, fastMRI+).

Uso (na pasta do repositório):
    python generalizacao/fastmri.py converter --arquivo knee_singlecoil_val.tar.xz
    python generalizacao/fastmri.py rotulos
    python generalizacao/fastmri.py dividir      (depois de converter train e val)

`converter` lê o .tar.xz em sequência (sem descompactar tudo no disco) e salva, para cada exame,
só a imagem reconstruída (reconstruction_esc) em float16, escalada para [0, 1] pelo máximo do exame.
Os sinais brutos (k-space) são descartados.

`dividir` sorteia treino/ajuste/teste (70/15/15) por PACIENTE: quase todo paciente tem duas
aquisições do mesmo joelho (PD e PD com supressão de gordura), que ficam no mesmo subconjunto.

A pasta dos dados é FASTMRI_ROOT (variável de ambiente) ou S:/dados_psi/fastmri.
"""
import argparse
import io
import os
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_PADRAO = Path("S:/dados_psi/fastmri")
FRACOES = {"treino": 0.70, "ajuste": 0.15, "teste": 0.15}
TAREFAS = ["anormal", "lca", "menisco"]  # mesma ordem das saídas do modelo do MRNet

# Rótulos do fastMRI+ que viram as 3 tarefas do MRNet
LCA_ALTO = ["Ligament - ACL High Grade Sprain"]
LCA_BAIXO = ["Ligament - ACL Low Grade sprain"]
MENISCO = ["Meniscus Tear", "Displaced Meniscal Tissue"]
NAO_PATOLOGIA = ["artifact"]  # anotação de artefato de imagem, não de lesão


def root_fastmri(root=None):
    return Path(root or os.environ.get("FASTMRI_ROOT") or ROOT_PADRAO)


def pasta_volumes(root=None):
    return root_fastmri(root) / "volumes"


def carregar_volume(caminho):
    """Volume salvo pelo `converter`: (fatias, 320, 320) float32 em [0, 1], como gravado (sem inverter)."""
    return np.load(caminho).astype(np.float32)


def carregar_metadados(root=None):
    """Um volume por linha: metadados da conversão + rótulos do fastMRI+ + subconjunto (se existir).

    Só entram volumes convertidos E revisados pelo fastMRI+ (os demais não têm rótulo).
    """
    root = root_fastmri(root)
    meta = pd.read_csv(root / "volumes.csv").merge(pd.read_csv(root / "rotulos.csv"), on="file", how="inner")
    split = root / "split.csv"
    if split.exists():
        meta = meta.merge(pd.read_csv(split), on="file", how="left")
    return meta.reset_index(drop=True)


def dividir(root=None, semente=42):
    """Treino/ajuste/teste (70/15/15) por PACIENTE, estratificado por LCA e menisco do paciente.

    O estrato de cada paciente é (tem LCA em algum volume, tem menisco em algum volume), para os
    três subconjuntos terem proporções parecidas das duas lesões (o LCA é raro: ~9%).
    """
    root = root_fastmri(root)
    meta = carregar_metadados(root)
    pac = meta.groupby("patient_id")[["lca", "menisco"]].max().reset_index()
    rng = np.random.RandomState(semente)
    subset = {}
    for _, grupo in pac.groupby(["lca", "menisco"]):
        ids = rng.permutation(np.sort(grupo["patient_id"].to_numpy()))
        n_tr = int(round(len(ids) * FRACOES["treino"]))
        n_aj = int(round(len(ids) * FRACOES["ajuste"]))
        subset.update({i: "treino" for i in ids[:n_tr]})
        subset.update({i: "ajuste" for i in ids[n_tr:n_tr + n_aj]})
        subset.update({i: "teste" for i in ids[n_tr + n_aj:]})
    split = pd.DataFrame({"file": meta["file"], "subset": meta["patient_id"].map(subset)})
    split.to_csv(root / "split.csv", index=False)
    meta["subset"] = split["subset"]
    print(meta.groupby("subset")[["anormal", "lca", "menisco"]].agg(["sum", "mean"]).round(3).to_string())
    print(meta.groupby("subset")["patient_id"].nunique().rename("pacientes").to_string())
    return split


def converter(arquivo, root=None):
    """Converte um .tar.xz do fastMRI em <root>/volumes/<file>.npy + linhas de metadados."""
    import h5py

    root = root_fastmri(root)
    destino = pasta_volumes(root)
    destino.mkdir(parents=True, exist_ok=True)
    caminho = root / "raw" / arquivo
    linhas, t0 = [], time.time()
    with tarfile.open(caminho, "r|xz") as tar:
        for m in tar:
            if not (m.isfile() and m.name.endswith(".h5")):
                continue
            nome = Path(m.name).stem
            with h5py.File(io.BytesIO(tar.extractfile(m).read()), "r") as f:
                rec = f["reconstruction_esc"][()]
                maximo = float(rec.max())
                np.save(destino / f"{nome}.npy", (rec / maximo).astype(np.float16))
                linhas.append({"file": nome, "origem": arquivo.replace(".tar.xz", ""),
                               "acquisition": f.attrs.get("acquisition", ""),
                               "patient_id": f.attrs.get("patient_id", ""),
                               "fatias": rec.shape[0], "altura": rec.shape[1], "largura": rec.shape[2],
                               "maximo": maximo})
            if len(linhas) % 25 == 0:
                print(f"  {len(linhas)} exames convertidos ({time.time() - t0:.0f}s)", flush=True)
    novos = pd.DataFrame(linhas)
    arq_meta = root / "volumes.csv"
    if arq_meta.exists():
        antigos = pd.read_csv(arq_meta)
        novos = pd.concat([antigos[~antigos["file"].isin(novos["file"])], novos], ignore_index=True)
    novos.sort_values("file").to_csv(arq_meta, index=False)
    print(f"{len(linhas)} exames de {arquivo} convertidos em {time.time() - t0:.0f}s; "
          f"{len(novos)} no total em {arq_meta}")


def rotulos(root=None):
    """Tabela por exame com anormal, LCA (grau alto), LCA incluindo grau baixo e menisco.

    Só entram exames revisados pelo fastMRI+ (knee_file_list.csv). Revisado e sem nenhuma
    anotação de lesão = normal.
    """
    root = root_fastmri(root)
    anot = pd.read_csv(root / "anotacoes" / "knee.csv")
    anot["label"] = anot["label"].astype(str).str.strip()
    revisados = pd.read_csv(root / "anotacoes" / "knee_file_list.csv", header=None)[0].astype(str).str.strip()
    revisados = revisados[revisados.str.startswith("file")]
    lesoes = anot[~anot["label"].isin(NAO_PATOLOGIA)]

    def tem(rotulos_):
        return set(lesoes.loc[lesoes["label"].isin(rotulos_), "file"])

    tab = pd.DataFrame({"file": sorted(revisados)})
    tab["anormal"] = tab["file"].isin(set(lesoes["file"])).astype(int)
    tab["lca"] = tab["file"].isin(tem(LCA_ALTO)).astype(int)
    tab["lca_com_baixo"] = tab["file"].isin(tem(LCA_ALTO + LCA_BAIXO)).astype(int)
    tab["menisco"] = tab["file"].isin(tem(MENISCO)).astype(int)
    tab.to_csv(root / "rotulos.csv", index=False)
    print(tab[["anormal", "lca", "lca_com_baixo", "menisco"]].agg(["sum", "mean"]).round(3).to_string())
    return tab


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("comando", choices=["converter", "rotulos", "dividir"])
    p.add_argument("--arquivo", help="nome do .tar.xz em <root>/raw (para converter)")
    p.add_argument("--root")
    args = p.parse_args()
    if args.comando == "converter":
        converter(args.arquivo, args.root)
    elif args.comando == "rotulos":
        rotulos(args.root)
    else:
        dividir(args.root)


if __name__ == "__main__":
    main()
