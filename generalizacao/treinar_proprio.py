"""Etapa E3: treina o modelo no próprio dataset externo (linha de base "no próprio domínio").

Mesma receita do treinamento/treinar.py (ResNet50 do ImageNet com o layer4 ajustado + Bi-LSTM,
pesos de classe, Adam, redução da taxa de aprendizado, early stopping pela AUC no ajuste),
agora com os subconjuntos de treino e ajuste do dataset externo, na versão BRUTA da entrada
(o modelo aprende o domínio como ele é; não há o que uniformizar). Opções: --versao recortada
(só o recorte geométrico da E2, que não usa rótulos) e --congelar-resnet (menos parâmetros).

Este modelo responde: quanto a arquitetura alcança quando treinada no próprio hospital?
A comparação com o modelo do MRNet sem retreinar, no MESMO conjunto de teste, é a H1.
O teste não é usado aqui.

Uso (na pasta do repositório):
    python generalizacao/treinar_proprio.py --dataset kneemri
    python generalizacao/treinar_proprio.py --dataset kneemri --versao recortada --nome kneemri_proprio_recorte
    python generalizacao/treinar_proprio.py --dataset kneemri --versao recortada --congelar-resnet --nome kneemri_proprio_recorte_congelada
    python generalizacao/treinar_proprio.py --dataset fastmri --nome fastmri_proprio
    python generalizacao/treinar_proprio.py --dataset fastmri --congelar-resnet --nome fastmri_proprio_congelada
    python generalizacao/treinar_proprio.py --dataset kneemri --limite 24 --epocas 1     teste rápido

Saídas em generalizacao/saidas/<nome>/ (padrão <dataset>_proprio):
    melhor_modelo.pt, historico.csv, metricas_finais.csv (treino e ajuste), predicoes_ajuste.csv
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

PASTA = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA.parent))
sys.path.insert(0, str(PASTA.parent / "treinamento"))

from metricas import calcular_metricas  # noqa: E402
from modelo import ResNetLSTM  # noqa: E402
from treinar import fixar_semente, linha_historico, rodar_epoca  # noqa: E402


# ==========================================================================
# Datasets externos: cada um diz como montar seus subconjuntos
# ==========================================================================
def dados_kneemri(subset, treino, args):
    from adaptador import KneeMRIDataset
    from kneemri import carregar_metadados
    return KneeMRIDataset(carregar_metadados(), subset, versao=args.versao, treino=treino, n_fatias=args.n_fatias)


def pos_weight_kneemri():
    from kneemri import carregar_metadados
    meta = carregar_metadados()
    y = meta.loc[meta["subset"] == "treino", "lca"]
    return torch.tensor([(y == 0).sum() / (y == 1).sum()], dtype=torch.float32)


def dados_fastmri(subset, treino, args):
    from adaptador_fastmri import FastMRIDataset
    from fastmri import carregar_metadados
    return FastMRIDataset(carregar_metadados(), subset, versao=args.versao, treino=treino, n_fatias=args.n_fatias)


def pos_weight_fastmri():
    from fastmri import TAREFAS, carregar_metadados
    meta = carregar_metadados()
    y = meta.loc[meta["subset"] == "treino", TAREFAS]
    return torch.tensor(((y == 0).sum() / (y == 1).sum()).to_numpy(), dtype=torch.float32)


DATASETS = {
    "kneemri": {"dados": dados_kneemri, "pos_weight": pos_weight_kneemri, "versoes": ["bruta", "recortada"],
                "tarefas": ["LCA"], "plano": "sagittal", "id": "volumeFilename"},
    # fastMRI+: as 3 tarefas do MRNet; LCA = lesão de grau alto. A versão bruta já inclui a inversão vertical.
    "fastmri": {"dados": dados_fastmri, "pos_weight": pos_weight_fastmri, "versoes": ["bruta"],
                "tarefas": ["anormal", "LCA", "menisco"], "plano": "coronal", "id": "file"},
}


def criar_loader(cfg, subset, treino, args, persistente=False):
    ds = cfg["dados"](subset, treino, args)
    if args.limite:  # amostra sorteada para testes rápidos
        idx = np.random.RandomState(args.semente).choice(len(ds), min(args.limite, len(ds)), replace=False)
        ds = Subset(ds, np.sort(idx).tolist())
    return DataLoader(ds, batch_size=args.batch, shuffle=treino, num_workers=args.workers,
                      pin_memory=torch.cuda.is_available(),
                      persistent_workers=persistente and args.workers > 0)


def ids_do_loader(dl, coluna):
    ds = dl.dataset
    if isinstance(ds, Subset):
        return ds.dataset.df[coluna].iloc[ds.indices].to_numpy()
    return ds.df[coluna].to_numpy()


def treinar(args):
    cfg = DATASETS[args.dataset]
    tarefas = cfg["tarefas"]
    if args.versao not in cfg["versoes"]:
        raise SystemExit(f"--versao {args.versao} não existe para {args.dataset} (opções: {cfg['versoes']})")
    fixar_semente(args.semente)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saida = Path(args.saida) / (args.nome or f"{args.dataset}_proprio")
    saida.mkdir(parents=True, exist_ok=True)

    dl_treino = criar_loader(cfg, "treino", True, args, persistente=True)
    dl_ajuste = criar_loader(cfg, "ajuste", False, args, persistente=True)
    print(f"{args.dataset} ({cfg['plano']}, tarefas {tarefas}, entrada {args.versao}, "
          f"layer4 {'congelado' if args.congelar_resnet else 'ajustado'}) | treino: {len(dl_treino.dataset)} "
          f"| ajuste: {len(dl_ajuste.dataset)} | dispositivo: {dispositivo}")

    modelo = ResNetLSTM(n_tarefas=len(tarefas), oculto=args.oculto, ajustar_layer4=not args.congelar_resnet,
                        dropout=args.dropout).to(dispositivo)
    pw = cfg["pos_weight"]()
    print(f"pos_weight {dict(zip(tarefas, pw.round(decimals=2).tolist()))}")
    criterio = nn.BCEWithLogitsLoss(pos_weight=pw.to(dispositivo))
    otimizador = torch.optim.Adam(modelo.grupos_de_parametros(args.lr, args.lr_resnet),
                                  weight_decay=args.weight_decay)
    agendador = torch.optim.lr_scheduler.ReduceLROnPlateau(otimizador, mode="max", factor=0.3, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=dispositivo.type == "cuda")

    historico, melhor, sem_melhora = [], -np.inf, 0
    for epoca in range(1, args.epocas + 1):
        t0 = time.time()
        perda_tr, p_tr, y_tr = rodar_epoca(modelo, dl_treino, criterio, dispositivo, otimizador, scaler,
                                           desc=f"época {epoca} treino")
        perda_aj, p_aj, y_aj = rodar_epoca(modelo, dl_ajuste, criterio, dispositivo, desc=f"época {epoca} ajuste")
        m_tr = calcular_metricas(y_tr, p_tr, tarefas=tarefas)
        m_aj = calcular_metricas(y_aj, p_aj, tarefas=tarefas)
        historico += [linha_historico(epoca, "treino", perda_tr, m_tr),
                      linha_historico(epoca, "ajuste", perda_aj, m_aj)]
        pd.DataFrame(historico).to_csv(saida / "historico.csv", index=False)

        valor = m_aj.loc["média", "auc"]
        if np.isnan(valor):
            valor = m_aj.loc["média", "f1"]
        agendador.step(valor)
        melhorou = valor > melhor
        print(f"época {epoca:2d} | {time.time() - t0:5.0f}s | perda {perda_tr:.3f} / {perda_aj:.3f}"
              f" | acurácia {m_tr.loc['média', 'acuracia']:.3f} / {m_aj.loc['média', 'acuracia']:.3f}"
              f" | F1 {m_tr.loc['média', 'f1']:.3f} / {m_aj.loc['média', 'f1']:.3f}"
              f" | AUC {m_tr.loc['média', 'auc']:.3f} / {m_aj.loc['média', 'auc']:.3f}"
              f" | lr {otimizador.param_groups[0]['lr']:.0e}" + ("  *melhor" if melhorou else ""), flush=True)
        if melhorou:
            melhor, sem_melhora = valor, 0
            torch.save({"modelo": modelo.state_dict(), "epoca": epoca, "dataset": args.dataset,
                        "plano": cfg["plano"], "tarefas": tarefas, "n_tarefas": len(tarefas),
                        "oculto": args.oculto, "ajustar_layer4": not args.congelar_resnet,
                        "dropout": args.dropout, "versao": args.versao},
                       saida / "melhor_modelo.pt")
        else:
            sem_melhora += 1
            if sem_melhora >= args.paciencia:
                print(f"Sem melhora no ajuste há {args.paciencia} épocas: parando.")
                break

    del dl_treino, dl_ajuste
    gc.collect()
    ckpt = torch.load(saida / "melhor_modelo.pt", map_location=dispositivo, weights_only=True)
    modelo.load_state_dict(ckpt["modelo"])
    print(f"\nMelhor época: {ckpt['epoca']} (AUC média no ajuste = {melhor:.3f})")

    finais = {}
    for nome in ["treino", "ajuste"]:  # o teste fica para a avaliação final das hipóteses
        dl = criar_loader(cfg, nome, False, args)
        _, prob, y = rodar_epoca(modelo, dl, criterio, dispositivo, desc=f"avaliação {nome}")
        finais[nome] = calcular_metricas(y, prob, tarefas=tarefas)
        if nome == "ajuste":
            pred = pd.DataFrame(prob, columns=[f"p_{t}" for t in tarefas])
            pred.insert(0, cfg["id"], ids_do_loader(dl, cfg["id"]))
            pred[[f"y_{t}" for t in tarefas]] = y.astype(int)
            pred.to_csv(saida / "predicoes_ajuste.csv", index=False)
    tabela = pd.concat(finais, names=["conjunto"]).round(4)
    tabela.to_csv(saida / "metricas_finais.csv")
    return tabela


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--versao", default="bruta", choices=["bruta", "recortada"],
                   help="entrada: bruta ou (só KneeMRI) com o recorte central da E2, sem casar histograma")
    p.add_argument("--congelar-resnet", action="store_true", help="congela também o layer4 (só a Bi-LSTM aprende)")
    p.add_argument("--nome", help="subpasta de saída (padrão: <dataset>_proprio)")
    p.add_argument("--epocas", type=int, default=30)
    p.add_argument("--paciencia", type=int, default=5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-fatias", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-resnet", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--oculto", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--limite", type=int, default=0)
    p.add_argument("--semente", type=int, default=42)
    p.add_argument("--saida", default=str(PASTA / "saidas"))
    args = p.parse_args()
    tabela = treinar(args)
    print("\nResultado do melhor modelo (limiar 0,5):")
    print(tabela.to_string())


if __name__ == "__main__":
    main()
