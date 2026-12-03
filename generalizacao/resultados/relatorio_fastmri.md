# fastMRI+: alterações nos dados e pontos de decisão

Este relatório foi escrito para a revisão do grupo. Ele registra tudo o que foi feito nos dados do fastMRI+ para adequá-los ao modelo do MRNet, e as escolhas tomadas sem consulta durante a execução noturna.

Os itens marcados com **✅ DECIDIDO** foram revisados pelo grupo em 01/12/2026: D1, D2, D3, D6 e D7 confirmados; D4 (teste) e D5 (apagar os brutos) autorizados e feitos.

Os números da seção de resultados são preenchidos quando o pipeline termina (ver `S:/dados_psi/fastmri/pipeline.log`).

---

## 1. Dados usados

- **Origem:** fastMRI, joelho, *singlecoil* (NYU Langone, Siemens 1,5 e 3 T).
  - Arquivos `knee_singlecoil_val.tar.xz` (16 GB, 199 volumes) e `knee_singlecoil_train.tar.xz` (78 GB, 973 volumes).
  - Plano **coronal** apenas, em duas sequências: PD (`CORPD_FBK`) e PD com supressão de gordura (`CORPDFS_FBK`).
- **Rótulos:** anotações do fastMRI+ (licença MIT): caixas por fatia, feitas por um radiologista. Os 1.172 volumes revisados são exatamente os de train + val.
- **Termo de uso:** pesquisa interna e educação.
  - Não redistribuir as imagens; nada do fastMRI vai para o GitHub.
  - Citar Knoll et al. (2020) e Zhao et al. (2022).
  - Destruir as cópias ao fim do trabalho.

## 2. Alterações nos dados (na ordem em que acontecem)

| # | Alteração | Onde | Motivo |
|---|---|---|---|
| A1 | De cada `.h5`, guarda só a imagem reconstruída `reconstruction_esc`. O k-space é descartado. | `fastmri.py converter` | O modelo usa imagens; o k-space ocupa a maior parte dos 94 GB. |
| A2 | A imagem é dividida pelo máximo do próprio exame e salva em float16, com valores em [0, 1]. O máximo original fica em `volumes.csv`. | `fastmri.py converter` | Economia de disco. A normalização do modelo (percentis 1–99 por exame) é aplicada depois e não depende dessa escala. |
| A3 | **Inversão vertical** de todos os volumes. | `adaptador_fastmri.orientar`, nas duas versões | O fastMRI vem gravado com o fêmur embaixo. Duas evidências sem rótulo: o atlas de bordas coincide com o do MRNet só depois de invertido (correlação 0,80 contra 0,51 no treino), e as caixas do fastMRI+ só caem sobre a anatomia na imagem invertida. Esquerda/direita não importa, porque o treino do MRNet já usa flip horizontal. |
| A3b | **Inversão da ordem das fatias** (adicionada na madrugada, ver seção 7.1). | `adaptador_fastmri.orientar`, nas duas versões | A ordem das fatias coronais do fastMRI é a oposta da do MRNet. O perfil de bordas por fatia coincide com o do MRNet só com as fatias invertidas: correlação 0,985 contra −0,477, e 99 de 100 volumes do treino preferem a ordem invertida. Nenhum rótulo foi usado. A Bi-LSTM lê as fatias em sequência, então a ordem importa. |
| A4 | Redimensiona de 320 para 256 px e normaliza a intensidade pelos percentis 1–99 do exame. | versão **bruta** | Mesmo pré-processamento do MRNet. |
| A5 | Ajuste de escala ("afasta a câmera" com borda preta) pelo fator escolhido nos atlas de bordas. | versão **uniformizada** | H2 (geometria). Escolhido só com o treino: **0,975** (correlação 0,815 contra 0,802 sem ajuste), um ajuste pequeno. Antes da correção A3b a escolha tinha sido 0,95, porque as fatias centrais usadas no atlas mudam com a ordem. |
| A6 | Casamento de histograma com o coronal do MRNet (média de 200 exames de treino). | versão **uniformizada** | H2 (intensidade). |
| A7 | Reamostra para 32 fatias e aplica a mesma normalização do ImageNet do MRNet. | `FastMRIDataset` | Formato de entrada do modelo. |

**Limite conhecido da H2:** o coronal do MRNet é ponderado em T1, onde a medula óssea é clara. No PD-FS a medula é escura. O casamento de histograma é uma transformação crescente: aproxima a distribuição, mas não inverte o contraste de um tecido. Por isso os resultados são separados por aquisição.

## 3. Rótulos: como as anotações viram as 3 tarefas

| Tarefa | Definição usada | Observação |
|---|---|---|
| anormal | Qualquer anotação do fastMRI+, exceto `artifact` | Inclui derrame articular, edema ósseo, cartilagem, cistos etc., parecido com o "abnormal" amplo do MRNet. |
| LCA | `Ligament - ACL High Grade Sprain` | ✅ **D1** (abaixo). |
| menisco | `Meniscus Tear` ou `Displaced Meniscal Tissue` | |
| normal | Volume revisado sem nenhuma anotação | |

- **✅ DECIDIDO D1: LCA só de grau alto.** O "ACL tear" do MRNet corresponde melhor à lesão de grau alto. Com o grau baixo incluído, a prevalência sobe de cerca de 9% para cerca de 22%. A E4 também calcula a AUC com o grau baixo incluído (`extras.csv`, subgrupo "LCA incluindo grau baixo"), como análise de sensibilidade.
- **✅ DECIDIDO D2: rótulo por volume, não por joelho.** Quase todo paciente tem PD e PD-FS do mesmo joelho, e as anotações diferem entre as duas séries. No val, "anormal" aparece em 71% dos PD e em 84% dos PD-FS. Cada volume entra com o próprio rótulo, e as duas séries do paciente ficam sempre no mesmo subconjunto. Alternativas:
  - rótulo do paciente = qualquer série positiva;
  - usar só uma das sequências.

## 4. Divisão treino/ajuste/teste

- 70/15/15 **por paciente** (`patient_id` do `.h5`), estratificada pelo par (LCA, menisco) do paciente, com semente 42.
- Divisão salva em `S:/dados_psi/fastmri/split.csv`.

| Subconjunto | Volumes | Pacientes | anormal | LCA (grau alto) | menisco | LCA com grau baixo |
|---|---|---|---|---|---|---|
| treino | 822 | 388 | 81,6% | 8,5% (70) | 56,0% | 21,3% |
| ajuste | 173 | 83 | 83,2% | 8,1% (14) | 58,4% | 20,8% |
| teste | 177 | 85 | 87,0% | 9,6% (17) | 57,6% | 24,3% |

O ajuste tem só **14 volumes com LCA**, então as AUCs de LCA no ajuste têm intervalos largos.
- Todas as escolhas da E2 (escala e referência) usam só exames de treino e nenhum rótulo.

## 5. E3: modelo próprio

- Mesma receita do MRNet e do KneeMRI, com as 3 tarefas e pesos de classe por tarefa.
- **✅ DECIDIDO D3:** dois candidatos, e **os dois são avaliados na E4** (ajuste e teste). O escolhido pela regra é o principal (`proprio`); o outro entra como análise de sensibilidade (`proprio_congelada`), sem trocar o principal depois de ver o teste.
  - (a) Receita original, com o layer4 ajustado.
  - (b) layer4 congelado, a variante que venceu no KneeMRI.
  - Não há variante "só recortada", porque a geometria do fastMRI já é próxima da do MRNet (ver A5).
  - Fica o candidato de maior AUC média no ajuste, a mesma regra do KneeMRI, aplicada automaticamente por `avaliar.py`.
- A entrada é a **bruta**, já invertida.

## 6. E4: avaliação

- **Todos os volumes:** modelo coronal do MRNet, sem retreinar, nas versões bruta e uniformizada. Ele nunca viu nenhum rótulo do fastMRI, então todos os volumes são externos para ele. Igual ao KneeMRI.
- **Ajuste:** MRNet (bruta e uniformizada) contra o modelo próprio escolhido.
- **✅ D4: teste**, autorizado e avaliado uma única vez em 01/12/2026 (seção 7.6):
  `python generalizacao/avaliar.py --dataset fastmri --subset teste --confirmar-teste`
- **✅ D5: `.tar.xz` brutos apagados** em 01/12/2026 (94 GB em `S:/dados_psi/fastmri/raw`). Os 1.172 volumes convertidos bastam para o estudo; refazer a conversão exigiria baixar de novo.

## 7. Resultados

Rodada final em 01/12, de 02:18 a 07:39. O PC entrou em espera às 02:37, durante a E3; os treinos da E3 foram refeitos do zero às 06:16. Logs: `S:/dados_psi/fastmri/pipeline2.log` (E2, E1, E4 em todos) e `pipeline3.log` (E3, E4 no ajuste).

### 7.1 Correção feita durante a madrugada: ordem das fatias (A3b)

A primeira rodada (`pipeline.log`, terminada às 02:15) usou as fatias na ordem gravada. Ao conferir os resultados, o MRNet estava no acaso para LCA (AUC 0,485), e isso levou a checar a ordem das fatias.

- **Teste sem rótulos:** um "atlas" de bordas por fatia × linha (32 × 256), comparado com o do MRNet coronal.
  - Ordem gravada: correlação −0,018 (perfil por fatia −0,477).
  - Fatias invertidas: correlação 0,831 (perfil 0,985).
  - 99 de 100 volumes do treino preferem a ordem invertida. Como controle, 99 de 100 volumes do MRNet preferem a própria ordem.
- **Correção:** `orientar()` passou a inverter também a ordem das fatias, e todas as etapas a partir da E2 foram refeitas.
- **A primeira rodada ficou guardada** em `saidas/v1_ordem_gravada/` e `resultados/v1_ordem_gravada/`. Ela mostra quanto a ordem pesa para a Bi-LSTM:

| MRNet coronal, todos os 1.172 volumes (AUC) | Ordem gravada | **Ordem corrigida** |
|---|---|---|
| anormal | 0,657 | **0,781** |
| LCA | 0,485 | **0,700** |
| menisco | 0,578 | **0,686** |
| média | 0,574 | **0,722** |

- **KneeMRI (sagital): conferido, sem mudança.** O mesmo teste não distingue as duas ordens (atlas 0,716 nas duas). O próprio MRNet sagital mistura as duas ordens (58 de 100 volumes preferem a ordem do atlas), provavelmente porque tem joelhos esquerdos e direitos.

> ✅ **DECIDIDO D6: correção A3b aceita.** A escolha foi feita sem rótulos, como a A3. A melhora de AUC confirma depois que ela estava certa, mas não foi usada para decidir. Se o grupo preferir, a primeira rodada pode entrar na apresentação como exemplo de "erro silencioso de formato".

### 7.2 E2: escolhas da uniformização (só treino, sem rótulos)

- **Orientação vertical:** correlação 0,506 como gravado contra 0,802 invertido. A inversão se confirma.
- **Escala:** 0,975, com correlação 0,815 (sem ajuste: 0,802). Figura `e2f_03_escala.png`.
- **Referência de intensidade:** 200 exames de treino do MRNet coronal.

### 7.3 E4 em todos os volumes: MRNet coronal sem retreinar (H1 e H2)

Os 1.172 volumes contam, porque o MRNet nunca viu nenhum rótulo do fastMRI. IC 95% por bootstrap pareado (2.000 reamostragens).

| Modelo | anormal | LCA | menisco | **média** |
|---|---|---|---|---|
| MRNet no próprio MRNet (validação oficial, 120 exames) | 0,818 | 0,806 | 0,718 | **0,781** (0,708–0,845) |
| MRNet no fastMRI, bruta | 0,781 | 0,700 | 0,686 | **0,722** (0,697–0,747) |
| MRNet no fastMRI, uniformizada | 0,763 | 0,675 | 0,688 | **0,709** (0,681–0,735) |

| Diferença (uniformizada − bruta) | ΔAUC | IC 95% | p |
|---|---|---|---|
| anormal | −0,018 | −0,034 a −0,003 | 0,017 |
| LCA | −0,025 | −0,062 a 0,013 | 0,19 |
| menisco | +0,001 | −0,013 a 0,015 | 0,83 |
| média | −0,014 | −0,029 a 0,001 | 0,062 |

AUC por aquisição e por subgrupo, de `extras.csv`:

| Subgrupo | anormal (bruta / unif.) | LCA (bruta / unif.) | menisco (bruta / unif.) |
|---|---|---|---|
| PD (`CORPD_FBK`) | 0,778 / 0,783 | 0,771 / 0,755 | 0,741 / 0,747 |
| PD-FS (`CORPDFS_FBK`) | 0,757 / 0,698 | 0,618 / 0,581 | 0,636 / 0,628 |
| LCA incluindo grau baixo (254 positivos) | | 0,627 / 0,596 | |
| subconjunto treino | 0,790 / 0,773 | 0,691 / 0,663 | 0,689 / 0,695 |
| subconjunto ajuste | 0,760 / 0,747 | 0,592 / 0,590 | 0,653 / 0,634 |
| subconjunto teste | 0,759 / 0,726 | 0,832 / 0,801 | 0,710 / 0,699 |

**Leitura:**
- **H1:** o MRNet cai de 0,781 para 0,722 na média (cerca de −0,06), bem menos que no KneeMRI (cerca de −0,23). A queda maior é no LCA (−0,11).
- A queda se concentra no **PD-FS**. No PD, o MRNet fica perto do desempenho em Stanford para anormal e LCA.
- **H2 não se confirma no fastMRI:** a uniformização não melhora nada e piora um pouco, sobretudo "anormal" no PD-FS (0,757 → 0,698). Isso combina com o limite da seção 2: o casamento de histograma com um T1 não recupera o contraste do PD-FS.
- O LCA no subconjunto de ajuste (0,592) é bem mais baixo que no treino (0,691) e no teste (0,832). Com só 14 positivos no ajuste, é variação de amostra, como já tinha acontecido no KneeMRI.

### 7.4 E3: modelo próprio (treinado no fastMRI)

| Candidato | Épocas | Melhor época | AUC média no ajuste | anormal | LCA | menisco |
|---|---|---|---|---|---|---|
| (a) receita original, layer4 ajustado | 30 | 27 | **0,784** | 0,737 | 0,884 | 0,732 |
| (b) layer4 congelado | 30 | 30 | 0,767 | 0,738 | 0,815 | 0,747 |

- **Escolhido: (a)**, pela regra de maior AUC média no ajuste.
- Na primeira rodada, com a ordem errada, os dois tinham empatado (0,7540 contra 0,7537). Para o modelo próprio a ordem importa menos, porque ele aprende a ordem que recebe.
- ✅ **DECIDIDO D7: mantido o limite de 30 épocas.** Nenhum dos dois parou por early stopping. O (b) teve a melhor época justamente na última, então talvez ainda melhorasse. O limite de 30 é o mesmo da receita do MRNet e do KneeMRI; aumentá-lo só para o fastMRI quebraria a comparação. Alternativa: retreinar os dois com 50 épocas, cerca de 1 h 20.

### 7.5 E4 no ajuste: modelo próprio contra MRNet (173 volumes, 14 com LCA)

| Modelo | anormal | LCA | menisco | **média** |
|---|---|---|---|---|
| MRNet, bruta | 0,760 | 0,592 | 0,653 | **0,668** (0,592–0,742) |
| MRNet, uniformizada | 0,747 | 0,590 | 0,634 | **0,657** (0,577–0,734) |
| próprio (a) | 0,737 | 0,884 | 0,732 | **0,784** (0,727–0,838) |
| próprio congelado (b), sensibilidade | 0,738 | 0,815 | 0,747 | **0,767**; contra o MRNet bruta, +0,099 (p 0,003) |

| Diferença | anormal | LCA | menisco | média |
|---|---|---|---|---|
| próprio − MRNet bruta (H1) | −0,022 (p 0,55) | **+0,292** (p < 0,001) | +0,079 (p 0,064) | **+0,116** (0,055 a 0,181; p 0,001) |
| uniformizada − bruta (H2) | −0,012 (p 0,32) | −0,001 (p 0,98) | −0,018 (p 0,33) | −0,011 (p 0,54) |
| próprio − uniformizada | −0,010 (p 0,83) | +0,294 (p < 0,001) | +0,097 (p 0,032) | +0,127 (p 0,001) |

Por aquisição, no ajuste:

| Subgrupo | MRNet bruta | MRNet unif. | próprio |
|---|---|---|---|
| anormal, PD / PD-FS | 0,766 / 0,732 | 0,738 / 0,738 | 0,696 / 0,760 |
| LCA, PD / PD-FS | 0,707 / 0,470 | 0,717 / 0,459 | 0,844 / 0,900 |
| menisco, PD / PD-FS | 0,681 / 0,638 | 0,687 / 0,569 | 0,757 / 0,688 |
| LCA incluindo grau baixo | 0,568 | 0,612 | 0,727 |

**Leitura:**
- **H1:** o modelo treinado no próprio fastMRI supera o MRNet por +0,116 na média, quase todo no LCA. Em "anormal" o MRNet sem retreinar empata com o modelo próprio.
- No ajuste o MRNet está mais fraco no LCA (0,592) que no conjunto todo (0,700), então essa diferença provavelmente é maior no ajuste do que seria no teste.
- **H2:** nenhum efeito no ajuste (−0,011, p 0,54).

### 7.6 E4 no teste (D4, avaliado uma única vez em 01/12/2026 às 09:30)

177 volumes de 85 pacientes, com 17 positivos de LCA. O principal foi definido antes do teste pela regra do ajuste: a receita original (`proprio`). O candidato congelado é sensibilidade (D3).

| Modelo | anormal | LCA | menisco | **média** (IC 95%) |
|---|---|---|---|---|
| MRNet no próprio MRNet (validação oficial) | 0,818 | 0,806 | 0,718 | **0,781** (0,708–0,845) |
| MRNet, bruta | 0,759 | 0,832 | 0,710 | **0,767** (0,712–0,816) |
| MRNet, uniformizada | 0,726 | 0,801 | 0,699 | **0,742** (0,682–0,800) |
| **próprio (principal)** | 0,715 | 0,898 | 0,778 | **0,797** (0,738–0,852) |
| próprio congelado (sensibilidade) | 0,729 | 0,886 | 0,761 | **0,792** (0,732–0,846) |

| Diferença (AUC) | anormal | LCA | menisco | **média** |
|---|---|---|---|---|
| próprio − MRNet bruta (H1) | −0,044 (p 0,42) | +0,065 (p 0,16) | +0,068 (p 0,085) | **+0,030** (−0,029 a 0,089; p 0,30) |
| uniformizada − bruta (H2) | **−0,033** (p 0,039) | −0,031 (p 0,44) | −0,011 (p 0,51) | **−0,025** (−0,060 a 0,009; p 0,15) |
| próprio − uniformizada | −0,011 (p 0,85) | +0,096 (p 0,049) | +0,079 (p 0,053) | +0,055 (p 0,097) |
| próprio congelado − MRNet bruta | −0,030 (p 0,43) | +0,054 (p 0,33) | +0,051 (p 0,14) | +0,025 (p 0,37) |
| próprio − próprio congelado | −0,014 (p 0,77) | +0,012 (p 0,80) | +0,017 (p 0,53) | +0,005 (p 0,85) |

Por aquisição, no teste:

| Subgrupo | MRNet bruta | MRNet unif. | próprio | próprio congelado |
|---|---|---|---|---|
| anormal, PD / PD-FS | 0,752 / 0,646 | 0,719 / 0,610 | 0,682 / 0,693 | 0,698 / 0,676 |
| LCA, PD (7) / PD-FS (10) | 0,903 / 0,756 | 0,862 / 0,745 | 0,857 / 0,925 | 0,838 / 0,933 |
| menisco, PD / PD-FS | 0,785 / 0,648 | 0,796 / 0,604 | 0,785 / 0,764 | 0,783 / 0,724 |
| LCA incluindo grau baixo (43) | 0,676 | 0,633 | 0,699 | 0,624 |

**Leitura do teste:**
- **H1:** no teste, o modelo próprio fica só +0,030 acima do MRNet, **sem significância** (p 0,30). No ajuste eram +0,116.
  - A diferença vem do MRNet, não do modelo próprio: o modelo próprio é estável (0,784 no ajuste, 0,797 no teste).
  - O MRNet varia muito entre subconjuntos, sobretudo no LCA: 0,59 no ajuste, 0,69 no treino e 0,83 no teste.
  - É o mesmo padrão do KneeMRI, cujo teste também saiu "fácil" para o MRNet (+0,035, p 0,45).
  - Por isso, a estimativa mais confiável da queda do MRNet é a de **todos os volumes (seção 7.3)**: 0,781 → 0,722.
- **O modelo próprio ganha onde o MRNet mais sofre, no PD-FS:** LCA 0,925 contra 0,756, e menisco 0,764 contra 0,648. No PD os dois empatam.
- **H2 não se confirma:** a uniformização piora de novo, −0,025 na média, e de forma significativa em "anormal" (p 0,039). É consistente nos três recortes: todos os volumes, ajuste e teste.
- **Os dois candidatos do modelo próprio são equivalentes** (+0,005, p 0,85). A escolha entre eles não muda a conclusão.

### 7.7 Resumo para a apresentação

| | KneeMRI (sagital, LCA) | fastMRI+ (coronal, média das 3 tarefas) |
|---|---|---|
| MRNet no próprio MRNet | 0,845 | 0,781 |
| MRNet no externo, todos os volumes | 0,611 (−0,23) | 0,722 (−0,06) |
| MRNet uniformizado, todos os volumes | 0,636 (+0,025, p 0,07) | 0,709 (−0,014, p 0,06) |
| Teste: modelo próprio − MRNet bruta | +0,035 (p 0,45) | +0,030 (p 0,30) |

- A queda do MRNet fora de Stanford (H1) existe nos dois datasets e é bem maior no KneeMRI. Lá a sequência (PD-FS, Siemens 1,5 T) e a geometria diferem mais.
- A uniformização (H2) ajuda pouco no KneeMRI e nada no fastMRI.
- **Lição de formato:** a ordem das fatias (A3b) sozinha valeu +0,15 de AUC no fastMRI, mais que qualquer uniformização de intensidade ou escala.

### 7.8 O que sobrou

- Pastas de rodadas antigas que podem ser apagadas depois da revisão: `saidas/v1_ordem_gravada/` (primeira rodada completa) e `saidas/v2_interrompido/` (treino interrompido pela espera).
- Termo de uso do fastMRI: destruir as cópias (`S:/dados_psi/fastmri/volumes`) ao fim do trabalho.
