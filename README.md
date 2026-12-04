# INF0413 - Seminário

## Título do Seminário
Classificação automática de ressonância do joelho com o MRNet

## Equipe:
202400492 - Rayane Araújo Cunha <br>
202504007 - Igor Nucada Felix de Souza <br>
202504022 - Nayane Januario Santos <br>
202504025 - Thwaverton Oliveira Martins

## Apresentações
1. https://canva.link/2qlupad4rcfk3ej <br>
2. https://canva.link/edct8b2kghduml6 <br>
3. https://canva.link/qpgufn3wcm55w9u <br>

## Resumo
A ressonância magnética (RM) é o exame de referência para lesões de joelho, mas cada exame tem dezenas de imagens em três planos, e a leitura manual é demorada e depende da experiência do radiologista. Este projeto segue a proposta da competição MRNet, da Universidade de Stanford: indicar, para cada exame, se ele é anormal e se há ruptura do ligamento cruzado anterior (LCA) ou do menisco. Cada corte da RM é preparado como um sinal e passa por uma ResNet50 pré-treinada no ImageNet, que extrai 2.048 características por fatia. Uma LSTM bidirecional relaciona as 32 fatias de cada plano, e uma regressão logística combina os planos sagital, coronal e axial. Treinado em uma GPU de notebook (RTX 3050, 6 GB), o modelo alcançou AUC média de **0,846** nos 120 exames da validação oficial (anormal 0,884, LCA 0,890, menisco 0,765), abaixo do MRNet original (0,916) e com o mesmo padrão: menisco foi a tarefa mais difícil. Além do proposto, testamos a generalização em dois hospitais externos, o KneeMRI (Croácia) e o fastMRI+ (Nova York). O modelo perdeu desempenho fora de Stanford. Uniformizar as imagens externas quase não ajudou, e treinar com os dados do próprio hospital deu os melhores números, sem diferença estatisticamente significativa. No fastMRI+, a ordem das fatias vinha invertida em relação ao MRNet; corrigi-la, com base só na anatomia, elevou a AUC média de 0,574 para 0,722 sem nenhuma mudança no modelo.

## Introdução
- **Motivação:** O diagnóstico por imagem é uma das principais ferramentas da medicina moderna, e o volume e a complexidade dos exames crescem a cada ano, aumentando a carga sobre os radiologistas. A RM de joelho é um bom exemplo: é o exame de referência para lesões de ligamento e de menisco, mas cada exame reúne três séries de imagens (sagital, coronal e axial) com 17 a 61 cortes cada, que o radiologista precisa analisar uma a uma. Lesões do LCA e do menisco estão entre as mais comuns do joelho, sobretudo em pessoas jovens e ativas. Um modelo capaz de indicar exames com sinais de anormalidade ou ruptura poderia ajudar a priorizar atendimentos e agilizar a conferência dos exames normais, sempre como apoio, e não como substituto, à decisão médica. Do ponto de vista da disciplina, o problema permite aplicar técnicas de processamento de sinais e imagens a dados reais, multidimensionais e com classes desbalanceadas.
- **Revisão bibliográfica:** Galeno et al. (2020) revisam o uso de redes neurais artificiais no apoio ao diagnóstico radiológico e concluem que elas são eficazes para detectar e classificar lesões em exames de imagem, desde que usadas como apoio ao médico. Antes do deep learning, abordagens com características extraídas manualmente já eram aplicadas à RM de joelho: Štajduhar et al. (2017) usaram descritores HOG e *gist* com SVM e Random Forest para detectar lesões do LCA, alcançando AUC de 0,894. Bien et al. (2018) publicaram o dataset MRNet, com 1.370 exames, e propuseram uma CNN (AlexNet) aplicada a cada corte, com as fatias agregadas por *max pooling* e os planos combinados por regressão logística; o modelo obteve AUC de 0,937 para anormalidade, 0,965 para LCA e 0,847 para menisco, com desempenho próximo ao de radiologistas. Na mesma base de Štajduhar et al., o MRNet chegou a AUC de 0,911 para o LCA. Pereira (2020) substituiu a agregação por uma ResNet50 seguida de uma LSTM bidirecional entre as fatias, chegando a 90,8% de acurácia para anormalidade. Azcona, McGuinness e Smeaton (2020) compararam arquiteturas no MRNet e mostraram que o *transfer learning* e uma estratégia de *data augmentation* bem ajustada são os fatores mais decisivos para o desempenho.
- **Objetivos:** O objetivo geral é desenvolver e avaliar, ao longo de quatro semanas, um classificador de RM de joelho que siga a proposta da competição MRNet. Os objetivos específicos são: (1) estudar o dataset MRNet e preparar os cortes como sinais (normalização, filtragem e realce de contraste); (2) implementar e treinar um modelo ResNet + LSTM bidirecional para as três tarefas (anormalidade, ruptura de LCA e ruptura de menisco); (3) combinar os três planos por regressão logística; e (4) avaliar o modelo pela métrica oficial da competição e comparar o resultado com o MRNet original.

## Metodologia
- **Conjunto de dados (*Dataset*):** Usamos o dataset público MRNet, da Universidade de Stanford (BIEN et al., 2018), extraído da literatura e não coletado pela equipe. O MRNet tem 1.370 exames de RM de joelho, dos quais 1.250 são públicos; cada exame tem três planos (sagital, coronal e axial) e três rótulos: anormal, ruptura de LCA e ruptura de menisco. Os 1.130 exames de treino foram divididos em **904 de treino** (ajuste dos pesos) e **226 de ajuste** (escolha da época e treino da fusão). Os **120 exames da validação oficial** serviram de teste final e foram usados uma única vez. As classes são desbalanceadas: cerca de 81% dos exames de treino são anormais, 18% têm ruptura de LCA e 35% ruptura de menisco (tabela em `resultados/tabelas/prevalencia.csv`).
- **Preparação do sinal:** normalização da intensidade por exame (corte nos percentis 1 e 99 e escala para [0, 1]), filtro de mediana 3 × 3 e realce de contraste local (CLAHE), estes dois opcionais no treino (`--filtro` e `--clahe`). Cada plano é reduzido a 32 fatias escolhidas em intervalos iguais, sem interpolação, e cada fatia é convertida para o formato da ResNet50 (3 canais, 224 × 224, padronização do ImageNet). No treino, um *data augmentation* aplica a mesma transformação a todas as fatias do exame: rotação de até ±25°, deslocamento de até 25 pixels, espelhamento horizontal e recorte aleatório.
- **Modelo:** um modelo por plano (`treinamento/modelo.py`). A ResNet50 pré-treinada no ImageNet extrai 2.048 características de cada fatia; os blocos iniciais (até o layer3) ficam congelados e só o último bloco (layer4) é ajustado, com taxa de aprendizado 1e-5. Uma LSTM bidirecional de uma camada (256 unidades em cada sentido) lê as 32 fatias nos dois sentidos; os últimos estados dos dois sentidos (512 valores) passam por *dropout* de 0,3 e por uma camada linear que dá as 3 saídas. Treino: Adam (taxa 1e-4 na Bi-LSTM, *weight decay* 1e-4), perda BCE com peso para a classe positiva, *batch* de 4 exames, corte do gradiente em 1,0, redução da taxa quando o ajuste estabiliza e parada antecipada após 5 épocas sem melhora (máximo de 30). A arquitetura ResNet50 + Bi-LSTM segue Pereira (2020).
- **Fusão dos planos:** para cada tarefa, uma regressão logística combina as probabilidades dos três planos. Ela é treinada nos 226 exames de ajuste, que os modelos de cada plano não usaram para aprender os pesos (`treinamento/fusao.py`).
- **Métricas:** a métrica da competição, a média das AUCs das três tarefas. A AUC é a chance de um exame positivo receber nota maior que um negativo (0,5 = acaso, 1 = separação perfeita) e não depende de limiar. Também reportamos acurácia e F1 com limiar 0,5, e intervalos de confiança de 95% por *bootstrap* com 2.000 reamostragens.
- **Validação externa (além do escopo inicial):** o modelo foi testado em dois hospitais que não participaram do treino (`generalizacao/`).
  - **KneeMRI** (Rijeka, Croácia; ŠTAJDUHAR et al., 2017): 917 exames sagitais, tarefa de LCA (ruptura parcial ou completa). Avaliado com o modelo sagital do MRNet. Divisão: 642 treino, 137 ajuste, 138 teste.
  - **fastMRI+** (NYU Langone, Nova York; KNOLL et al., 2020; ZHAO et al., 2022): 1.172 volumes coronais com rótulos derivados das anotações do fastMRI+ para as três tarefas. Avaliado com o modelo coronal do MRNet. Divisão por paciente: 822 treino, 173 ajuste, 177 teste.
  - Em cada hospital, comparamos três estratégias: (1) usar o modelo do MRNet sem ajuste; (2) **uniformizar** as imagens externas para parecerem com as de Stanford (recorte ou escala e casamento de histograma), escolhendo os parâmetros só com exames de treino e sem rótulos; e (3) **treinar um modelo próprio** com a mesma arquitetura e os exames de treino do hospital. Antes de tudo, a orientação das imagens foi padronizada para a do MRNet. O teste de cada hospital foi usado uma única vez, e as diferenças entre estratégias foram testadas por *bootstrap* pareado.
- **Fluxograma:**

```mermaid
flowchart LR
    A["1. Exame MRNet<br/>3 planos"] --> B["2. Preparar o sinal<br/>32 fatias, 224 × 224"]
    B --> C["3. ResNet50 + Bi-LSTM<br/>um modelo por plano"]
    C --> D["4. Fusão dos planos<br/>regressão logística"]
    D --> E["5. Validação oficial<br/>média das 3 AUCs"]
    C --> F["6. Validação externa<br/>KneeMRI e fastMRI+"]
    F --> G["sem ajuste · uniformizada · treino local"]
```

## Resultados
**1. Desempenho na base original (validação oficial, 120 exames).** AUC por plano e da fusão; em negrito, a maior de cada tarefa.

| Tarefa | Sagital | Coronal | Axial | Fusão | IC 95% da fusão |
|---|---:|---:|---:|---:|---:|
| Anormal | **0,899** | 0,819 | 0,862 | 0,884 | 0,80 – 0,95 |
| LCA | 0,845 | 0,806 | 0,871 | **0,890** | 0,83 – 0,95 |
| Menisco | 0,733 | 0,718 | **0,791** | 0,765 | 0,68 – 0,85 |
| **Média** | 0,826 | 0,781 | 0,841 | **0,846** | — |

Com limiar 0,5, a fusão teve acurácia de 88,3% em anormal, 78,3% em LCA e 71,7% em menisco (`treinamento/saidas/fusao/metricas_valid_oficial.csv`). Os intervalos de confiança se sobrepõem: a fusão não é significativamente melhor que o plano axial sozinho (0,841). As melhores épocas, escolhidas no ajuste, foram a 5ª (sagital), a 10ª (coronal) e a 7ª (axial). Na fusão, o plano sagital pesa mais em anormal e menisco, e o axial em LCA (`treinamento/saidas/fusao/pesos.csv`).

![Etapas da preparação do sinal](resultados/figuras/04_etapas_do_sinal.png)

**2. Generalização para outros hospitais (testes finais).** A referência é o mesmo modelo nos 120 exames da validação oficial de Stanford.

| AUC | Stanford (referência) | Sem ajuste | Uniformizada | Treino local |
|---|---:|---:|---:|---:|
| KneeMRI, LCA (sagital, 138 exames) | 0,845 | 0,749 | 0,768 | **0,784** |
| fastMRI+, média das 3 tarefas (coronal, 177 volumes) | 0,781 | 0,767 | 0,742 | **0,797** |

- **O modelo perde desempenho fora de Stanford.** Como o MRNet sem ajuste não treinou com nenhum exame externo, ele pode ser avaliado em todos os volumes, o que dá a estimativa mais estável da queda: 0,845 → **0,611** no KneeMRI (917 exames, −0,23) e 0,781 → **0,722** no fastMRI+ (1.172 volumes, −0,06). Nos subconjuntos menores o valor varia bastante (no KneeMRI, 0,559 no ajuste e 0,749 no teste).
- **A uniformização não resolve.** No KneeMRI, +0,019 no teste (p = 0,51). No fastMRI+, −0,025 na média (p = 0,15) e piora significativa em anormal (−0,033, p = 0,04).
- **O treino local teve os melhores números, mas sem diferença significativa** em relação ao MRNet sem ajuste: +0,035 no KneeMRI (p = 0,45) e +0,030 no fastMRI+ (p = 0,30). No fastMRI+, o modelo local chegou a 0,898 em LCA.
- Curvas ROC: [KneeMRI](generalizacao/saidas/e4_kneemri/teste/roc.png) e [fastMRI+](generalizacao/saidas/e4_fastmri/teste/roc.png). Tabelas completas, com IC e p-valores, em `generalizacao/saidas/e4_*/teste/`.

**3. Ordem das fatias no fastMRI+.** Na primeira execução no fastMRI+, o MRNet teve AUC de 0,485 em LCA, abaixo do acaso. A causa era a ordem das fatias coronais, gravada no sentido oposto ao do MRNet; a Bi-LSTM lê a sequência, então lia o joelho de trás para frente sem gerar nenhum erro. A ordem foi escolhida pela anatomia, sem usar rótulos: o perfil de contornos ao longo das fatias tinha correlação de −0,477 com o do MRNet na ordem gravada e de 0,985 na ordem invertida, e 99 de 100 volumes de treino preferiram a ordem invertida. Como controle, 99 de 100 exames do MRNet preferiram a própria ordem; no KneeMRI, o teste não distinguiu as ordens e nenhuma inversão foi aplicada. Resultado em todos os 1.172 volumes, com o mesmo modelo e os mesmos pesos:

| fastMRI+ (1.172 volumes) | Ordem gravada | Fatias invertidas |
|---|---:|---:|
| Anormal | 0,657 | **0,781** |
| LCA | 0,485 | **0,700** |
| Menisco | 0,578 | **0,686** |
| **Média** | 0,574 | **0,722** (+0,148) |

Detalhes de todas as decisões em [`generalizacao/resultados/relatorio_fastmri.md`](generalizacao/resultados/relatorio_fastmri.md).

## Discussão
Comparamos os resultados com os trabalhos citados na Introdução. A comparação é de contexto: as arquiteturas são diferentes e os conjuntos de avaliação não são os mesmos.

| AUC | Bien et al. (2018) | Este projeto | Diferença |
|---|---:|---:|---:|
| Stanford: anormal | 0,937 | 0,884 | −0,053 |
| Stanford: LCA | 0,965 | 0,890 | −0,075 |
| Stanford: menisco | 0,847 | 0,765 | −0,082 |
| **Stanford: média** | **0,916** | **0,846** | **−0,070** |
| KneeMRI (LCA): sem retreinar | 0,824 | 0,749 | −0,075 |
| KneeMRI (LCA): com os dados do KneeMRI | 0,911 | 0,784 | −0,127 |

- **Bien et al. (2018):** nosso modelo ficou abaixo do MRNet original nas três tarefas, mas repetiu o mesmo padrão. Menisco foi a tarefa mais difícil nos dois trabalhos, o desempenho caiu em outro hospital e os dados locais melhoraram o resultado. O artigo usou AlexNet com *max pooling* entre as fatias e avaliou no teste oculto de Stanford, que não é público; usamos a validação oficial. No KneeMRI, o artigo avaliou 183 exames, e nós 138. A queda que medimos em todos os 917 exames do KneeMRI (−0,23) é maior que a do artigo (0,965 → 0,824).
- **Štajduhar et al. (2017):** com descritores HOG e *gist* e um SVM, chegaram a AUC de 0,894 para LCA no KneeMRI. Nosso modelo treinado no KneeMRI ficou em 0,784 (IC 0,67 – 0,88), com outra divisão dos exames e outro protocolo de avaliação.
- **Pereira (2020):** usando a mesma arquitetura ResNet50 + Bi-LSTM, relatou 90,8% de acurácia em anormal; nossa fusão teve 88,3%. Os resultados são próximos, embora a divisão dos dados e o pré-processamento sejam diferentes.
- **Azcona, McGuinness e Smeaton (2020):** apontam o *transfer learning* e o *data augmentation* como os fatores mais decisivos. Usamos os dois (ResNet50 do ImageNet e augmentation igual em todas as fatias), mas não fizemos uma ablação que comprove o efeito de cada um.
- **Galeno et al. (2020):** defendem as redes neurais como apoio, e não substituto, ao radiologista. A queda fora de Stanford reforça esse ponto: antes de usar um modelo em outro hospital, é preciso validá-lo com os exames de lá. O caso da ordem das fatias mostra que diferenças de formato entre bases podem derrubar o desempenho sem gerar nenhum erro de execução.

## Conclusão
Os quatro objetivos específicos foram cumpridos: (1) os cortes foram preparados como sinais (normalização, filtro de mediana, CLAHE e 32 fatias por plano); (2) o modelo ResNet50 + Bi-LSTM foi implementado e treinado para as três tarefas; (3) os três planos foram combinados por regressão logística; e (4) o modelo foi avaliado pela métrica oficial e comparado com o MRNet original. O desempenho ficou abaixo da referência (AUC média de 0,846 contra 0,916), com treino em uma GPU de notebook, e confirmou a expectativa do Resumo de melhor resultado em anormalidade e LCA do que em menisco. Nenhum plano foi o melhor em todas as tarefas, e a fusão teve a melhor média, sem diferença significativa para o plano axial.

Além do escopo inicial, a validação externa mostrou que o modelo perde desempenho em outros hospitais, que uniformizar as imagens não compensa essa perda e que treinar com dados locais tende a ajudar, embora sem significância estatística com os tamanhos de teste disponíveis. A principal lição do projeto é que a compatibilidade dos dados pesa tanto quanto a arquitetura: corrigir a ordem das fatias valeu +0,15 de AUC, mais que qualquer ajuste de intensidade ou escala. Como trabalhos futuros, ficam o ajuste fino do modelo do MRNet com dados de cada hospital, testes externos maiores e uma ablação do *transfer learning* e do *data augmentation*.

## Referências
AZCONA, D.; MCGUINNESS, K.; SMEATON, A. F. A comparative study of existing and new deep learning methods for detecting knee injuries using the MRNet dataset. In: INTERNATIONAL CONFERENCE ON INTELLIGENT DATA SCIENCE TECHNOLOGIES AND APPLICATIONS (IDSTA), 2020, Valencia. **Proceedings** [...]. IEEE, 2020. p. 149-155. DOI: 10.1109/IDSTA50958.2020.9264030.

BIEN, N. et al. Deep-learning-assisted diagnosis for knee magnetic resonance imaging: development and retrospective validation of MRNet. **PLOS Medicine**, v. 15, n. 11, e1002699, 2018. DOI: 10.1371/journal.pmed.1002699.

GALENO, R. S. et al. Redes neurais artificiais aplicadas no apoio ao diagnóstico radiológico: avanços tecnológicos na prática médica. In: CONGRESSO INTERNACIONAL TRANSDISCIPLINAR (CONITRA), 1., 2020. **Anais** [...]. Doity, 2020. Disponível em: https://doity.com.br/anais/congresso-internacional-transdisciplinar-conitra/trabalho/127937. Acesso em: 5 nov. 2026.

KNOLL, F. et al. fastMRI: a publicly available raw k-space and DICOM dataset of knee images for accelerated MR image reconstruction using machine learning. **Radiology: Artificial Intelligence**, v. 2, n. 1, e190007, 2020. DOI: 10.1148/ryai.2020190007.

PEREIRA, L. H. V. **Convolutional Neural Networks for the Classification of 3D Medical Images**. 2020. Dissertação (Mestrado em Engenharia Biomédica) – Instituto Superior Técnico, Universidade de Lisboa, Lisboa, 2020. Disponível em: https://scholar.tecnico.ulisboa.pt/records/Aq1ux3lpWyQZXiJ_FTtaXEeYVtL4i3mTQumX. Acesso em: 5 nov. 2026.

STANFORD ML GROUP. **MRNet: Knee MRI's**. Redivis, 2018. Disponível em: https://stanford.redivis.com/datasets/4a2c-4cpkzrn2c. Acesso em: 5 nov. 2026.

ŠTAJDUHAR, I. et al. Semi-automated detection of anterior cruciate ligament injury from MRI. **Computer Methods and Programs in Biomedicine**, v. 140, p. 151-164, 2017. DOI: 10.1016/j.cmpb.2016.12.006.

ZHAO, R. et al. fastMRI+, Clinical pathology annotations for knee and brain fully sampled magnetic resonance imaging data. **Scientific Data**, v. 9, art. 152, 2022. DOI: 10.1038/s41597-022-01255-z.
