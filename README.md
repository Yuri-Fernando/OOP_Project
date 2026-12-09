# 🎯 VisionGuard — detecção de objetos em tempo real com disparo por eventos (YOLOv8 → ResNet → robustez adversarial)

### Python · YOLOv8 (Ultralytics) · OpenCV · PyTorch/torchvision (ResNet) · Matplotlib · Jupyter · OOP · Event-Driven Vision

[![ci](https://github.com/Yuri-Fernando/OOP_Project/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuri-Fernando/OOP_Project/actions/workflows/ci.yml)
![testes](https://img.shields.io/badge/testes%20adversariais-5-2a78d6)
![versão](https://img.shields.io/badge/vers%C3%A3o-v3.0-4a5563)
![license](https://img.shields.io/badge/license-n%C3%A3o%20definida-4a5563)

## Status

🟢 **Concluído — projeto de portfólio de Computer Vision (V1 detecção por eventos · V2 classificação ResNet · V3 Adversarial Computer Vision)**

O **VisionGuard** é um sistema de visão computacional em tempo real desenvolvido para detectar objetos e acionar ações apenas quando ocorre um **evento relevante**, evitando o processamento lógico e o armazenamento de detecções redundantes.

O projeto utiliza **YOLOv8**, OpenCV e uma arquitetura modular orientada a objetos para transformar a detecção convencional em um pipeline de visão baseado em eventos. A V2 adiciona um classificador **ResNet** sobre cada recorte detectado e a V3 adiciona avaliação e hardening contra ataques adversariais (5 testes em `tests/test_adversarial.py`, executados no CI).

---

## Descrição / Contexto

Em vez de processar e armazenar continuamente todas as detecções realizadas pela câmera, o sistema mantém o estado observado e gera uma saída somente quando identifica um **novo objeto-alvo**.

Fluxo principal:

```text
Webcam
   ↓
Frame
   ↓
YOLOv8
   ↓
Detecções
   ↓
Filtro de Classes
   ↓
Comparação com Estado Anterior
   ↓
Novo Objeto?
   ├── Não → Continua monitorando
   └── Sim → Evento
                    ↓
              Captura de imagem
                    ↓
              Visualização / Output
```

Essa abordagem reduz saídas redundantes e cria uma base para sistemas orientados a eventos.

> Nota sobre o nome: o repositório se chama `OOP_Project` porque nasceu como exercício de arquitetura orientada a objetos; o sistema implementado é o **VisionGuard**.

---

## 🧭 Origem do Projeto

O projeto começou (V1, março de 2026) como um pipeline de detecção YOLOv8 organizado em classes com responsabilidades separadas (detector, processador de regras, visualizador e orquestrador). A evolução seguiu três passos, cada um estritamente aditivo sobre o anterior:

1. **V1 — detecção orientada a eventos:** detectar, filtrar classes, comparar com o estado anterior e salvar só quando surge um objeto novo.
2. **V2 — classificação ResNet:** um segundo estágio de CNN sobre o recorte de cada objeto detectado, sem alterar o caminho de detecção.
3. **V3 — Adversarial Computer Vision:** medir quão fácil é enganar o classificador (FGSM, PGD, patch) e torná-lo mais robusto (adversarial training).

---

## 🎯 Objetivo

Demonstrar, de forma prática, como evoluir de um pipeline tradicional de detecção de objetos para uma arquitetura capaz de:

- Detectar objetos em tempo real;
- Filtrar classes relevantes;
- Identificar novos eventos;
- Evitar capturas redundantes;
- Organizar o código em módulos independentes;
- Separar inferência, regras de negócio e visualização;
- Criar uma base extensível para alertas, APIs e automações.

### Funcionalidades

- Detecção de objetos em tempo real com **YOLOv8**;
- Captura de vídeo por webcam;
- Arquitetura modular baseada em OOP;
- Processamento orientado a eventos;
- Identificação de novos objetos;
- Captura automática de imagens;
- Filtro de classes;
- Ignorar classes irrelevantes, como `person`;
- Visualização lado a lado de frame original e processado;
- Suporte a Jupyter Notebook;
- Armazenamento automático das detecções relevantes.

---

## 🔬 Linha de Pesquisa / Desenvolvimento

O que este projeto demonstra:

- Object Detection;
- YOLOv8;
- Computer Vision;
- OpenCV;
- Processamento em tempo real;
- Arquitetura orientada a objetos;
- Separação de responsabilidades;
- Event-Driven Architecture;
- State Comparison;
- Filtering Logic;
- Automatic Event Triggering;
- Processamento de imagens;
- Integração entre inferência e regras de negócio;
- Construção de pipelines modulares de visão computacional;
- Classificação de imagens e extração de features com ResNet (V2);
- Ataques adversariais, baselines de corrupção e adversarial training (V3).

---

## 🏗️ Arquitetura

O projeto foi organizado com separação clara de responsabilidades.

```text
                    ┌──────────────────┐
                    │     Webcam       │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │     Pipeline     │
                    │  Orchestration    │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │     Detector     │
                    │     YOLOv8       │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │    Processor     │
                    │ Filtering / Rules│
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Event Detection  │
                    │ State Comparison  │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │    Visualizer    │
                    │ Boxes / Labels   │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │      Output      │
                    │ Capture / Images │
                    └──────────────────┘
```

### Componentes

| Módulo | Função | Teste |
|---|---|---|
| `src/core/detector.py` | **Detector** — carrega o modelo YOLO, executa a inferência, processa os frames e retorna as detecções | demonstração em `demo.ipynb` |
| `src/core/processor.py` | **Processor** — aplica regras de negócio, filtra classes, ignora objetos irrelevantes, seleciona objetos-alvo, compara o estado atual com o anterior e determina quando um evento deve ser disparado | demonstração em `demo.ipynb` |
| `src/core/visualizer.py` | **Visualizer** — desenha bounding boxes, exibe labels, prepara a visualização dos frames e compara frame original e processado | demonstração em `demo.ipynb` |
| `src/core/pipeline.py` | **Pipeline** — integra os demais componentes em um fluxo único | demonstração em `demo.ipynb` |
| `src/core/classifier_v2.py` | **ResNetClassifier** (V2) | demonstração em `demo_v2.ipynb` |
| `src/core/pipeline_v2.py` | **VisionPipelineV2** (V2) | demonstração em `demo_v2.ipynb` |
| `src/adversarial/*.py` | ataques, corrupções, avaliação de robustez e adversarial training (V3) | `tests/test_adversarial.py` (CI) |

Fluxo do Pipeline:

```text
Capture
   ↓
Detect
   ↓
Process
   ↓
Evaluate Event
   ↓
Visualize
   ↓
Save Output
```

### Versão 2.0 — Extensão de Arquitetura

A V1 para no YOLO: detectar, filtrar, desenhar. A V2 mantém esse pipeline intacto e adiciona
um segundo estágio de CNN sobre ele — um classificador **ResNet** rodando sobre o recorte de
cada objeto detectado.

```text
VisionGuard
     │
     ├── YOLOv8 → Object Detection
     │
     └── ResNet → Image Classification / Feature Extraction
```

O que foi adicionado:

- `src/core/classifier_v2.py` — **ResNetClassifier**: encapsula uma ResNet pré-treinada do
  `torchvision` (`resnet18` por padrão, com suporte a `resnet34`/`resnet50`) e expõe:
  - `classify(crop)` → top-k rótulos ImageNet + confiança para o recorte de um objeto detectado;
  - `extract_features(crop)` → embedding da penúltima camada (feature extraction), disponível
    para casos futuros de busca por similaridade.
- `src/core/pipeline_v2.py` — **VisionPipelineV2**: estende `VisionPipeline` (V1 permanece
  intacta) e, após o fluxo existente de detectar → filtrar → desenhar, roda o classificador
  ResNet sobre o recorte de cada detecção-alvo, adicionando o campo `resnet_classification`.
- `demo_v2.ipynb` — mesmo fluxo de webcam do `demo.ipynb`, agora exibindo a classificação
  ResNet ao lado do rótulo bruto do YOLO/COCO a cada novo evento.
- `requirements_v2.txt` — adiciona `torch` e `torchvision` às dependências da V1.

Por quê: a detecção de objetos (YOLO) responde *"onde está, e qual classe do COCO é?"*. Adicionar um
estágio de classificação com rede residual sobre cada recorte responde uma pergunta mais
específica — uma categoria ImageNet mais granular, além de um embedding que pode futuramente
sustentar busca por similaridade entre objetos detectados — sem alterar nem impactar o
caminho de detecção já existente (a V2 é estritamente aditiva: `Detector`, `DetectionProcessor`,
`Visualizer` e `VisionPipeline` da V1 continuam inalterados).

| | V1 | V2 |
|---|---|---|
| Estágios | Apenas detecção YOLOv8 | Detecção YOLOv8 + classificação ResNet |
| Saída por detecção | Rótulo COCO + confiança | Rótulo COCO + top-k rótulos ImageNet (ResNet) |
| Feature extraction | — | Embedding ResNet via `extract_features` |

### Versão 3.0 — Adversarial Computer Vision

A V2 respondeu *"o que é este objeto?"* com mais precisão (ResNet). A V3
pergunta *"quão fácil é enganar essa resposta?"* — e depois torna o modelo
mais difícil de enganar. A detecção YOLO (V1) e a classificação ResNet (V2)
continuam intactas; a V3 é uma camada de avaliação e hardening por cima
(`src/adversarial/`).

O que foi adicionado:

- `src/adversarial/fgsm.py` — **FGSM** (Goodfellow et al., 2015) sobre as
  logits do classificador, com o gradiente real do modelo.
- `src/adversarial/pgd.py` — **PGD** (Madry et al., 2018), o ataque de
  referência ("first-order adversary"), com random start e projeção
  L-infinito.
- `src/adversarial/patch.py` — **adversarial patch**: recorte quadrado
  otimizado (dirigido ou não), modelando adesivos físicos.
- `src/adversarial/corruptions.py` — baselines **não-adversariais**
  (ruído gaussiano, brilho, blur) para separar fragilidade geral de
  fragilidade adversarial específica.
- `src/adversarial/robustness_eval.py` — `evaluate_robustness` (acurácia
  limpa vs. cada ataque/corrupção no mesmo `epsilon`) + `adversarial_gap`
  (quanto o PGD é pior que ruído gaussiano do mesmo tamanho).
- `src/adversarial/adversarial_training.py` — **adversarial training**
  (fine-tune em limpo + PGD).
- `adversarial_v3.ipynb` — walkthrough com ResNet-18 (mesmo backbone da V2).
- `requirements_v3.txt`, 5 testes (`tests/test_adversarial.py`, CNN
  minúsculo + tensores sintéticos, rápidos, mas exercitando os ataques
  reais).

```text
imagem normal ──▶ YOLOv8 ──▶ crop ──▶ ResNet ──▶ classe
imagem + δ (FGSM/PGD/patch) ──▶ ResNet ──▶ classe errada
       │
       ▼
adversarial training ──▶ ResNet mais robusta
```

Por quê: um classificador de visão em produção não é só *treinar → accuracy →
deploy*. É *treinar → atacar → medir robustez → mitigar → monitorar*. A V3
implementa esse ciclo. O módulo também alimenta o **robustness gate** do
Argus (via ThemisAI `run_security_assessment`) — um modelo de visão frágil
não é promovido a produção.

---

## ⚙️ Funcionamento

O principal diferencial do VisionGuard está na lógica orientada a eventos.

Em um sistema convencional:

```text
Frame 1 → Detecção → Salvar
Frame 2 → Detecção → Salvar
Frame 3 → Detecção → Salvar
Frame 4 → Detecção → Salvar
```

Isso pode gerar grande quantidade de informações redundantes.

No VisionGuard:

```text
Frame 1 → Objeto detectado
Frame 2 → Mesmo objeto → Ignorar
Frame 3 → Mesmo objeto → Ignorar
Frame 4 → Novo objeto → EVENTO
```

Resultado:

```text
Novo objeto
   ↓
Evento
   ↓
Captura
   ↓
Output
```

Essa lógica cria uma base para aplicações de monitoramento em que o evento, e não cada frame, é o principal elemento de interesse.

### Exemplo de uso

A implementação atual considera objetos como:

```text
cell phone
```

como alvo de detecção, enquanto classes irrelevantes podem ser ignoradas.

Exemplo:

```text
New detection: ['cell phone']
        ↓
outputs/detect_1700000000.jpg
```

O arquivo é salvo somente quando um novo objeto relevante é identificado.

### Outputs

As imagens associadas a novos eventos são armazenadas automaticamente em:

```text
outputs/
├── detect_1700000000.jpg
├── detect_1700000005.jpg
└── ...
```

O sistema evita salvar imagens quando a detecção corresponde ao mesmo estado observado anteriormente. A pasta `outputs/` é gerada em tempo de execução e não é versionada.

---

## 🧠 Verificação / Modelagem

| Camada | O que prova | Resultado |
|---|---|---|
| `tests/test_adversarial.py` (5 testes) | FGSM, PGD, patch, corrupções e avaliação de robustez rodam sobre um CNN minúsculo com tensores sintéticos, exercitando os ataques reais | executados no CI (`.github/workflows/ci.yml`, CPU torch, Python 3.10) |
| `demo.ipynb` / `demo_v2.ipynb` | fluxo de webcam ponta a ponta (V1 e V2) | demonstração manual; exige webcam, sem teste automatizado |
| `adversarial_v3.ipynb` | walkthrough da V3 com ResNet-18 | demonstração em notebook |

---

## 🧪 Desenvolvimento Experimental

```text
V1 detecção + eventos ──▶ V2 classificação ResNet ──▶ V3 ataque · medição · hardening
```

Achados registrados no próprio projeto (ver Limitações): smartwatches podem ser classificados como `cell phone` pelo modelo COCO, e a comparação de estado é simples (sem tracking persistente), o que motivou a lista de melhorias futuras.

---

## 🛠️ Tecnologias

| Categoria | Tecnologia |
|---|---|
| Linguagem | Python |
| Computer Vision | OpenCV |
| Object Detection | Ultralytics YOLOv8 |
| Classificação (V2) | PyTorch · torchvision (ResNet-18/34/50) |
| Visualização | Matplotlib |
| Experimentação | Jupyter Notebook |
| Testes / CI | pytest · GitHub Actions |
| Arquitetura | Object-Oriented Programming |
| Paradigma | Event-Driven Processing |

---

## 📊 Resultados

O repositório não publica métricas de acurácia ou de robustez medidas. O que existe de verificável é a suíte de 5 testes adversariais executada no CI e os notebooks de demonstração. Métricas numéricas de robustez dependem de rodar `adversarial_v3.ipynb` localmente.

---

## 🚀 Aplicações

A arquitetura pode servir como base para:

- **Surveillance** — captura apenas quando novos objetos ou eventos relevantes surgem.
- **Industrial Monitoring** — monitoramento orientado a eventos em ambientes industriais.
- **Robotics** — percepção baseada em mudanças significativas no ambiente.
- **Smart Automation** — acionamento de workflows a partir de eventos visuais.
- **Event-Driven Vision** — integração de visão computacional com APIs, webhooks, alertas, mensageria e sistemas de automação.

---

## 🔭 Visão de Longo Prazo

```text
Detecção por eventos (V1)
   ↓
Classificação e embeddings (V2)
   ↓
Robustez adversarial (V3)
   ↓
Tracking multiobjeto · API · alertas · persistência de eventos
   ↓
Edge deployment (Jetson Nano / Raspberry Pi)
```

---

## 🗺️ Roadmap

- **V1 — Detecção orientada a eventos** ✅ Concluída — `src/core/` + `demo.ipynb`.
- **V2 — Classificação ResNet** ✅ Concluída — `classifier_v2.py`, `pipeline_v2.py`, `demo_v2.ipynb`.
- **V3 — Adversarial Computer Vision** ✅ Concluída — `src/adversarial/`, `adversarial_v3.ipynb`, 5 testes no CI.
- **Tracking, API e alertas** ⏳ Planejada — itens listados em Próximos Passos.

---

## 🕓 Histórico e Mudanças

| Versão | Data | O que mudou |
|---|---|---|
| V1 | 2026-03-19 | Commit inicial do VisionGuard: detecção em tempo real com YOLOv8 e disparo por eventos |
| V2 | 2026-09-04 | Classificação ResNet sobre o recorte de cada detecção |
| V3 | 2026-09-10 | Adversarial Computer Vision (FGSM/PGD/patch, robustez, adversarial training) e workflow de CI |

---

## 🔮 Próximos Passos

Concluídos nesta versão: ✅ YOLOv8 · ✅ OpenCV · ✅ detecção em tempo real · ✅ arquitetura OOP · ✅ filtro de classes · ✅ event-based triggering · ✅ comparação com estado anterior · ✅ captura automática de novas detecções · ✅ visualização · ✅ notebook de demonstração · ✅ armazenamento de outputs · ✅ estrutura modular · ✅ classificação ResNet (V2) · ✅ camada adversarial (V3).

Melhorias futuras:

- Object Tracking com DeepSORT;
- Tracking multiobjeto;
- API com FastAPI;
- Alertas via Telegram;
- Integração com Webhooks;
- Logging estruturado;
- Persistência dos eventos em banco de dados;
- Dashboard de eventos;
- Modelos customizados para objetos específicos;
- Edge deployment;
- Execução em Jetson Nano;
- Execução em Raspberry Pi;
- Integração com sistemas de automação;
- Pipeline de analytics sobre os eventos detectados.

---

## ▶️ Como rodar localmente

Requisitos:

- Python;
- Webcam;
- Jupyter Notebook ou Jupyter Lab;
- Dependências do projeto.

```bash
# V1 — dependências mínimas
pip install ultralytics opencv-python matplotlib

# V2 / V3 — inclui torch e torchvision
pip install -r requirements_v2.txt
pip install -r requirements_v3.txt

# Testes adversariais (os mesmos do CI)
pip install pytest numpy
pytest tests/test_adversarial.py -q
```

| Notebook | O que roda |
|---|---|
| `demo.ipynb` | V1 — detecção por eventos com webcam; execute todas as células |
| `demo_v2.ipynb` | V2 — mesmo fluxo com classificação ResNet (instale `requirements_v2.txt` antes) |
| `adversarial_v3.ipynb` | V3 — walkthrough adversarial com ResNet-18 |

Controles durante a execução pelo Jupyter:

- Utilize o botão de parada do notebook para interromper o processamento;
- O sistema deve liberar a câmera após a interrupção.

---

## 📁 Estrutura do repositório

```text
OOP_Project/
├── src/
│   ├── core/
│   │   ├── detector.py          # Detector YOLOv8
│   │   ├── processor.py         # regras, filtro de classes e eventos
│   │   ├── visualizer.py        # bounding boxes e labels
│   │   ├── pipeline.py          # orquestração V1
│   │   ├── classifier_v2.py     # ResNetClassifier (V2)
│   │   └── pipeline_v2.py       # VisionPipelineV2 (V2)
│   ├── adversarial/             # FGSM, PGD, patch, corrupções, robustez, adversarial training (V3)
│   └── utils/
│       └── helpers.py
├── tests/
│   └── test_adversarial.py      # 5 testes da V3 (rodam no CI)
├── demo.ipynb                   # demonstração V1
├── demo_v2.ipynb                # demonstração V2
├── adversarial_v3.ipynb         # walkthrough V3
├── requirements_v2.txt
├── requirements_v3.txt
├── yolov8n.pt                   # pesos YOLOv8n usados nas demonstrações
└── .github/workflows/ci.yml     # pytest da suíte adversarial
```

A pasta `outputs/` (imagens de eventos) é criada em tempo de execução e não é versionada.

---

## 📚 Documentação

| Documento | Conteúdo |
|---|---|
| este README | arquitetura, versões V1–V3 e execução |
| [`adversarial_v3.ipynb`](adversarial_v3.ipynb) | walkthrough da camada adversarial |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | definição do CI |

---

## ⚠️ Limitações

- A performance em Jupyter pode não representar a velocidade máxima possível devido às limitações de renderização do notebook;
- Para processamento contínuo com maior desempenho, uma execução como script Python pode ser mais adequada;
- O modelo YOLO utilizado é baseado no dataset COCO;
- Algumas classes podem não ser identificadas com precisão suficiente para aplicações específicas;
- Smartwatches, por exemplo, podem ser classificados como `cell phone`;
- O sistema atual utiliza comparação de estado simples e não implementa tracking persistente entre objetos;
- Os fluxos de webcam (V1/V2) não têm teste automatizado; só a camada adversarial (V3) roda no CI.

---

## Status

🟢 **Concluído** — V1, V2 e V3 implementadas. O projeto permanece como uma base para evolução de sistemas de visão computacional **orientados a eventos**, podendo ser expandido para monitoramento, robótica, automação e sistemas inteligentes.

---

## Contexto / Observações

Projeto de portfólio, sem afiliação com terceiros. Este é o caso de uso de **Adversarial Computer Vision** da trilha de AI Security centralizada no **ThemisAI** (`core/adversarial_ml/`). Ver também Credit Score (adversarial tabular), RL-PID-AGV (adversarial RL) e Churn (robustness testing).

---

## 🔗 Projetos Relacionados

| Projeto | Relação |
|---|---|
| [ThemisAI](https://github.com/Yuri-Fernando/ThemisAI) | centraliza a trilha de AI Security; `run_security_assessment` usa o robustness gate |
| [Self_Evolving_RL_PID-AGV](https://github.com/Yuri-Fernando/Self_Evolving_RL_PID-AGV) | caso de adversarial RL da mesma trilha |
| [VisionBrain](https://github.com/Yuri-Fernando/VisionBrain) | motor de visão computacional orientado a eventos, evolução do mesmo tema |

---

## 🤖 Autor

**Yuri Fernando Dubbern**

Engenharia Elétrica · Ciência da Computação · Inteligência Artificial ·
Sistemas Embarcados · Projeto de Hardware · Pesquisa e Desenvolvimento

[LinkedIn](https://www.linkedin.com/in/yuridubbern) · [GitHub](https://github.com/Yuri-Fernando) · [Lattes](http://lattes.cnpq.br/7151392692642166) · [Linktree](https://linktr.ee/yuri.f.dubbern)

---

## Licença

Sem licença definida no repositório; todos os direitos reservados ao autor.
