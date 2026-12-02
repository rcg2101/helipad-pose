# helipad-pose

## ⚠️ Dados e modelo importantes

- **Dataset mais recente (`dataset_v5`):** [descarregar do Google Drive](https://drive.google.com/drive/folders/10kpusZyz-R_mvSOyx_Gvg5CJPHMVcooU?usp=sharing). Depois de o descarregar, colocar a pasta em `data/dataset_v5/`, de modo a que exista `data/dataset_v5/data.yaml` (e as pastas `images/` e `labels/`).
- **Melhores pesos do treino `y26n-2-db-3`:** `src/yolo/runs/train/y26n-2-db-3/weights/best.pt`. Também disponíveis no Google Drive: ** [descarregar do Google Drive](https://drive.google.com/file/d/1IuIPHWMimaumHzdTrPQyglX6r72Lhmwd/view?usp=drive_link).



Estimação da pose 3D de um heliponto (um H dentro de um anel) a partir de uma
câmara. O projeto compara duas formas de encontrar os 12 vértices do H:

- **clássica**, com OpenCV: limiarização, contornos e homografia;
- **neuronal**, com YOLO Pose.

Depois, os vértices passam por **PnP** (com a câmara calibrada) para obter a
posição e a orientação do alvo.

```
câmara ──► YOLO Pose (src/yolo)             ──┐
       └─► deteção clássica (src/classical) ──┴─► 12 vértices ──► PnP (src/pnp) ──► pose 3D
```

## Estrutura

```
helipad-pose/
├── README.md            este ficheiro
├── INITIAL_SETUP.md     guia de setup da equipa: conda, git, branches e PRs
├── environment.yml      ambiente conda "helipad" (Python 3.11, OpenCV, Ultralytics…)
├── .gitignore           o que não vai para o git (datasets, runs/predict, caches)
├── .vscode/             definições do VS Code (usar o conda)
│
├── data/                datasets e imagens (a maior parte fica fora do git)
│   ├── README.md        formato dos datasets e significado do flip_idx
│   ├── dataset/         dataset v1: só o data.yaml está no git
│   ├── dataset_v2/      dataset v2: só o data.yaml está no git
│   ├── calib/           fotos do tabuleiro para calibrar a câmara
│   └── generate_dataset_v5/   gerador de imagens sintéticas para treino
│
└── src/
    ├── yolo/            treino e inferência YOLO Pose        → src/yolo/README.md
    │   ├── pretrained/  pesos base da Ultralytics
    │   └── runs/        resultados dos treinos (train) e das inferências (predict)
    ├── classical/       deteção clássica do H com OpenCV      → src/classical/README.md
    ├── pnp/             calibração da câmara e pose 3D (PnP + Viterbi) → src/pnp/README.md
    └── compare/         comparação clássico vs YOLO (métricas)  → src/compare/README.md
```

Cada pasta de `src/` tem o seu README, com os ficheiros, os comandos e as
opções. As subpastas `arquivo/` têm versões antigas, que não fazem parte do
fluxo e podem já não funcionar.

## Ficheiros na raiz

| Ficheiro | Papel |
|---|---|
| `README.md` | Visão geral e estrutura do projeto. |
| `INITIAL_SETUP.md` | Como instalar o ambiente, clonar o repositório e trabalhar com branches e PRs. |
| `environment.yml` | Define o ambiente conda `helipad`. Para o criar: `conda env create -f environment.yml`. Quem acrescentar uma biblioteca adiciona-a aqui! |
| `.gitignore` | Deixa de fora as imagens e labels dos datasets (exceto os `data.yaml`), `src/yolo/runs/*` (exceto `train/`) e caches de Python e Jupyter. |
| `.vscode/settings.json` | Diz ao VS Code para usar o conda como gestor de ambientes e de pacotes. |

## Começar

```powershell
conda env create -f environment.yml
conda activate helipad
```

Correr todos os scripts **a partir da raiz do projeto**, por exemplo
`python src/pnp/pose_webcam.py`. Os caminhos internos são calculados a partir
de cada script, por isso também funcionam com o botão Run do IDE.

Fluxo típico:

1. **Treinar ou escolher um modelo YOLO**: `src/yolo/train_yolo.py`. A tabela
   dos runs está no [README do YOLO](src/yolo/README.md).
2. **Calibrar a câmara**: `src/pnp/calibrar_camara.py`. Gera um `.npz` por
   câmara.
3. **Estimar a pose**: `src/pnp/pose_webcam.py` ou `src/pnp/pose_imagem.py`.
4. **Comparar com a deteção clássica**: `src/classical/classical_webcam.py`.
