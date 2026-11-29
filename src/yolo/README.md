# YOLO Pose do heliponto H

Treino e inferência do modelo YOLO Pose que deteta o H e os seus 12 vértices.
Os pesos treinados aqui são os que os scripts de [src/pnp/](../pnp/) usam para
calcular a pose.

## Ficheiros

| Ficheiro / pasta | Para que serve |
|---|---|
| `train_yolo.py` | Treina um modelo a partir de pesos pré-treinados. |
| `predict_yolo.py` | Inferência com um modelo treinado (webcam, vídeo ou imagem). |
| `pretrained/` | Pesos base da Ultralytics, sem treino neste projeto. |
| `runs/train/<run>/` | Cada treino: `weights/best.pt`, `weights/last.pt`, métricas, gráficos e `args.yaml`. |
| `runs/predict/<run>/` | Imagens e vídeos anotados pelo `predict_yolo.py` (não vão para o git). |
| `arquivo/` | Scripts antigos ou experimentais. Não fazem parte do fluxo e podem já não funcionar. |

## Pesos pré-treinados (`pretrained/`)

| Ficheiro | Modelo |
|---|---|
| `yolo11n-pose.pt` | YOLO11 nano, pose |
| `yolo26n-pose.pt` | YOLO26 nano, pose (o base da maioria dos treinos) |
| `yolo26s-pose.pt` | YOLO26 small, pose |
| `yolo26n.pt` | YOLO26 nano, só deteção (a Ultralytics usa-o para alguma coisa) |

baixados de https://platform.ultralytics.com/ultralytics    

## Pesos treinados (`runs/train/`)

Os nomes seguem o formato **`<modelo>-<n.º do treino>-db-<n.º do dataset>`**.
Por exemplo, `y26n-2-db-3` é o 2.º treino do YOLO26n com o dataset 3. Todos os
treinos estão configurados para 150 épocas, com `patience=30`.

| Run | Modelo base | Dataset | imgsz | Épocas | Melhor época | mAP50-95 pose | Notas |
|---|---|---|---:|---:|---:|---:|---|
| `y26n-2-db-3` | yolo26n-pose | v3 | 640 | 150 | 102 | 0.993 | ⭐ melhor a 640 |
| `y26n-1-db-3` | yolo26n-pose | v3 | 1280 | 136 | 76 | 0.995 | ⭐ melhor a 1280 |
| `y26n-4-db-2` | yolo26n-pose | v2 | 1280 | 92 | 62 | 0.598 | early stop |
| `y26n-5-db-2` | yolo26n-pose | v2 | 640 | 69 | 39 | 0.587 | early stop |
| `y26s-1-db-2` | yolo26s-pose | v2 | 1280 | 62 | 32 | 0.595 | early stop |
| `y26s-2-db-2` | yolo26s-pose | v2 | 640 | 124 | 19 | 0.587 | early stop |
| `y26-1-db-1` | yolo26n-pose | v1 | 640 | 150 | 133 | 0.995 | dataset inicial |
| `y11-1-db-1` | yolo11n-pose | v1 | 640 | 118 | 105 | 0.994 | dataset inicial, interrompido |

Os valores de mAP vêm do `results.csv` de cada run e foram medidos na validação
do dataset com que o modelo foi treinado. Por isso, só se podem comparar
modelos treinados com o mesmo dataset.

## Treinar

Os passos estão nos comentários do início de `train_yolo.py`. Lá escolhes o
dataset (`DATA_YAML`), os pesos base (`MODEL_PATH`) e o nome do run
(`RUN_NAME`). Depois, corre:

```powershell
python src/yolo/train_yolo.py
```

Se a pasta do run já existir, o script não arranca, para não apagar resultados.

## Inferência

No topo de `predict_yolo.py`, escolhe o `modelo` (o nome da pasta em
`runs/train`) e a `SOURCE` (webcam, vídeo ou imagem). Depois, corre:

```powershell
python src/yolo/predict_yolo.py
```

O resultado fica em `runs/predict/<modelo>_<imgsz>_<conf>_<maxdet>_<index>/`.

Para calcular a pose 3D a partir dos keypoints, vê o
[README do PnP](../pnp/README.md).
