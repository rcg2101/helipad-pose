# Deteção clássica do H (OpenCV)

Deteta o H e os seus 12 vértices sem redes neuronais: binariza a imagem,
encontra o anel e o contorno do H e ajusta uma homografia a um modelo do H.
Serve de comparação com o [YOLO Pose](../yolo/README.md).

## Ficheiros

| Ficheiro / pasta | Para que serve |
|---|---|
| `classical_webcam.py` | **Script principal.** Deteção em tempo real na webcam, só com a máscara adaptativa larga. |
| `classical_analise.py` | Ferramenta de análise: compara 3 máscaras e mostra todas as fases, em imagens, pastas ou vídeo. |
| `classical_passo_a_passo.py` | Percorre as etapas numa imagem, uma de cada vez, para demonstrar melhor o pipeline. |
| `classical_out/` | Mosaicos e imagens gravados pelos scripts acima. |
| `arquivo/` | Versões antigas. Não fazem parte do fluxo e podem já não funcionar. |

Os três scripts usam o mesmo algoritmo de deteção. Diferem na entrada, no
número de máscaras e na visualização.

## Pipeline

1. Converte a imagem para cinzento e aplica um desfoque ligeiro.
2. Binariza com limiar adaptativo, para que a tinta escura fique a branco.
3. Procura o anel (uma elipse) e, dentro dele, o contorno do H. Se não
   encontrar o anel, procura o H isolado.
4. Ajusta uma homografia entre os 12 vértices do modelo e o contorno, e escolhe
   a orientação em que o topo do H aponta mais para cima.
5. Aceita a deteção se a IoU entre o H previsto e o real passar o mínimo.

## 1. Webcam (`classical_webcam.py`)

```powershell
python src/classical/classical_webcam.py
```

Mostra os 12 vértices numerados, a IoU e os FPS. Carrega em `q` para sair.
No topo do ficheiro podes mudar `WEBCAM_INDEX`, `MIN_IOU` (0.80),
`MIN_RING_PX` e `MIN_H_AREA`.

## 2. Análise (`classical_analise.py`)

Experimenta 3 máscaras (Otsu, adaptativa fina e adaptativa larga) e fica com a
que tiver a melhor IoU (o mínimo é 0.80, mas muda-se com `--min-iou`).

```powershell
# uma imagem ou uma pasta de imagens; grava os mosaicos em classical_out/
python src/classical/classical_analise.py image data/dataset/images/val
# webcam (índice) ou ficheiro de vídeo
python src/classical/classical_analise.py video --source 0
```

- Com `--save-dir pasta`, escolhes outra pasta. Um caminho relativo é sempre
  relativo a `src/classical/`.
- Com `--blur`, `--min-ring-px`, `--min-h-area` e `--min-iou`, ajustas a
  deteção.

Teclas na janela: `m` ou `0` mostra o mosaico, `1` a `9` mostram uma fase,
`[` e `]` percorrem as fases e `q` fecha.

## 3. Passo a passo (`classical_passo_a_passo.py`)

Define `IMAGE_PATH` no topo do ficheiro e corre:

```powershell
python src/classical/classical_passo_a_passo.py
```

Cada etapa abre na janela. Carrega numa tecla para avançar. Por omissão não
grava nada. Com `guardar_imagens = True`, as etapas ficam em
`classical_out/experimento/`.
