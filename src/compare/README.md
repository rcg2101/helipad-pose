# Comparação: Clássico + PnP vs YOLO + PnP

## Ficheiros

| Ficheiro | Papel |
|---|---|
| `detectors.py` | `make_detector("classico" \| "yolo")` → `pts, conf = detect_h(imagem)`. |
| `make_test_split.py` | Gera o split de teste sintético em `data/dataset_test/`. |
| `eval_dataset.py` | Métricas 1-3 nas imagens: precisão da pose, distância máxima, blur e oclusão. |
| `bench_video.py` | Métricas 4-6 num vídeo: FPS, latência, RAM, CPU, VRAM. |
| `results/` | Tabelas e figura geradas (vão para o git). |

O clássico é o de 3 máscaras (`classical_analise.py`, IoU mínimo 0.80). O YOLO
é o `y26n-2-db-3`, com os parâmetros do `pose_webcam.py`.

## 1. Imagens (métricas 1-3)

```powershell
python src/compare/make_test_split.py    # uma vez (1140 imagens, roll e pitch até ±55°, seed 100)
python src/compare/eval_dataset.py       # cerca de 25 min em CPU
```

A pose é a de uma imagem isolada, sem o Viterbi da webcam: parte das
orientações erradas pode ser recuperada no vídeo (coluna `outra_ippe_certa`).
"Imagens limpas" são as que não têm blur nem H tapado ou cortado.

No varrimento de oclusão cada vértice é tapado por um disco pequeno, que não
chega aos vértices vizinhos (`OCC_RAIO`). O resultado depende muito deste
tamanho. As oclusões maiores e aleatórias do gerador estão na tabela 3a.

Cada imagem com H fica numa classe:

| Classe | Posição (≤ 5% da distância) | Orientação (≤ 5°) |
|---|---|---|
| `correta` | certa | certa |
| `so_posicao` | certa | errada |
| `posicao_errada` | errada | qualquer |
| `sem_pose` | não detetou ou o PnP falhou | |

"Posição" é o vetor câmara → H (`tvec`). A posição NED da câmara (`e_ned_cm`)
depende da orientação estimada, por isso uma orientação errada também a estraga.

## 2. Vídeo (métricas 4-6)

Gravar um vídeo à resolução do `src/pnp/pc_escolhido.npz` (1280x720) com a mesma
câmara, para `data/videos/bench.mp4`. Incluir o H perto e longe, inclinado, em
movimento, parcialmente tapado e alguns segundos sem H.

```powershell
python src/compare/bench_video.py
```

Para comparar CPU com GPU, correr no PC com GPU (torch com CUDA): o script mede
`classico-cpu`, `yolo-cpu` e `yolo-gpu` de seguida. Nesse PC:

1. `git pull`.
2. Se o ambiente `helipad` já existia: `pip install psutil`.
3. Copiar o vídeo para `data/videos/bench.mp4` (não vai para o git; criar a pasta).
4. `python src/compare/bench_video.py`, a partir da raiz do projeto.

Correr com o portátil ligado à corrente e sem outros programas pesados.

## Limitações

- As métricas 1-3 são só em imagens sintéticas: sem distorção de lente e com K
  exato. Com uma câmara real os erros serão maiores.
- O YOLO foi treinado com o mesmo gerador, as mesmas fotos de fundo
  (`backgrounds/`) e roll e pitch até ±35°. Os fundos repetidos podem
  favorecê-lo; acima de 35° está fora do que viu no treino.
- O clássico não tem confiança por ponto: se deteta, os 12 pontos contam.
- O clássico sobrestima a distância (cerca de 1%, até 4% a 2-3 m): o
  `approxPolyDP` coloca os vértices ligeiramente para dentro do H.
- A VRAM é a reservada pelo torch, sem o contexto CUDA (ver `nvidia-smi` para o
  total). O uso de CPU inclui a leitura do vídeo, igual em todas as configurações.




 python -c "from ultralytics import YOLO; import cv2; m=YOLO('src/yolo/runs/train/y26n-2-db-3/weights/best.pt'); f=cv2.VideoCapture('data/videos/bench.mp4').read()[1]; [m.predict(f,device=0,verbose=False) for _ in range(50)]; print(m.predict(f,device=0,verbose=False)[0].speed)"

(helipad) PS C:\Users\rodri\dev\helipad-pose> & 'C:\Users\rodri\anaconda3\envs\helipad\python.exe' 'c:/Users/rodri/dev/helipad-pose/apagar.py'
{'preprocess': 1.0439000325277448, 'inference': 25.13670001644641, 'postprocess': 0.8972000796347857}
(helipad) PS C:\Users\rodri\dev\helipad-pose> & 'C:\Users\rodri\anaconda3\envs\helipad\python.exe' 'c:/Users/rodri/dev/helipad-pose/apagar.py'
{'preprocess': 1.0828000959008932, 'inference': 28.76400004606694, 'postprocess': 0.9241999359801412}
(helipad) PS C:\Users\rodri\dev\helipad-pose> 