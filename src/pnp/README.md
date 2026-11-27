# Pose do heliponto H (YOLO + PnP)

O YOLO Pose deteta os 12 vértices do H. Depois, o PnP (IPPE) calcula a pose 3D
do alvo em relação à câmara. Na webcam, a pose é estabilizada no tempo com
Viterbi.

## Ficheiros

| Ficheiro | Para que serve |
|---|---|
| `calibrar_camara.py` | Calibra uma câmara com fotos de um tabuleiro de xadrez e grava um `.npz`. |
| `pose_webcam.py` | **Script principal.** Pose em tempo real com a webcam e Viterbi. |
| `pose_imagem.py` | Pose numa única imagem. Grava o resultado em `out_yolo.jpg`. |
| `teste_sintetico_viterbi.py` | Teste sem câmara: compara PnP direto, guloso e Viterbi em trajetórias simuladas. |
| `pose_h_lib.py` | Biblioteca usada pelos outros scripts: modelo 3D do H, PnP, conversão para NED/FRD, reprojeção e Viterbi. |
| `debug_pose/` | Testes que confirmam que a pose sai em NED/FRD, igual às anotações do v5. |
| `*.npz` | Calibrações, uma por câmara (ver abaixo). |
| `arquivo/` | Scripts antigos ou substituídos. Não fazem parte do fluxo e podem já não funcionar. |

Todos os scripts têm a configuração no topo do ficheiro:

```python
MODELO = "y26n-2-db-3"       # pasta em src/yolo/runs/train/<MODELO>/weights/best.pt
CAMERA_NAME = "camera.npz"   # calibração em src/pnp/
```

## 1. Calibrar a câmara

O PnP precisa da matriz `K` e da distorção `dist` **da câmara que tirou as
imagens, à mesma resolução**. Por isso, cada câmara tem a sua calibração.

1. Imprime um tabuleiro com **6 × 8 cantos internos** (7 × 9 quadrados) e
   quadrados de **25 mm**. Se o teu tabuleiro for diferente, muda `PATTERN` e
   `SQUARE`, em metros.
2. Tira 15 a 30 fotos do tabuleiro com essa câmara. Varia a distância, a
   inclinação e a posição na imagem, sem mudar a resolução nem o zoom.
3. Põe as fotos numa pasta só dessa câmara, por exemplo
   `data/calib/pc_rodrigo/`.
4. No topo de `calibrar_camara.py`, define:
   ```python
   CALIB_FOLDER = "calib/pc_rodrigo"   # relativo a helipad-pose/data
   CAMERA_NAME = "pc_rodrigo.npz"
   ```
5. Corre:
   ```powershell
   python src/pnp/calibrar_camara.py
   ```

O script mostra o RMS, que deve ficar abaixo de cerca de 0,5 px, e o erro de
cada foto. Se uma foto tiver um erro muito maior do que as outras, tira-a e
volta a correr. As fotos com uma resolução diferente da primeira são ignoradas.

### O ficheiro `.npz`

É um ficheiro do NumPy com vários arrays com nome:

| Chave | Conteúdo |
|---|---|
| `K` | matriz intrínseca 3×3 `[[fx,0,cx],[0,fy,cy],[0,0,1]]`, em píxeis |
| `dist` | distorção `[k1, k2, p1, p2, k3]` (k3 fixo a 0) |
| `size` | resolução da calibração `(largura, altura)` |

```python
cam = np.load("src/pnp/pc_rodrigo.npz")
K, dist, size = cam["K"], cam["dist"], cam["size"]
```

O `camera.npz` atual foi calibrado a 1200×1600 com fotos de telemóvel, que estão
em `data/calib/`.

## 2. Pose em tempo real (webcam)

```powershell
python src/pnp/pose_webcam.py
```

- Abre a webcam 0 **à resolução guardada no `.npz`**. Se a webcam não aceitar
  essa resolução, aparece um aviso.
- Calcula as duas soluções do PnP/IPPE em cada frame e escolhe a sequência
  mais coerente com Viterbi, numa janela de 10 frames.
- Mostra a posição da câmara em NED (cm), a altitude, o roll, o pitch e o yaw.
  Não filtra poses por inclinação nem por distância. As convenções estão em [Pose: referenciais](#pose-referenciais).

Teclas: `d` mostra ou esconde os pontos (0 a 11) e os eixos N/E/D, `q` sai.

## 3. Pose numa imagem

Define `IMAGE_PATH` no topo de `pose_imagem.py` e corre:

```powershell
python src/pnp/pose_imagem.py
```

O script mostra no terminal a posição em NED, a altitude e a atitude. A imagem com os pontos numerados e os eixos N/E/D fica em
`src/pnp/out_yolo.jpg`.
Se a imagem não tiver a resolução do `.npz`, aparece um aviso.

## 4. Teste sintético

```powershell
python src/pnp/teste_sintetico_viterbi.py
```

Gera trajetórias simuladas e junta ruído de 1 px aos pontos. Depois compara a
escolha pela menor reprojeção, a escolha gulosa (a mais próxima da anterior) e
o Viterbi com vários valores de `lam`.

## Modelo do H (`pose_h_lib.py`)

O alvo fica no plano Z = 0, em metros:

| Constante | Valor |
|---|---:|
| `W` – largura | 66 mm |
| `HT` – altura | 82,5 mm |
| `T` – espessura das pernas | 16,5 mm |
| `C` – largura da barra central | 16,5 mm |

Os 12 keypoints (índices 0 a 11) têm de vir na mesma ordem que `H_MODEL`, que
é a ordem das anotações. O 0 é o canto superior esquerdo do H, e a numeração
segue no sentido horário.

Funções principais:

- `estimate_pose(pts, conf, K, dist)` devolve um dicionário com `success`,
  `n_valid`, `rvec`, `tvec`, `R`, `attitude_deg`, `position_ned_m`,
  `altitude_m`, `reproj_px`, `alt_reproj_px` e `espelhada`.
- `get_candidates(...)` devolve as duas soluções do IPPE, com as mesmas chaves.
- `track_viterbi(...)` escolhe a melhor sequência de soluções.
- `draw_ned_axes(img, K, dist, rvec, tvec)` desenha os eixos N, E e D do
  heliponto.

Se `reproj_px` e `alt_reproj_px` forem parecidos, a pose é ambígua. Isto
acontece com alvos planos vistos quase de frente.

## Pose: referenciais

A pose é **a da câmara em relação ao heliponto**, com as mesmas convenções das
anotações do dataset v5 (os `poses/*.json`):

- **heliponto NED**: N = topo do H, E = direita do H, D = para o chão;
- **câmara FRD**: F = topo da imagem, R = direita da imagem, D = eixo ótico;
- `attitude_deg` = `[roll, pitch, yaw]` em sequência 3-2-1, `position_ned_m` =
  `[N, E, D]` da câmara e `altitude_m` = `−D`.

Como o H rodado 180° é igual a si próprio, o yaw só fica definido em ±90°. Ao
passar os 90°, o yaw salta para o outro lado, tal como nas anotações. Os testes
e os pormenores estão em [debug_pose/](debug_pose/README.md).

## Limitações

- O `K` só é válido para a câmara e a resolução da calibração.
- **Ambiguidade do alvo plano.** Com o H pequeno na imagem e visto quase de
  frente, há duas poses quase igualmente boas. Têm a inclinação espelhada em
  relação à linha de vista: o pitch ou o roll trocam de sinal e o eixo D
  parece inverter, mas a altitude mantém-se positiva. Na webcam, o Viterbi
  resolve a maior parte dos casos usando a continuidade entre frames. Numa
  imagem isolada, como no `pose_imagem.py` ou na comparação imagem a imagem com
  um dataset, não há essa informação, e uma parte das imagens fica com a
  solução errada. O `alt_reproj_px` próximo de `reproj_px` assinala esses
  casos.
- Os pesos YOLO ficam em `src/yolo/runs/train/<MODELO>/`. A lista dos runs disponíveis
  e as suas métricas está no [README do YOLO](../yolo/README.md).

## TODO: desempenho

Medido neste PC (CPU, torch sem GPU, frames de 1280×720, `y26n-2-db-3`): o YOLO
gasta cerca de **47 ms por frame com `imgsz=640`**, que é cerca de 95% do ciclo
do `pose_webcam.py`. O PnP, o Viterbi e o desenho somam menos de 2 ms.

- [ ] **Exportar o modelo para OpenVINO ou ONNX** (`model.export(format="openvino")`)
      e carregar o modelo exportado no `pose_webcam.py`. Num CPU Intel deve ficar
      2 a 3 vezes mais rápido, com os mesmos resultados.
- [ ] **Medir o FPS real da webcam** (`cap_stream.stream.get(cv.CAP_PROP_FPS)`).
      Se for baixo a 1280×720, pedir o formato MJPG:
      `stream.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))`.
- [ ] **Avaliar o `imgsz`.** A 320 corre cerca de 2 vezes mais depressa (~21 ms),
      mas os keypoints ficam menos precisos e a ambiguidade do alvo plano aumenta.
- [ ] **Raspberry Pi**: exportar para NCNN (o formato recomendado pela
      Ultralytics para o Pi). Usar um RPi 5 ou um acelerador (AI Kit ou Coral).
      Com PyTorch num RPi 4, conta com 1 a 3 FPS.
