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
| `pose_h_lib.py` | Biblioteca usada pelos outros scripts: modelo 3D do H, PnP, Euler, reprojeção e Viterbi. |
| `*.npz` | Calibrações, uma por câmara (ver abaixo). |
| `arquivo/` | Scripts antigos ou substituídos. Não fazem parte do fluxo e podem já não funcionar. |

Todos os scripts têm a configuração no topo do ficheiro:

```python
MODELO = "y26n-2-db-3"       # pasta em runs/train/<MODELO>/weights/best.pt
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
- Rejeita as poses com roll ou pitch acima de 60° e as poses a menos de 10 cm.
- Mostra a posição em cm e a orientação em graus.

Teclas: `d` mostra ou esconde os pontos e os eixos, `q` sai.

## 3. Pose numa imagem

Define `IMAGE_PATH` no topo de `pose_imagem.py` e corre:

```powershell
python src/pnp/pose_imagem.py
```

O resultado, com os pontos numerados e os eixos, fica em `src/pnp/out_yolo.jpg`.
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

Os 12 keypoints do YOLO têm de vir na mesma ordem que `H_MODEL`.

Funções principais:

- `estimate_pose(pts, conf, K, dist)` devolve um dicionário com `success`,
  `n_valid`, `rvec`, `tvec`, `R`, `euler_deg`, `cam_pos`, `reproj_px` e
  `alt_reproj_px`.
- `get_candidates(...)` devolve as duas soluções do IPPE.
- `track_viterbi(...)` escolhe a melhor sequência de soluções.

Se `reproj_px` e `alt_reproj_px` forem parecidos, a pose é ambígua. Isto
acontece com alvos planos vistos quase de frente.

## Limitações

- O `K` só é válido para a câmara e a resolução da calibração.
- Os pesos YOLO ficam em `runs/train/<MODELO>/`. A lista dos runs disponíveis
  e as suas métricas está no [README do YOLO](../yolo/README.md).
