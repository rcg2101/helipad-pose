# Debug da pose (referenciais NED / FRD)

Scripts para confirmar que o PnP do [`pose_h_lib.py`](../pose_h_lib.py) devolve a
pose da câmara em relação ao heliponto **com as mesmas convenções das anotações
do dataset v5**, e que essas convenções são as da aviação.

| Ficheiro | Para que serve |
|---|---|
| `teste_referenciais.py` | Compara o PnP com uma "verdade" construída só com as definições de aviação, sem depender do gerador. Inclui casos de sentido físico, poses aleatórias e a numeração perto de yaw ±90°. |
| `teste_dataset.py` | Corre o PnP sobre os keypoints anotados de um dataset e compara com `poses/*.json`. |
| `out/` | Imagens de debug geradas pelos dois scripts (não vão para o git). |

```powershell
python src/pnp/debug_pose/teste_referenciais.py
python src/pnp/debug_pose/teste_dataset.py
```

## Convenções

| Referencial | Eixos |
|---|---|
| **Heliponto, NED** | N = topo do H, E = direita do H, D = para o chão |
| **Câmara, FRD** | F = topo da imagem, R = direita da imagem, D = eixo ótico (câmara a nadir, topo da imagem = frente) |
| Alvo T (interno do PnP) | X = E, Y = −N, Z = D, ou seja `X_T = M · X_NED` |
| Câmara OpenCV (interno) | x = direita da imagem, y = baixo da imagem, z = eixo ótico, ou seja `X_cam = M · X_FRD` |

com `M = [[0,1,0],[-1,0,0],[0,0,1]]` e o PnP a dar `X_cam = R · X_T + t`.

O `estimate_pose()` e o `get_candidates()` devolvem, além de `R`, `rvec` e
`tvec`, as mesmas grandezas que os `poses/*.json` do gerador:

| Chave | Significado |
|---|---|
| `attitude_deg` | `[roll, pitch, yaw]` da câmara (FRD) em relação ao NED, em sequência 3-2-1: `R_NED←FRD = Rz(yaw)·Ry(pitch)·Rx(roll) = Mᵀ·Rᵀ·M` |
| `position_ned_m` | posição da câmara `[N, E, D]` no heliponto: `Mᵀ·(−Rᵀ·t)` |
| `altitude_m` | `−D` |

Sentido dos ângulos: roll positivo é a asa direita em baixo, pitch positivo é o
nariz para cima e yaw positivo é o nariz para Este (rotação horária vista de
cima).

## O que o `teste_referenciais.py` verifica

1. **Sentido físico**: por exemplo, com a câmara a Sul o H aparece acima do
   centro da imagem, e com pitch +20° o H aparece abaixo do centro. Em cada caso,
   o PnP tem de devolver a atitude e a posição usadas para gerar a imagem.
2. **3000 poses aleatórias**: o erro tem de ser praticamente zero. Também
   confirma que o `att_to_R` do gerador v5 é igual à definição de aviação.
3. **Numeração perto de yaw ±90°**: o H rodado 180° é igual a si próprio, por
   isso o yaw só fica definido em ±90°.
   - **Anotações v5**: a numeração corresponde a `|yaw| ≤ 90°` (o gerador só
     gera `|yaw| ≤ 80°`). Ao passar os 90°, o PnP devolve o yaw do outro lado
     (por exemplo, 92° passa a −88°).
   - **Clássico**: escolhe a numeração em que o topo do H fica a menos de 90° da
     vertical *na imagem*. Com a câmara nivelada, isto coincide com as anotações.
     Com a câmara muito inclinada e um yaw perto de 90°, pode numerar rodado 180°
     (no gerador, isto acontece em cerca de 0,3% das poses).

Em `out/referenciais/` fica uma imagem por caso, com os 12 vértices numerados
de 0 a 11 (como nas anotações) e os eixos N (vermelho), E (verde) e D (azul)
calculados pelo PnP.

## `teste_dataset.py`

No topo do ficheiro, define `DATASET` e `SPLIT`. O K vem do `meta.json` do
dataset ou, se não existir, do `CAMERA_NAME`. O script mostra a mediana, o p95 e
o máximo dos erros de roll, pitch, yaw, N, E, D e altitude. Também lista as
imagens em que o IPPE escolheu a solução ambígua.

Se o dataset não tiver `poses/`, como no caso de um `/test` real, o script mostra
só o erro de reprojeção e as imagens de debug.

Num mini-dataset v5 de 400 imagens, os erros foram no máximo de 0,016° e de
0,03% da distância. Estes erros vêm só do arredondamento dos labels a 6 casas
decimais.
