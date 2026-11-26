# Estimacao da pose do heliponto H

Esta pasta contem as implementacoes experimentais de deteccao e estimacao da
pose de um heliponto em forma de H. O sistema combina:

1. deteccao dos 12 pontos do alvo com um modelo YOLO Pose;
2. estimacao da pose 3D por PnP/IPPE;
3. seguimento temporal das possiveis poses com Viterbi;
4. visualizacao da posicao, orientacao e eixos 3D.

## Estrutura

| Ficheiro ou pasta | Descricao |
|---|---|
| `helipad_pose.py` | Implementacao central: modelo 3D do H, estimacao PnP, Euler, reprojecao e Viterbi. |
| `main_webcam.py` | Aplicacao principal em tempo real com webcam e suavizacao temporal. |
| `H_neural_pose_e_referencial.py` | Demonstracao simples em tempo real com parametros intrinsecos aproximados. |
| `calibracao1.py` | Calibracao da camara com imagens de um tabuleiro de xadrez. |
| `yolo_pose_demo.py` | Inferencia YOLO numa imagem fixa e escrita do resultado em `out_yolo.jpg`. |
| `test_estimate.py` | Simulacao de trajetorias para comparar estimacao direta, gananciosa e Viterbi. |
| `camera.npz` | Parametros calibrados da camara: matriz `K`, distorcao `dist` e resolucao `size`. |
| `calibracao/` | Versao adicional da calibracao da camara. |
| `testes/` | Scripts antigos ou experimentais que nao fazem parte do fluxo principal. |

## Requisitos

Na raiz do repositorio, crie ou atualize o ambiente definido em
[`environment.yml`](../../environment.yml):


## Calibracao da camara

Coloque fotografias do tabuleiro de xadrez em `data/calib/`. A calibracao atual
espera um padrao de **6 x 8 cantos internos** e quadrados de **25 mm**. Para
usar outro tabuleiro, altere `PATTERN` e `SQUARE` em `calibracao1.py`.

```powershell
python src/coelho/calibracao1.py
```

O script guarda `camera.npz` em `src/coelho/`. Os parametros devem ser usados
apenas com a camara e a resolucao correspondentes a calibracao.

## Executar a pose em tempo real

O script recomendado e `main_webcam.py`:

```powershell
python src/coelho/main_webcam.py
```

Este script:

- abre a webcam 0;
- usa YOLO Pose para localizar os 12 pontos;
- gera todas as solucoes candidatas com PnP/IPPE;
- aplica Viterbi numa janela de 10 frames;
- rejeita poses com inclinacao superior a 60 graus ou a menos de 10 cm;
- apresenta posicao em centimetros e orientacao em graus.

Atalhos:

- `d`: mostrar ou ocultar os pontos e os eixos;
- `q`: terminar.

No estado atual, `main_webcam.py` procura o modelo em
`models/best.pt`, caminho que pode ter de ser criado ou ajustado para apontar
para os pesos treinados existentes.

Como alternativa, `H_neural_pose_e_referencial.py` usa um modelo treinado em
`runs/train/y26-1-db-1/weights/best.pt` e uma matriz intrinseca aproximada.

```powershell
python src/coelho/H_neural_pose_e_referencial.py
```

As distancias estimadas neste modo nao devem ser consideradas calibradas:
o campo de visao e usado apenas como aproximacao.

## Modelo geometrico do H

`helipad_pose.py` define o alvo num plano Z = 0, com dimensoes em metros:

| Constante | Valor |
|---|---:|
| `W` - largura | 66 mm |
| `HT` - altura | 82.5 mm |
| `T` - espessura das pernas | 16.5 mm |
| `C` - largura da barra central | 16.5 mm |

Os 12 pontos sao fornecidos pela ordem definida no modelo YOLO. Os pontos devem
permanecer ordenados e corresponder aos cantos do contorno do H.

## Inferencia numa imagem

O script `yolo_pose_demo.py` usa a calibracao local, o modelo YOLO e uma imagem
fixa. Ajuste `CAMERA_PATH`, `MODEL_PATH` e `IMAGE_PATH` no ficheiro antes de o
executar:

```powershell
python src/coelho/yolo_pose_demo.py
```

O resultado e guardado em `src/coelho/out_yolo.jpg`.

## Teste sintetico

Para testar a suavizacao sem webcam:

```powershell
python src/coelho/test_estimate.py
```

O teste gera trajetorias simuladas, adiciona ruido aos pontos e compara:

- escolha pela menor reprojecao;
- selecao gananciosa com o estado anterior;
- selecao global por Viterbi com varios valores de `lam`.

## Saidas importantes

`estimate_pose()` e `get_candidates()` devolvem dados como:

- `success`: se existe uma pose valida;
- `n_valid`: numero de pontos com confianca suficiente;
- `rvec`, `tvec`: vetor de rotacao e translacao;
- `R`: matriz de rotacao;
- `euler_deg`: roll, pitch e yaw;
- `cam_pos`: posicao da camara no referencial do alvo;
- `reproj_px`: erro medio de reprojecao;
- `alt_reproj_px`: erro da solucao ambigua alternativa.

Uma distancia baixa entre os erros das duas solucoes pode indicar ambiguidade
da pose de um alvo plano.

## Limitacoes

- a calibracao e dependente da camara e da resolucao;
- distancias em tempo real deixam de ser fiaveis sem uma matriz `K` calibrada;
- o deteccao exige os 12 keypoints na mesma ordem usada em `H_MODEL`;
- os scripts em `testes/` podem depender de caminhos ou artefactos antigos;
- os pesos YOLO nao devem ser assumidos como presentes sem confirmar o caminho
  usado pelo script.
