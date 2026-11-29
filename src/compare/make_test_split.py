"""Gera o split de teste (data/dataset_test) com o gerador v5, sem o alterar.

Usa os SETTINGS do gerador v5 (roll e pitch até ±55°, inclinação total até 65°), com outra seed
para não repetir imagens de treino.
Corre sem argumentos:  python src/compare/make_test_split.py
Para regerar, apagar antes a pasta data/dataset_test.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "generate_dataset_v5"))
import gen_synthetic_v5 as G

G.OUT_DIR, G.SPLIT = ROOT / "data" / "dataset_test", "test"
G.N_IMAGES, G.SEED = 1140, 100     # ~1000 com H + ~140 sem H

G.generate()
G.verify()
