from PIL import Image
import os

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE, "imagens")

# Grelha 2x2 com o topo trocado: top-left <-> top-right
TOP_LEFT = "time_division_2_monthly_random_split.png"
TOP_RIGHT = "time_division_1_global_random_split.png"
BOTTOM_LEFT = "time_division_3_chronological_split.png"
BOTTOM_RIGHT = "time_division_4_bull_bear_regime_split.png"

imgs = [Image.open(os.path.join(IMG_DIR, f)) for f in
        [TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT]]

w, h = imgs[0].size
grid = Image.new("RGB", (w * 2, h * 2), "white")
grid.paste(imgs[0], (0, 0))
grid.paste(imgs[1], (w, 0))
grid.paste(imgs[2], (0, h))
grid.paste(imgs[3], (w, h))

out_path = os.path.join(IMG_DIR, "time_division_grid_swapped.png")
grid.save(out_path)
print(f"Guardado em: {out_path}")
