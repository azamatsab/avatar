"""Build a side-by-side grid: prompt x config, with sim annotations."""
import os, csv
from PIL import Image, ImageDraw, ImageFont

PROMPT_TAGS = ['studio_portrait','tokyo_neon','cafe_smile','business_suit','lab_coat','stage_speaker','forest_hike','mountain_winter','desert_sunset']
CONFIGS = [
    ('01_base',       'base Flux',              'black'),
    ('02_lora',       '+ LoRA',                 'darkgreen'),
    ('03_lora_pulid', '+ LoRA + PuLID',         'blue'),
    ('04_full',       '+ LoRA + PuLID + CN',    'darkred'),
]
REF_IMG = '/root/avatar/dataset/processed/15.jpg'

def load_sims(config):
    path = f'/root/avatar/eval/{config}.csv'
    sims = {}
    if not os.path.exists(path): return sims
    with open(path) as f:
        for r in csv.DictReader(f):
            sims[r['file']] = r.get('sim') or 'n/a'
    return sims

def main():
    thumb = 384
    header = 50
    label_col = 220
    n_cols = len(CONFIGS)
    n_rows = len(PROMPT_TAGS)
    W = label_col + n_cols*thumb + 180  # extra for prompt text
    H = header + n_rows*thumb
    grid = Image.new('RGB', (W, H), 'white')
    draw = ImageDraw.Draw(grid)
    try:
        font_big  = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
        font_mid  = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 18)
        font_sm   = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 14)
    except Exception:
        font_big = font_mid = font_sm = ImageFont.load_default()

    # column headers
    for ci, (cfg, label, color) in enumerate(CONFIGS):
        x = label_col + ci*thumb
        draw.text((x + 15, 12), label, fill=color, font=font_big)

    # reference column (left persistent)
    ref = Image.open(REF_IMG)
    ref.thumbnail((200, 200))
    grid.paste(ref, (10, header + 15))
    draw.text((10, header + 220), 'REFERENCE', fill='red', font=font_mid)

    # load all sim maps
    sim_maps = {c[0]: load_sims(c[0]) for c in CONFIGS}

    for ri, tag in enumerate(PROMPT_TAGS):
        y = header + ri*thumb
        for ci, (cfg, label, color) in enumerate(CONFIGS):
            x = label_col + ci*thumb
            f = f'/root/avatar/gallery/{cfg}/{ri:02d}_{tag}.jpg'
            if os.path.exists(f):
                img = Image.open(f).resize((thumb, thumb))
                grid.paste(img, (x, y))
            s = sim_maps[cfg].get(f'{ri:02d}_{tag}.jpg', 'n/a')
            draw.rectangle([x+4, y+4, x+150, y+30], fill='white')
            draw.text((x+8, y+6), f'sim={s}', fill=color, font=font_sm)
        # prompt label on right
        draw.text((label_col + n_cols*thumb + 10, y + thumb//2 - 10),
                  tag.replace('_', ' '), fill='black', font=font_mid)

    grid.save('/root/avatar/gallery/final_grid.jpg', quality=85)
    print(f'saved {grid.size}')

    # downsampled version
    small = grid.copy()
    small.thumbnail((1100, 3500))
    small.save('/root/avatar/gallery/final_grid_small.jpg', quality=85)
    print(f'small {small.size}')

if __name__ == "__main__":
    main()
