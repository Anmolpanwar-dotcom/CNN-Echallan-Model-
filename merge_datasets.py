import shutil
import random
from pathlib import Path

out_dir = Path("final_yolo_data")
for s in ["train", "val"]:
    (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)

pairs = []

# DS1 (classes 0, 1, 2 as-is)
for img in Path("datasets_raw/DS1").rglob("*.*"):
    if img.suffix.lower() in [".jpg", ".jpeg", ".png"] and "images" in img.parts:
        lbl = Path(str(img).replace("images", "labels")).with_suffix(".txt")
        if lbl.exists():
            pairs.append((img, lbl, "ds1", None))

# DS2 (No Helmet -> remap 0 to 3)
for img in Path("datasets_raw/DS2").rglob("*.*"):
    if img.suffix.lower() in [".jpg", ".jpeg", ".png"] and "images" in img.parts:
        lbl = Path(str(img).replace("images", "labels")).with_suffix(".txt")
        if lbl.exists():
            pairs.append((img, lbl, "ds2", {0: 3}))

random.seed(42)
random.shuffle(pairs)
split_idx = int(len(pairs) * 0.85)

for i, (img, lbl, prefix, mapping) in enumerate(pairs):
    split = "train" if i < split_idx else "val"
    new_name = f"{prefix}_{i}_{img.stem}"
    shutil.copy2(img, out_dir / "images" / split / f"{new_name}{img.suffix}")
    
    lines = []
    for line in lbl.read_text(errors="ignore").splitlines():
        p = line.strip().split()
        if len(p) >= 5:
            cls = int(p[0])
            if mapping:
                if cls not in mapping:
                    continue
                cls = mapping[cls]
            lines.append(f"{cls} {' '.join(p[1:5])}\n")
    (out_dir / "labels" / split / f"{new_name}.txt").write_text("".join(lines))

print(f"Ready! Train: {split_idx} images, Val: {len(pairs) - split_idx} images")
