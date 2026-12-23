from pathlib import Path

ds1 = Path("datasets_raw/DS1")
classes = set()
txt_files = list(ds1.rglob("*.txt"))

for p in txt_files:
    for line in p.read_text(errors="ignore").splitlines():
        parts = line.strip().split()
        if parts and parts[0].isdigit():
            classes.add(int(parts[0]))

print("Total label files in DS1:", len(txt_files))
print("Unique class IDs in DS1:", sorted(classes))
if txt_files:
    print(f"Sample ({txt_files[0].name}):")
    print(txt_files[0].read_text(errors="ignore").strip())
