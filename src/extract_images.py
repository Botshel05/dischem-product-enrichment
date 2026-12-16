"""Extract only the images needed for the test + template + validation products from product_images.zip,
and pack them into a small zip for uploading to Kaggle.

Usage (DISCHEM_DATA = folder with the challenge files):
  python src/extract_images.py /path/to/product_images.zip
Output (in DISCHEM_DATA): needed_images/images/*.jpg  and  dischem_needed_images.zip
"""
import os, sys, zipfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DISCHEM_DATA", os.path.dirname(HERE))  # folder with the challenge files

zip_path = sys.argv[1]
m = pd.read_excel(os.path.join(DATA, "image_mapping.xlsx"), dtype=str).dropna(subset=["img_filename"])
ids = set()
for f in ["Test_Masked.csv", "template_input.csv", "val_full.csv"]:  # val_full.csv: local validation set
    if os.path.exists(os.path.join(DATA, f)):
        ids |= set(pd.read_csv(os.path.join(DATA, f), dtype=str).record_id)
need = set(m[m.record_id.isin(ids)].img_filename.str.replace("\\", "/"))
print(f"need {len(need)} images")

out_dir = os.path.join(DATA, "needed_images")
found = 0
with zipfile.ZipFile(zip_path) as z:
    names = z.namelist()
    for n in names:
        key = n.replace("\\", "/")
        # archive may or may not have a top folder; match on the 'images/xxx.jpg' tail
        tail = key[key.rfind("images/"):] if "images/" in key else key
        if tail in need:
            z.extract(n, out_dir if tail == key else os.path.join(out_dir, "_tmp"))
            src = os.path.join(out_dir if tail == key else os.path.join(out_dir, "_tmp"), n)
            dst = os.path.join(out_dir, tail)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.abspath(src) != os.path.abspath(dst):
                os.replace(src, dst)
            found += 1
print(f"extracted {found} / {len(need)}")

small = os.path.join(DATA, "dischem_needed_images.zip")
with zipfile.ZipFile(small, "w", zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk(os.path.join(out_dir, "images")):
        for f in files:
            z.write(os.path.join(root, f), arcname=os.path.join("images", f))
print("wrote", small, f"{os.path.getsize(small) / 1e6:.0f} MB")
