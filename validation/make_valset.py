"""Build a local validation set from unlabelled_data.csv that mimics how Test_Masked.csv hides information.

Outputs (in the challenge folder, next to the original CSVs):
  val_full.csv    - the chosen catalogue records, unmasked, in test format (used to make the gold answers)
  val_masked.csv  - the same records masked like the test set (what the pipeline sees)
  val_ids.txt     - their record_ids (excluded from sibling search and classifier training, to avoid leakage)

Usage: python make_valset.py [n=240] [seed=7]
"""
import json, os, re, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DISCHEM_DATA", os.path.dirname(HERE))
MASK = "[MASKED]"


def main(n=240, seed=7):
    rng = np.random.default_rng(seed)
    t = pd.read_csv(os.path.join(DATA, "Test_Masked.csv"), dtype=str, keep_default_na=False, na_values=[""])
    u = pd.read_csv(os.path.join(DATA, "unlabelled_data.csv"), dtype=str, keep_default_na=False, na_values=[""])
    m = pd.read_excel(os.path.join(DATA, "image_mapping.xlsx"), dtype=str).dropna(subset=["img_filename"])
    has_img = set(m.record_id)

    # --- sample: same category mix as the test set, same share of products with photos (~70%) ---
    mix = t.category_group.value_counts(normalize=True)
    t_img_rate = t.record_id.isin(has_img).mean()
    # like the test set: no product whose exact name appears more than once in the catalogue
    nn = u["Product Name"].fillna("").str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    u = u[~nn.duplicated(keep=False) & u["Product Description"].notna() & u["Short Description"].notna()].copy()
    u["img"] = u.record_id.isin(has_img)
    picks = []
    for grp, share in mix.items():
        pool = u[u.category_group == grp]
        k = min(len(pool), max(1, int(round(share * n))))
        k_img = int(round(k * t.loc[t.category_group == grp, "record_id"].isin(has_img).mean()))
        with_img, no_img = pool[pool.img].index, pool[~pool.img].index
        k_img = min(k_img, len(with_img)); k_no = min(k - k_img, len(no_img))
        k_img = min(len(with_img), k - k_no)  # second pass: top up with photo products if no-photo ones ran out
        picks += list(rng.choice(with_img, size=k_img, replace=False)) + list(rng.choice(no_img, size=k_no, replace=False))
    full = u.loc[picks].drop(columns=["img"]).reset_index(drop=True)

    # do_not_predict_fields: copy the test pattern for the same category group
    dnp_by_grp = t.groupby("category_group").do_not_predict_fields.agg(lambda s: s.tolist())
    full["do_not_predict_fields"] = [rng.choice(dnp_by_grp.get(g, t.do_not_predict_fields.tolist()))
                                     for g in full.category_group]
    full = full[t.columns]

    # --- masking, calibrated to the test set ---
    p_blank_desc = t["Product Description"].isna().mean()                          # ~0.41
    p_spec_keep = t.Specifications.notna().mean() / max(u.Specifications.notna().mean(), 1e-9)  # spec table kept
    cells = [v for s in t.Specifications.dropna() for _, v in re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td></tr>", s)]
    p_cell = sum(MASK in v for v in cells) / len(cells)                            # ~0.48
    p_nut = 0.5                                                                    # nutrition values masked

    masked = full.copy()
    for i, r in masked.iterrows():
        if rng.random() < p_blank_desc:
            masked.at[i, "Short Description"] = np.nan
            masked.at[i, "Product Description"] = np.nan
        sp = r["Specifications"]
        if isinstance(sp, str):
            if rng.random() > p_spec_keep:
                masked.at[i, "Specifications"] = np.nan
            else:
                masked.at[i, "Specifications"] = re.sub(
                    r"(<tr><td>.*?</td><td>)(.*?)(</td></tr>)",
                    lambda mm: mm.group(1) + (MASK if rng.random() < p_cell else mm.group(2)) + mm.group(3), sp)
        nut = r["Nutritional Information"]
        try:
            d = json.loads(nut)
            for name, vals in (d.get("nutrients") or {}).items():
                for b in ("per_100g", "per_serving"):
                    if vals.get(b) not in (None, "") and rng.random() < p_nut:
                        vals[b] = MASK
            masked.at[i, "Nutritional Information"] = json.dumps(d, ensure_ascii=False)
        except Exception:
            pass

    full.to_csv(os.path.join(DATA, "val_full.csv"), index=False)
    masked.to_csv(os.path.join(DATA, "val_masked.csv"), index=False)
    open(os.path.join(DATA, "val_ids.txt"), "w").write("\n".join(full.record_id) + "\n")
    print(f"{len(full)} validation records | blank desc {masked['Product Description'].isna().mean():.2f} | "
          f"spec kept {masked.Specifications.notna().mean():.2f} | with photos {full.record_id.isin(has_img).mean():.2f}")


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]) if len(a) > 1 else 240, int(a[2]) if len(a) > 2 else 7)
