"""Local scorer for the validation set.

  python evaluate.py <pred.csv> <gold.csv> [val_masked.csv] [--orig val_full.csv]

gold.csv = the pipeline run on val_full.csv (full information), same format as a submission.
Structured fields: item-level F1 per product (fuzzy string match), like the competition.
Text fields: content-word F1 against the gold text (a proxy for the LLM judge), and with --orig also
against the catalogue's original descriptions.
Fields listed in do_not_predict_fields are skipped. A field that is empty in both pred and gold is skipped.
Scores are shown overall and split by whether the product had a description in the masked input.
"""
import argparse, difflib, json, re
import pandas as pd

TEXT = ["online_name", "short_description", "long_description"]
STRUCT = ["ingredient_information", "storage_instructions", "variant_attributes", "product_specifications",
          "weight", "dimensions", "nutritional_information"]
STOP = set("""a an the and or of for to in on with by from is are be this that it its as at your you our
can may will into all any each per use using used which also than more most very not no""".split())


def norm(x):
    x = str(x).lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.%+ ]", " ", x)).strip(" .")


def num_norm(v):
    try:
        f = float(str(v).replace(",", "."))
        return str(int(f)) if f.is_integer() else str(round(f, 3))
    except Exception:
        return norm(v)


def items(field, cell):
    """Turn one submission cell into a list of comparable strings."""
    if not cell:
        return []
    try:
        v = json.loads(cell)
    except Exception:
        return []
    out = []
    if field in ("ingredient_information", "storage_instructions"):
        out = [norm(i) for i in v if norm(i)]
    elif field == "variant_attributes":
        for k, vals in v.items():
            out += [f"{k}:{norm(i)}" for i in vals if norm(i)]
    elif field == "product_specifications":
        ps = v.get("pack_size") or {}
        if ps.get("value"):
            out.append(f"pack_size:{num_norm(ps['value'])}")
        out += [f"area:{norm(a)}" for a in v.get("application_area", []) if norm(a)]
        if v.get("packaging_type"):
            out.append(f"packaging_type:{norm(v['packaging_type'])}")
        out += [f"material:{norm(a)}" for a in v.get("packaging_material", []) if norm(a)]
        out += [f"{norm(o.get('attribute', ''))}:{norm(o.get('value', ''))}" for o in v.get("other", [])
                if isinstance(o, dict) and norm(o.get("value", ""))]
    elif field == "weight":
        if v.get("value"):
            out = [f"weight:{num_norm(v['value'])}"]
    elif field == "dimensions":
        out = [f"{a}:{num_norm(v[a])}" for a in ("height", "width", "depth") if v.get(a)]
    elif field == "nutritional_information":
        ss = v.get("serving_size") or {}
        if ss.get("value"):
            out.append(f"serving:{num_norm(ss['value'])}")
        for b in ("per_100g", "per_serving"):
            out += [f"{b}:{k}:{num_norm(x)}" for k, x in (v.get(b) or {}).items()]
    return out


def match(a, b):
    if a == b:
        return True
    ka, kb = a.split(":")[0], b.split(":")[0]
    if ":" in a and ka != kb:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def f1(pred, gold):
    if not pred and not gold:
        return None
    gold_left, tp = list(gold), 0
    for p in pred:
        for g in gold_left:
            if match(p, g):
                tp += 1; gold_left.remove(g); break
    if tp == 0:
        return 0.0
    prec, rec = tp / len(pred), tp / len(gold)
    return 2 * prec * rec / (prec + rec)


def words(t):
    return [w.rstrip("s") for w in re.findall(r"[a-z0-9]+", str(t).lower()) if w not in STOP and len(w) > 1]


def text_f1(pred, gold):
    p, g = words(pred), words(gold)
    if not g:
        return None
    if not p:
        return 0.0
    from collections import Counter
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def score(pred_path, gold_path, masked_path=None, orig_path=None, quiet=False):
    p = pd.read_csv(pred_path, dtype=str, keep_default_na=False).set_index("article_id")
    g = pd.read_csv(gold_path, dtype=str, keep_default_na=False).set_index("article_id")
    ids = [i for i in g.index if i in p.index]
    m = pd.read_csv(masked_path, dtype=str, keep_default_na=False).set_index("record_id") if masked_path else None
    o = pd.read_csv(orig_path, dtype=str, keep_default_na=False).set_index("record_id") if orig_path else None
    rows = []
    for i in ids:
        dnp = set(json.loads(m.loc[i, "do_not_predict_fields"] or "[]")) if m is not None else set()
        grp = "no_desc" if (m is not None and not m.loc[i, "Product Description"]) else "has_desc"
        r = {"id": i, "group": grp}
        for c in TEXT:
            r[c] = text_f1(p.loc[i, c], g.loc[i, c])
        if o is not None:
            r["short_vs_original"] = text_f1(p.loc[i, "short_description"], o.loc[i, "Short Description"])
            r["long_vs_original"] = text_f1(p.loc[i, "long_description"], o.loc[i, "Product Description"])
        for c in STRUCT:
            r[c] = None if c in dnp else f1(items(c, p.loc[i, c]), items(c, g.loc[i, c]))
        rows.append(r)
    df = pd.DataFrame(rows)
    fields = TEXT + STRUCT
    df["overall"] = df[fields].astype(float).mean(axis=1, skipna=True)
    cols = fields + [c for c in ["short_vs_original", "long_vs_original"] if c in df] + ["overall"]
    table = pd.DataFrame({"all": df[cols].astype(float).mean()})
    for grp in ["has_desc", "no_desc"]:
        if (df.group == grp).any():
            table[grp] = df[df.group == grp][cols].astype(float).mean()
    table["n_scored"] = df[cols].notna().sum()
    if not quiet:
        print(f"{pred_path}  ({len(ids)} products)")
        print(table.round(3).to_string())
    return table, df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pred"); ap.add_argument("gold"); ap.add_argument("masked", nargs="?")
    ap.add_argument("--orig")
    a = ap.parse_args()
    score(a.pred, a.gold, a.masked, a.orig)
