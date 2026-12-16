"""Dis-Chem Product Data Enrichment - rule-based baseline (no GPU, no LLM).

Extracts only explicit facts from the supplied record; leaves unverifiable fields blank.
Usage: python baseline.py <input_csv> <output_csv>
"""
import json, re, sys, html
import pandas as pd

MASK = "[MASKED]"
EMPTY = {
    "ingredient_information": [], "storage_instructions": [],
    "variant_attributes": {"shade": [], "flavour": [], "fragrance": [], "other": []},
    "product_specifications": {"pack_size": {"value": "", "unit": ""}, "application_area": [],
                               "packaging_type": "", "packaging_material": [], "other": []},
    "weight": {"value": "", "unit": ""},
    "dimensions": {"height": "", "width": "", "depth": "", "unit": ""},
    "nutritional_information": {"serving_size": {"value": "", "unit": ""}, "per_100g": {}, "per_serving": {}},
}
TEXT_COLS = ["online_name", "short_description", "long_description"]
COLS = ["article_id"] + TEXT_COLS + list(EMPTY)


def s(x):
    return "" if pd.isna(x) else str(x).strip()


def ok(v):
    return bool(v) and MASK not in v


# ---------------- parsing helpers ----------------
def parse_spec_table(spec):
    """HTML <table> -> {key_lower: value}, dropping masked values."""
    out = {}
    for k, v in re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td></tr>", spec or "", flags=re.S):
        k, v = html.unescape(k).strip(), html.unescape(v).strip()
        if ok(v):
            out.setdefault(k.lower(), v)
    return out


SECTION_RE = re.compile(r"\n\s*\n(?=(Key Features|Usage Instructions|Warnings|Storage|Specifications|Ingredients)\s*:)")


def split_sections(desc):
    """Split description into main text and named sections."""
    parts = SECTION_RE.split("\n\n" + desc)
    main, secs = parts[0].strip(), {}
    i = 1
    while i < len(parts) - 1:
        name, body = parts[i], parts[i + 1]
        body = re.sub(r"^\s*" + re.escape(name) + r"\s*:\s*", "", body.strip())
        secs[name.lower()] = body.strip()
        i += 2
    return main, secs


def bullets(text):
    items = [re.sub(r"^[•\-\*]\s*", "", l).strip() for l in re.split(r"\n|(?<=\.)\s*•", text)]
    return [i.rstrip(" .") for i in items if i and i not in ("•",)]


SIZE_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(ml|l|g|kg|mg|mcg|s|pack|pk|caps|tabs|tablets|capsules|sachets|'s)\b", re.I)
UNIT_MAP = {"pk": "pack", "'s": "s"}


def size_from_name(name):
    m = list(SIZE_RE.finditer(name))
    if not m:
        return None
    v, u = m[-1].group(1).replace(",", "."), m[-1].group(2).lower()
    return v, UNIT_MAP.get(u, u)


def split_ingredients(txt):
    txt = re.sub(r"^\s*ingredients\s*:?\s*", "", txt, flags=re.I).strip().rstrip(".")
    out, depth, cur = [], 0, ""
    for ch in txt:  # split on commas not inside brackets
        depth += ch in "([" ; depth -= ch in ")]"
        if ch == "," and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return [o for o in out if o]


def sentences(t):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", t) if x.strip()]


NUT_MAP = [  # (pattern, key)
    (r"energy.*kj", "energy_kj"), (r"energy.*kcal", "energy_kcal"),
    (r"of which total sugar|total sugar|sugars?", "total_sugar_g"),
    (r"carbohydrate", "carbohydrate_g"), (r"dietary fib", "dietary_fibre_g"),
    (r"saturated fat", "saturated_fat_g"), (r"monounsaturated", "monounsaturated_fat_g"),
    (r"polyunsaturated", "polyunsaturated_fat_g"), (r"trans fat", "trans_fat_g"),
    (r"total fat|^fat", "total_fat_g"), (r"protein", "protein_g"),
    (r"sodium", "sodium_mg"), (r"cholesterol", "cholesterol_mg"),
]


def nut_key(name):
    n = name.lower()
    for pat, key in sorted(NUT_MAP, key=lambda p: -len(p[0])):  # longest/most specific first
        if re.search(pat, n):
            if key == "saturated_fat_g" and ("mono" in n or "poly" in n):
                continue
            return key
    return re.sub(r"[^a-z0-9]+", "_", n).strip("_")


def num(v):
    try:
        f = float(str(v).replace(",", "."))
        return int(f) if f.is_integer() else f
    except Exception:
        return None


def parse_nutrition(raw):
    try:
        d = json.loads(raw)
    except Exception:
        return None
    nuts = d.get("nutrients") or {}
    if not nuts:
        return None
    out = {"serving_size": {"value": "", "unit": ""}, "per_100g": {}, "per_serving": {}}
    # nut_key() tries the most specific patterns first, so "Of which saturated fat" maps to saturated_fat_g
    for name, vals in nuts.items():
        k = nut_key(name)
        for basis in ("per_100g", "per_serving"):
            v = (vals or {}).get(basis)
            if v is not None and MASK not in str(v) and num(v) is not None:
                out[basis][k] = num(v)
    ss = s(d.get("serving_size"))
    m = re.match(r"([\d.,]+)\s*(.*)", ss)
    if m and MASK not in ss:
        unit = m.group(2).strip()
        if unit.count("(") > unit.count(")"):
            unit += ")"
        out["serving_size"] = {"value": m.group(1), "unit": unit}
    return out if (out["per_100g"] or out["per_serving"]) else None


# ---------------- per-record enrichment ----------------
def enrich(r):
    name, brand = s(r["Product Name"]), s(r["T_BRAND"])
    sd, pdsc = s(r["Short Description"]), s(r["Product Description"])
    spec = parse_spec_table(s(r["Specifications"]))
    main, secs = split_sections(pdsc) if pdsc else ("", {})
    out = {c: None for c in COLS}
    out["article_id"] = s(r["record_id"])

    # online_name: supplied name, light clean-up
    out["online_name"] = re.sub(r"\s+", " ", name.replace("û", "u")).strip()

    # short_description: source short desc, else first 2 sentences of main text
    sd_clean = re.split(r"\s+Specifications\b", sd)[0].strip()
    out["short_description"] = sd_clean or " ".join(sentences(main)[:2])

    # long_description: name + main text + key features + usage (no spec dumps)
    body = re.split(r"\s*Specifications\s*:", main)[0].strip()
    feats = bullets(secs.get("key features", ""))
    usage = bullets(secs.get("usage instructions", ""))
    long_parts = [body] if body else []
    if feats:
        long_parts.append("Key features: " + "; ".join(feats) + ".")
    if usage:
        long_parts.append(" ".join(u if u.endswith(".") else u + "." for u in usage))
    long = " ".join(long_parts).strip()
    if long and not long.lower().startswith(name.lower()[:15]):
        long = f"{out['online_name']}. " + long
    out["long_description"] = long

    # ingredients
    full = pdsc + "\n" + sd
    m = re.search(r"\bIngredients?\s*:?\s+(.+?)(?:\n\n|$)", full, flags=re.S)
    ings = split_ingredients(m.group(1)) if m else []
    out["ingredient_information"] = ings[:80]

    # storage
    st = secs.get("storage", "")
    if not st:
        m = re.search(r"((?:Store|Keep)[^.]*?(?:cool|dry|refrigerat|temperature|sunlight|reach of children)[^.]*\.)", full)
        st = m.group(1) if m else ""
    out["storage_instructions"] = [x for x in [st.split("\n")[0].strip()] if x]

    # variant attributes
    va = {"shade": [], "flavour": [], "fragrance": [], "other": []}
    for k, slot in [("shade", "shade"), ("colour", "shade"), ("color", "shade"),
                    ("flavour", "flavour"), ("flavor", "flavour"), ("fragrance", "fragrance"), ("scent", "fragrance")]:
        if k in spec:
            va[slot].append(spec[k])
    out["variant_attributes"] = va

    # product specifications
    ps = json.loads(json.dumps(EMPTY["product_specifications"]))
    pk = spec.get("pack size")
    nm = size_from_name(name)
    if pk:
        m = re.match(r"([\d.,]+)\s*(.*)", pk)
        ps["pack_size"] = {"value": m.group(1).replace(",", "."), "unit": m.group(2).strip()} if m else {"value": pk, "unit": ""}
    elif nm:
        ps["pack_size"] = {"value": nm[0], "unit": nm[1]}
    if "application area" in spec:
        ps["application_area"] = [a.strip() for a in re.split(r",|/", spec["application area"]) if a.strip()]
    ps["packaging_type"] = spec.get("packaging type", "")
    if "packaging material" in spec:
        ps["packaging_material"] = [a.strip() for a in spec["packaging material"].split(",") if a.strip()]
    if spec.get("recyclable packaging"):
        ps["other"].append({"attribute": "recyclable_packaging", "value": spec["recyclable packaging"]})
    for c in re.split(r",", spec.get("certifications", "")):
        if c.strip():
            ps["other"].append({"attribute": "certification", "value": c.strip()})
    for k in ["preparation state", "skin type", "spf", "hair type", "finish", "make-up finish", "coverage", "material"]:
        if k in spec:
            ps["other"].append({"attribute": k.replace(" ", "_").replace("-", "_"), "value": spec[k]})
    out["product_specifications"] = ps

    # weight: explicit spec value, else g/kg from name
    if "weight" in spec:
        out["weight"] = {"value": spec["weight"], "unit": ""}
    elif nm and nm[1] in ("g", "kg"):
        out["weight"] = {"value": nm[0], "unit": nm[1]}

    # dimensions: explicit spec axes only
    dims = {"height": spec.get("height", ""), "width": spec.get("width", ""), "depth": spec.get("depth", ""), "unit": ""}
    if any(dims[a] for a in ("height", "width", "depth")):
        out["dimensions"] = dims

    out["nutritional_information"] = parse_nutrition(s(r["Nutritional Information"]))

    # respect do_not_predict_fields
    try:
        dnp = set(json.loads(s(r["do_not_predict_fields"]) or "[]"))
    except Exception:
        dnp = set()
    for f in dnp:
        if f in out:
            out[f] = None
    return out


def to_cell(field, v):
    if field == "article_id" or field in TEXT_COLS:
        return v or ""
    if v is None or v == EMPTY[field]:
        return ""  # blank = field's empty value
    return json.dumps(v, ensure_ascii=False)


def run(inp, outp):
    df = pd.read_csv(inp, dtype=str, keep_default_na=False, na_values=[""])
    rows = [enrich(r) for _, r in df.iterrows()]
    sub = pd.DataFrame([{c: to_cell(c, o[c]) for c in COLS} for o in rows], columns=COLS)
    sub.to_csv(outp, index=False)
    return sub


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
