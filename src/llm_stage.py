"""Stage 2: LLM enrichment on top of the rule-based baseline.

The rule-based pass keeps the explicit numeric facts (pack size, weight, dimensions, nutrition).
The LLM writes the text fields and the semantic lists (ingredients, storage, variants,
application area, packaging, other specs), using only the supplied record.

Run (DISCHEM_DATA = folder with the challenge files; see run_pipeline.sh for the full pipeline):
  python src/llm_stage.py --input "$DISCHEM_DATA/template_input.csv" --out tmpl.csv        # quick check, 14 rows
  python src/llm_stage.py --input "$DISCHEM_DATA/Test_Masked.csv" --out plain_test.csv --no-siblings

Runs on one GPU with vLLM (e.g. Kaggle T4 16 GB). Options: --model Qwen/Qwen2.5-7B-Instruct-AWQ --batch 64 --limit 20
If DISCHEM_DATA is not set, the parent folder of this script is used.
Progress is cached in <out>.cache.jsonl, so an interrupted run resumes where it stopped.
"""
import argparse, json, os, re, time
import numpy as np
import pandas as pd
import baseline as B

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DISCHEM_DATA", os.path.dirname(HERE))  # folder with the challenge CSVs

WORDING = {"default": "original wording (do not copy long passages verbatim)",
           "source": "reuse the record's own wording for the key facts and claims, with only light rewording for flow"}
RULES_T = """You enrich product records for Dis-Chem, a South African pharmacy retailer.
Use ONLY facts stated in the supplied record. Lines starting with "Pack photo" were read from photos of the
product's own packaging and count as supplied information. If a pack photo fact conflicts with the record
(size, origin, variant, packaging), the record wins: ignore the conflicting photo fact.
Lines starting with "Related catalogue product" describe a DIFFERENT item from the same brand range. Reuse only
general range facts that clearly also apply to this item (what the range is, how it works, shared free-from claims),
written with THIS item's name, character, flavour or shade. Never copy a related item's size, shade, flavour,
ingredients, nutrition or item-specific features.
When information is thin, write one or two short, plain, factual sentences. No marketing filler and no invented
benefits; a short accurate description scores better than a long vague one. Never use outside knowledge, never guess.
An accurate omission is better than a plausible invention: leave anything unsupported empty.

Field rules:
- online_name: brand + product name + material variant/size, as supplied. Fix only casing/obvious typos; do not drop size, shade or model.
- short_description: 1-2 sentence summary of what the product is or does. No bullets. Must not be identical to the opening of long_description.
- long_description: start with the full product name and what it is or is for, then useful supported details (key features, how to use). Plain prose, UK English, {wording}. Keep every qualifier ("may help", "up to"). No pack-size dumps or spec tables.
- ingredient_information: if a full ingredient list is given, every ingredient in source order and wording. Otherwise the named key ingredients/actives mentioned in the text (e.g. "hyaluronic acid", "vitamin e"). Keep "may contain ..." allergen statements as items.
- storage_instructions: storage sentences exactly as stated (e.g. "store in a cool, dry place.").
- variant_attributes: shade (colour/shade), flavour, fragrance (scent, or "fragrance-free" if stated), other (theme, edition, variant names). Usually derivable from the name.
- application_area: body areas the product is applied to, only if stated or obvious from product type wording (e.g. "Face", "Lip", "Hair").
- packaging_type / packaging_material: only if stated in the record (e.g. "Bottle", "Pouch", "Box"; "glass").
- other_specifications: list of {"attribute","value"} for explicit facts such as model, product_type, fragrance_type, certification (Vegan, Halaal, Paraben Free ...), recyclable_packaging, spf, skin_type, age range, material/fabric_composition.
Return ONLY one JSON object with exactly these keys:
{"online_name":"","short_description":"","long_description":"","ingredient_information":[],"storage_instructions":[],
 "variant_attributes":{"shade":[],"flavour":[],"fragrance":[],"other":[]},
 "application_area":[],"packaging_type":"","packaging_material":[],"other_specifications":[]}"""

RULES = RULES_T.replace("{wording}", WORDING["default"])

IN_FIELDS = ["Product Name", "T_BRAND", "category_group", "T_DEPARTMENT", "T_CATEGORY", "T_BMC",
             "Short Description", "Product Description", "Specifications"]
FEWSHOT_IDS = ["388356", "43711", "456890"]  # CeraVe, Nature's Choice, Labello (from template.csv)


VISION = {}
SIBLINGS = {}  # record_id -> list of (name, short description) from unlabelled_data.csv


def _norm_name(x):
    x = x.lower()
    x = re.sub(r"\d+[.,]?\d*\s*(ml|l|g|kg|mg|mcg|s|pack|pk|x|caps|tabs|months?|m)\b", " ", x)
    return re.sub(r"[^a-z ]", " ", x)


def build_siblings(df, unl_path, thr=0.55, k=2):
    """Same-brand catalogue products with very similar names, for records that have no description."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    u = pd.read_csv(unl_path, dtype=str, keep_default_na=False, na_values=[""])
    u = u[u["Short Description"].notna() | u["Product Description"].notna()]
    u = u[~u["record_id"].isin(set(df["record_id"]))]  # never use the records being predicted (no leakage)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(
        pd.concat([df["Product Name"], u["Product Name"]]).fillna("").map(_norm_name))
    U = vec.transform(u["Product Name"].fillna("").map(_norm_name))
    ub = u["T_BRAND"].fillna("").str.lower().values
    # product-type words, taken from the catalogue's own category labels (oil, powder, cream, mask, ...)
    type_words = set()
    for c in ["T_BMC", "T_CATEGORY", "T_DEPARTMENT"]:
        for lab in u[c].dropna().unique():
            type_words |= {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", lab.lower())}
    type_words -= {"and", "for", "the", "with", "baby", "kid", "general", "other", "accessorie", "misc"}
    words = lambda x: {w.rstrip("s") for w in _norm_name(x).split() if len(w) >= 3}
    need = df[df["Product Description"].isna()]
    if not len(need):
        return
    S = cosine_similarity(vec.transform(need["Product Name"].fillna("").map(_norm_name)), U)
    for row_i, (_, r) in enumerate(need.iterrows()):
        # same brand, similar name, and the words that differ must not be product-type words
        sims = S[row_i] * (ub == B.s(r["T_BRAND"]).lower())
        mine = words(B.s(r["Product Name"]))
        top = []
        for j in sims.argsort()[::-1][:10]:
            if sims[j] < thr or len(top) == k:
                break
            if not ((mine ^ words(u["Product Name"].iloc[j])) & type_words):
                top.append(j)
        if top:
            SIBLINGS[B.s(r["record_id"])] = [(u["Product Name"].iloc[j],
                                             (B.s(u["Short Description"].iloc[j]) or B.s(u["Product Description"].iloc[j]))[:600])
                                            for j in top]


def vision_text(v, name=""):
    if not isinstance(v, dict):
        return ""
    v = dict(v)
    ings = v.get("ingredients") if isinstance(v.get("ingredients"), list) else []
    import difflib
    nm = re.sub(r"[^a-z ]", " ", name.lower()).split()
    in_name = lambda w: any(difflib.SequenceMatcher(None, w, x).ratio() >= 0.8 for x in nm)
    if ings and all(all(in_name(w) for w in re.sub(r"[^a-z ]", " ", str(i).lower()).split()) for i in ings):
        v["ingredients"] = []  # only flavour words from the name, not a printed ingredient list
    out = []
    for k, label in [("product_type", "product type"), ("variant", "variant"), ("net_quantity", "net quantity"),
                     ("packaging_type", "packaging"), ("description_text", "text"), ("claims", "claims"),
                     ("ingredients", "ingredients"), ("may_contain", "may contain"), ("directions", "directions"),
                     ("warnings", "warnings"), ("storage", "storage")]:
        val = v.get(k)
        if isinstance(val, list):
            val = ", ".join(str(x) for x in val if str(x).strip())
        if isinstance(val, str) and val.strip():
            out.append(f"Pack photo {label}: {val.strip()[:1500]}")
    return "\n".join(out)


def record_text(r, cap=3500):
    lines = []
    for f in IN_FIELDS:
        v = B.s(r.get(f))
        if f == "Specifications" and v:
            spec = B.parse_spec_table(v)
            v = "; ".join(f"{k}: {x}" for k, x in spec.items()) if spec else ("" if "<table" in v else v)
        if v:
            lines.append(f"{f}: {v[:cap]}")
    vt = vision_text(VISION.get(B.s(r.get("record_id"))), B.s(r.get("Product Name")))
    if vt:
        lines.append(vt)
    for name, desc in SIBLINGS.get(B.s(r.get("record_id")), []):
        lines.append(f"Related catalogue product (NOT this item): {name} | {desc}")
    return "\n".join(lines)


def gold_to_llm(g):
    """Convert a template.csv row to the LLM output schema (for few-shot examples)."""
    j = lambda c, d: json.loads(g[c]) if isinstance(g[c], str) and g[c] else d
    ps = j("product_specifications", B.EMPTY["product_specifications"])
    return {"online_name": g["online_name"], "short_description": g["short_description"],
            "long_description": g["long_description"],
            "ingredient_information": j("ingredient_information", []),
            "storage_instructions": j("storage_instructions", []),
            "variant_attributes": j("variant_attributes", B.EMPTY["variant_attributes"]),
            "application_area": ps["application_area"], "packaging_type": ps["packaging_type"],
            "packaging_material": ps["packaging_material"], "other_specifications": ps["other"]}


def build_fewshot(ids=FEWSHOT_IDS):
    ti = pd.read_csv(os.path.join(DATA, "template_input.csv"), dtype=str).set_index("record_id")
    tg = pd.read_csv(os.path.join(DATA, "template.csv"), dtype=str).set_index("article_id")
    msgs = []
    for i in ids:
        msgs.append({"role": "user", "content": "RECORD:\n" + record_text(ti.loc[i].to_dict())})
        msgs.append({"role": "assistant", "content": json.dumps(gold_to_llm(tg.loc[i]), ensure_ascii=False)})
    return msgs


FAMILY = {  # broad product families, so products with no same-group template still get a sensible example
    "BEAUTY": "beauty", "BEAUTY EXPENSE": "beauty", "BEAUTY SALON EXPENSE": "beauty", "COSMETICS": "beauty",
    "PERSONAL CARE": "beauty", "PERFUMERY": "beauty", "HAIR SALON PROFESSIONAL": "beauty",
    "NUTRITION CATEGORY": "food_health", "VITAMINS / HERBAL": "food_health", "SPORTS RELATED": "food_health",
    "BABY FOOD AND FEEDING": "food_health",
    "BABY HYGIENE": "baby_care", "BABY HEALTH": "baby_care", "DIAPERS AND WIPES": "baby_care", "MATERNITY": "baby_care",
    "BABY FMCG": "baby_care",
    "BABY TOYS": "goods", "BABY HARDWARE": "goods", "BABY CLOTHING": "goods", "BABY HOME AND SAFETY": "goods",
    "HOME SCENTS": "goods",
}


class ShotPicker:
    """--fewshot matched: pick 3 template examples per product: same product group first, then the most similar
    names/categories, and always at least one example in the same situation (with / without a description)."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.ti = pd.read_csv(os.path.join(DATA, "template_input.csv"), dtype=str, keep_default_na=False, na_values=[""])
        self.key = lambda r: " ".join(B.s(r.get(c)) for c in ["Product Name", "T_BMC", "T_CATEGORY", "T_DEPARTMENT",
                                                              "category_group"]).lower()
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(self.ti.apply(lambda r: self.key(r), axis=1))
        self.X = self.vec.transform(self.ti.apply(lambda r: self.key(r), axis=1))
        self.has_desc = self.ti["Product Description"].notna().values
        self.grp = self.ti["category_group"].values
        self.fam = np.array([FAMILY.get(g, "other") for g in self.grp])
        self.ids = self.ti["record_id"].values
        self.cache = {}

    def pick(self, r, k=3):
        from sklearn.metrics.pairwise import cosine_similarity
        hd = bool(B.s(r.get("Product Description")))
        sim = cosine_similarity(self.vec.transform([self.key(r)]), self.X)[0]
        g = B.s(r.get("category_group"))
        score = (sim + 2.0 * (self.grp == g) + 1.0 * (self.fam == FAMILY.get(g, "other"))
                 + 0.5 * (self.has_desc == hd))
        score[self.ids == B.s(r.get("record_id"))] = -1e9  # never show a product its own answer
        order = list(np.argsort(-score, kind="stable"))
        chosen = order[:k]
        if not any(self.has_desc[j] == hd for j in chosen):
            chosen[-1] = next(j for j in order if self.has_desc[j] == hd)
        ids = tuple(sorted(self.ids[j] for j in chosen))
        if ids not in self.cache:
            self.cache[ids] = build_fewshot(ids)
        return ids, self.cache[ids]


def extract_json(txt):
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    start = txt.find("{")
    if start < 0:
        return None
    depth = 0
    for i, ch in enumerate(txt[start:], start):
        depth += ch == "{"; depth -= ch == "}"
        if depth == 0:
            try:
                return json.loads(txt[start:i + 1])
            except Exception:
                return None
    return None


def strs(x):
    return [str(i).strip() for i in x if str(i).strip()] if isinstance(x, list) else []


def vision_nutrition(v):
    n = (v or {}).get("nutrition") if isinstance(v, dict) else None
    if not isinstance(n, dict):
        return None
    out = {"serving_size": {"value": "", "unit": ""}, "per_100g": {}, "per_serving": {}}
    for basis in ("per_100g", "per_serving"):
        for name, val in (n.get(basis) or {}).items():
            x = B.num(val)
            if x is not None:
                out[basis][B.nut_key(str(name))] = x
    m = re.match(r"\s*([\d.,]+)\s*(.*)", str(n.get("serving_size") or ""))
    if m:
        out["serving_size"] = {"value": m.group(1).replace(",", "."), "unit": m.group(2).strip()}
    return out if (out["per_100g"] or out["per_serving"]) else None


def merge(base, llm, row):
    """Baseline explicit facts win for numeric fields; LLM fills text + semantic lists."""
    out = dict(base)
    if not llm:
        llm = {}
    for f in B.TEXT_COLS:
        v = llm.get(f)
        if isinstance(v, str) and v.strip():
            out[f] = v.strip()
    ings = strs(llm.get("ingredient_information"))
    if ings and not base.get("ingredient_information"):
        out["ingredient_information"] = ings
    st = strs(llm.get("storage_instructions"))
    if st:
        out["storage_instructions"] = st
    va = llm.get("variant_attributes") or {}
    bva = base.get("variant_attributes") or B.EMPTY["variant_attributes"]
    out["variant_attributes"] = {k: (bva.get(k) or strs(va.get(k, []))) for k in ["shade", "flavour", "fragrance", "other"]}
    ps = json.loads(json.dumps(base.get("product_specifications") or B.EMPTY["product_specifications"]))
    ps["application_area"] = ps["application_area"] or strs(llm.get("application_area"))
    if not ps["packaging_type"] and isinstance(llm.get("packaging_type"), str):
        ps["packaging_type"] = llm["packaging_type"].strip()
    ps["packaging_material"] = ps["packaging_material"] or strs(llm.get("packaging_material"))
    seen = {(o["attribute"].lower(), o["value"].lower()) for o in ps["other"]}
    for o in llm.get("other_specifications") or []:
        if isinstance(o, dict) and str(o.get("attribute", "")).strip() and str(o.get("value", "")).strip():
            key = (str(o["attribute"]).lower(), str(o["value"]).lower())
            if key not in seen:
                ps["other"].append({"attribute": str(o["attribute"]).strip(), "value": str(o["value"]).strip()})
                seen.add(key)
    out["product_specifications"] = ps
    vn = vision_nutrition(VISION.get(B.s(row["record_id"])))
    if vn:  # supplied values win; pack-photo values fill masked/missing nutrients
        bn = out.get("nutritional_information") or json.loads(json.dumps(B.EMPTY["nutritional_information"]))
        for basis in ("per_100g", "per_serving"):
            for k, v in vn[basis].items():
                bn[basis].setdefault(k, v)
        if not bn["serving_size"]["value"]:
            bn["serving_size"] = vn["serving_size"]
        out["nutritional_information"] = bn
    try:
        dnp = set(json.loads(B.s(row["do_not_predict_fields"]) or "[]"))
    except Exception:
        dnp = set()
    for f in dnp:
        if f in out:
            out[f] = None
    return out


def load_model(name, max_len, gpu_mem=0.90):
    from vllm import LLM
    llm = LLM(model=name, dtype="half", max_model_len=max_len, gpu_memory_utilization=gpu_mem,
              enable_prefix_caching=True, seed=42)
    return llm.get_tokenizer(), llm


def generate(llm, prompts, max_new):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=max_new, seed=42)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    return [o.outputs[0].text for o in outs]


def build_prompt(tok, shots, r, budget, extra=""):
    """Chat prompt for one record; if it would not fit the context window, shorten the record's text step by step."""
    for cap in (3500, 2000, 1200, 700, 400):
        p = tok.apply_chat_template([{"role": "system", "content": RULES}] + shots +
                                    [{"role": "user", "content": "RECORD:\n" + record_text(r.to_dict(), cap) + extra}],
                                    tokenize=False, add_generation_prompt=True)
        if len(tok(p)["input_ids"]) <= budget:
            return p
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=900)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--vision", default="", help="jsonl from vision_stage.py")
    ap.add_argument("--no-siblings", action="store_true")
    ap.add_argument("--fewshot", choices=["fixed", "matched"], default="fixed")
    ap.add_argument("--style", choices=["default", "source"], default="default")
    ap.add_argument("--only-no-desc", action="store_true",
                    help="send only products with no Product Description to the model (others get the rules output)")
    a = ap.parse_args()
    global RULES
    RULES = RULES_T.replace("{wording}", WORDING[a.style])
    if a.vision and os.path.exists(a.vision):
        for line in open(a.vision, encoding="utf-8"):
            d = json.loads(line); VISION[d["id"]] = d["vision"]
        print(f"loaded vision facts for {len(VISION)} records")
    if not a.no_siblings:
        build_siblings(pd.read_csv(a.input, dtype=str, keep_default_na=False, na_values=[""]),
                       os.path.join(DATA, "unlabelled_data.csv"))
        print(f"related catalogue products found for {len(SIBLINGS)} records")

    import random
    random.seed(42); np.random.seed(42)

    df = pd.read_csv(a.input, dtype=str, keep_default_na=False, na_values=[""])
    if a.limit:
        df = df.head(a.limit)
    rows = [r for _, r in df.iterrows()]
    base = {B.s(r["record_id"]): B.enrich(r) for r in rows}

    cache_path = a.out + ".cache.jsonl"
    cache = {}
    if os.path.exists(cache_path):
        for line in open(cache_path, encoding="utf-8"):
            d = json.loads(line); cache[d["id"]] = d["llm"]

    tok, llm = load_model(a.model, a.max_len, a.gpu_mem)
    fixed_shots = build_fewshot()
    picker = ShotPicker() if a.fewshot == "matched" else None
    shots_for = (lambda r: picker.pick(r.to_dict())) if picker else (lambda r: (tuple(FEWSHOT_IDS), fixed_shots))
    todo = [r for r in rows if B.s(r["record_id"]) not in cache]
    if a.only_no_desc:
        todo = [r for r in todo if not B.s(r["Product Description"])]
    sent = {B.s(r["record_id"]) for r in todo}
    todo.sort(key=lambda r: shots_for(r)[0])  # same examples next to each other -> prompt caching works
    t0 = time.time()
    with open(cache_path, "a", encoding="utf-8") as fh:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            prompts = [build_prompt(tok, shots_for(r)[1], r, a.max_len - a.max_new - 16) for r in chunk]
            outs = generate(llm, prompts, a.max_new)
            for r, o in zip(chunk, outs):
                j = extract_json(o)
                if j is None:  # one retry, as allowed by the rules
                    p = build_prompt(tok, shots_for(r)[1], r, a.max_len - a.max_new - 16, "\n\nReturn valid JSON only.")
                    j = extract_json(generate(llm, [p], a.max_new)[0])
                cache[B.s(r["record_id"])] = j
                fh.write(json.dumps({"id": B.s(r["record_id"]), "llm": j}, ensure_ascii=False) + "\n")
            fh.flush()
            done = i + len(chunk)
            el = time.time() - t0
            print(f"{done}/{len(todo)}  {el/60:.1f} min  ETA {el/done*(len(todo)-done)/60:.1f} min", flush=True)

    final = [merge(base[B.s(r["record_id"])], cache.get(B.s(r["record_id"])), r) for r in rows]
    sub = pd.DataFrame([{c: B.to_cell(c, o[c]) for c in B.COLS} for o in final], columns=B.COLS)
    sub.to_csv(a.out, index=False)
    print("wrote", a.out, sub.shape, f"sent to model: {len(sent)}, failed JSON: {sum(cache.get(i) is None for i in sent)}")


if __name__ == "__main__":
    main()
