"""EXPERIMENT (not used in the final pipeline: it lowered both local and leaderboard scores).
Clean an LLM submission with evidence rules + classifiers trained on unlabelled_data.csv.

Usage: python postprocess.py <Test_Masked.csv> <submission_in.csv> <submission_out.csv> [unlabelled_data.csv]

Fixes applied (all deterministic, CPU only, < 1 minute):
 1. product_specifications.other: drop attributes that duplicate dedicated fields (weight, pack size, dimensions...).
 2. packaging_type: keep only a known packaging word that the record states; otherwise use a classifier
    trained on catalogue spec tables, but only where the reference very likely has the field.
 3. application_area: blank for categories that never carry it; classifier where the record masks it.
 5. ingredient_information: dropped when it only repeats words from the product name (e.g. flavours).
 4. variant_attributes: flavours entered as shades (food / sports / vitamins) are moved to flavour.
"""
import difflib, json, re, sys, os
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import baseline as B

# v2: only drop numeric facts that duplicate dedicated fields (harmless duplicates are not penalised,
# but a mismatching number is; other extras are left alone)
DUP_ATTRS = {"weight", "net_weight", "volume", "pack_size", "width", "height", "depth", "dimensions", "serving_size"}
OVERRIDE_CONF = 0.8  # replace an LLM packaging value only when the classifier is this sure it is different
PACK_TYPES = ["Box", "Bottle", "Tube", "Tub", "Can", "Blister Pack", "Bag", "Carton", "Jar", "Pouch", "Packet",
              "Tin", "Clam-Shell", "Aerosol", "Wrapper", "Sachet", "Card"]
NO_APPLICATION_AREA = {"BABY CLOTHING", "BABY FOOD AND FEEDING", "BABY HARDWARE", "BABY HEALTH", "BABY HOME AND SAFETY",
                       "BABY TOYS", "BEAUTY EXPENSE", "HAIR SALON PROFESSIONAL", "HOME SCENTS", "NUTRITION CATEGORY",
                       "SPORTS RELATED", "VITAMINS / HERBAL", "DIAPERS AND WIPES", "MATERNITY", "BABY FMCG"}
FLAVOUR_GROUPS = {"SPORTS RELATED", "NUTRITION CATEGORY", "VITAMINS / HERBAL", "BABY FOOD AND FEEDING"}
# share of catalogue records per group whose spec table has a packaging type (from unlabelled_data.csv)
PACK_GROUPS = {"BABY FOOD AND FEEDING", "BABY HEALTH", "BABY HYGIENE", "BEAUTY", "MATERNITY", "NUTRITION CATEGORY",
               "PERFUMERY", "PERSONAL CARE", "VITAMINS / HERBAL", "COSMETICS"}
PACK_CONF = 0.6
# scent words in a fragrance product name are not ingredients (freesia, green tea mist)
NAME_ING_GROUPS = {"HOME SCENTS", "PERFUMERY"}  # food names often ARE ingredients (peanuts, oats), so food is kept


def text(df):
    return (df["Product Name"].fillna("") + " | " + df["T_BMC"].fillna("") + " | " + df["T_CATEGORY"].fillna("") +
            " | " + df["T_DEPARTMENT"].fillna("") + " | " + df["category_group"].fillna("") + " | " +
            df["Short Description"].fillna("").str[:300]).str.lower()


class Clf:
    def __init__(self, texts, labels):
        self.v1 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.v2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
        X = hstack([self.v1.fit_transform(texts), self.v2.fit_transform(texts)]).tocsr()
        self.m = LogisticRegression(C=8, max_iter=3000).fit(X, labels)

    def predict(self, texts):
        X = hstack([self.v1.transform(texts), self.v2.transform(texts)]).tocsr()
        P = self.m.predict_proba(X)
        return self.m.classes_[P.argmax(1)], P.max(1)


def norm_area(a):
    a = a.strip().title()
    return {"Lip": "Lips", "Eye": "Eyes", "Underarm": "Underarms", "Underams": "Underarms"}.get(a, a)


def train(unl_path, exclude=()):
    u = pd.read_csv(unl_path, dtype=str, keep_default_na=False, na_values=[""])
    u = u[~u["record_id"].isin(set(exclude))]  # never train on the records being predicted (no leakage)
    spec = u["Specifications"].map(lambda x: B.parse_spec_table(B.s(x)))
    pt = spec.map(lambda d: d.get("packaging type", "").strip().title().replace("Blister pack", "Blister Pack"))
    m = pt.isin(PACK_TYPES)
    pack = Clf(text(u[m]), pt[m])
    aa = spec.map(lambda d: d.get("application area", ""))
    first = aa.map(lambda x: norm_area(re.split(r",| and ", x)[0]) if x else "")
    vc = first.value_counts()
    ok = first.isin(vc[vc >= 10].index) & (first != "")
    area = Clf(text(u[ok]), first[ok])
    return pack, area


AMBIGUOUS = {"Can", "Card", "Carton", "Tin", "Wrapper", "Box"}  # common non-packaging words / packaging-material mentions


def find_pack_word(src):
    """Packaging word stated in the text, e.g. 'in a pouch', 'reseal the bag'. Earliest mention wins."""
    best, pos = "", 10 ** 9
    for p in PACK_TYPES:
        if p in AMBIGUOUS:
            continue
        m = re.search(r"\b" + re.escape(p.lower()) + r"s?\b", src)
        if m and m.start() < pos:
            best, pos = p, m.start()
    return best


def main(test_path, sub_in, sub_out, unl_path):
    t = pd.read_csv(test_path, dtype=str, keep_default_na=False, na_values=[""]).set_index("record_id")
    s = pd.read_csv(sub_in, dtype=str, keep_default_na=False)
    pack, area = train(unl_path, exclude=t.index)
    tx = text(t.reset_index()).values
    pk_pred, pk_conf = pack.predict(tx)
    ar_pred, ar_conf = area.predict(tx)
    pos = {rid: i for i, rid in enumerate(t.index)}
    stats = dict(ing_dropped=0, other_dropped=0, pack_set=0, pack_cleared=0, area_cleared=0, area_set=0, shade_moved=0)

    for idx, row in s.iterrows():
        rid = row["article_id"]; r = t.loc[rid]; i = pos[rid]
        grp = B.s(r["category_group"])
        raw_spec = B.s(r["Specifications"])
        spec = B.parse_spec_table(raw_spec)
        masked = {k.lower() for k, v in re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td></tr>", raw_spec) if B.MASK in v}
        src = " ".join(B.s(r[c]) for c in ["Product Name", "Short Description", "Product Description"]).lower()

        if row["product_specifications"]:
            ps = json.loads(row["product_specifications"])
            n0 = len(ps["other"])
            ps["other"] = [o for o in ps["other"] if re.sub(r"[^a-z]+", "_", o["attribute"].lower()).strip("_") not in DUP_ATTRS]
            stats["other_dropped"] += n0 - len(ps["other"])

            # packaging type
            if not spec.get("packaging type"):
                stated = find_pack_word(src)
                old = ps["packaging_type"].strip()
                canon = next((p for p in PACK_TYPES if p.lower() == old.lower()), "")
                if stated:
                    new = stated
                elif canon:  # keep the LLM's valid value unless the classifier is very sure otherwise
                    new = pk_pred[i] if (pk_conf[i] >= OVERRIDE_CONF and pk_pred[i] != canon) else canon
                elif "packaging type" in masked or (grp in PACK_GROUPS and pk_conf[i] >= PACK_CONF):
                    new = pk_pred[i]
                else:
                    new = ""
                stats["pack_set"] += bool(new) and new != old
                stats["pack_cleared"] += bool(old) and not new
                ps["packaging_type"] = new

            # application area
            if not spec.get("application area"):
                if grp in NO_APPLICATION_AREA:
                    stats["area_cleared"] += bool(ps["application_area"])
                    ps["application_area"] = []
                elif "application area" in masked and not ps["application_area"]:
                    ps["application_area"] = [ar_pred[i]]; stats["area_set"] += 1
            s.at[idx, "product_specifications"] = B.to_cell("product_specifications", ps)

        # ingredients that only restate the product name (flavour words), with no ingredient list in the source
        if row["ingredient_information"] and "ingredient" not in src and grp in NAME_ING_GROUPS:
            ings = json.loads(row["ingredient_information"])
            name_words = re.sub(r"[^a-z ]", " ", B.s(r["Product Name"]).lower()).split()
            in_name = lambda w: any(difflib.SequenceMatcher(None, w, x).ratio() >= 0.8 for x in name_words)
            if ings and all(all(in_name(w) for w in re.sub(r"[^a-z ]", " ", str(i).lower()).split()) for i in ings):
                s.at[idx, "ingredient_information"] = ""; stats["ing_dropped"] += 1

        if row["variant_attributes"]:
            va = json.loads(row["variant_attributes"])
            if grp in FLAVOUR_GROUPS and va["shade"]:
                for v in va["shade"]:
                    if v.lower() not in {f.lower() for f in va["flavour"]}:
                        va["flavour"].append(v)
                va["shade"] = []; stats["shade_moved"] += 1
            s.at[idx, "variant_attributes"] = B.to_cell("variant_attributes", va)

    s.to_csv(sub_out, index=False)
    print(stats)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], a[4] if len(a) > 4 else os.path.join(os.path.dirname(a[1]), "unlabelled_data.csv"))
