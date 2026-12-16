"""Stage 3: combine the two runs, using the field choices measured on the local validation set.

  python combine.py <masked_input.csv> <plain.csv> <rich.csv> <out.csv>

plain.csv = llm_stage.py with --no-siblings and no --vision (all products)
rich.csv  = llm_stage.py with --vision and siblings, --only-no-desc
For products WITH a description everything comes from the plain run (photos hurt there).
For products WITHOUT one, these fields come from the rich run; all others (variants, nutrition, ...) from plain.
"""
import sys
import pandas as pd

RICH_FIELDS = ["short_description", "long_description", "ingredient_information", "storage_instructions",
               "product_specifications"]


def combine(inp, plain, rich, out):
    m = pd.read_csv(inp, dtype=str, keep_default_na=False).set_index("record_id")
    P = pd.read_csv(plain, dtype=str, keep_default_na=False).set_index("article_id")
    R = pd.read_csv(rich, dtype=str, keep_default_na=False).set_index("article_id")
    no_desc = [i for i in P.index if not m.loc[i, "Product Description"] and i in R.index]
    for c in RICH_FIELDS:
        P.loc[no_desc, c] = R.loc[no_desc, c]
    P.reset_index().to_csv(out, index=False)
    print(f"combined: {len(no_desc)} products without a description took {RICH_FIELDS} from the rich run")


if __name__ == "__main__":
    combine(*sys.argv[1:5])
