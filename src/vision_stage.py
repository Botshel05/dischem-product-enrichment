"""Stage 1b: read product pack photos with an open vision-language model (vLLM, one GPU).

Writes <out>.jsonl: one line per record {"id": record_id, "vision": {...}} with the facts printed on the pack.
llm_stage.py --vision <out>.jsonl then uses this as an extra source.

Usage:
  python vision_stage.py --input "$DISCHEM_DATA/Test_Masked.csv" --images /kaggle/input --out vision_test.jsonl
Options: --model Qwen/Qwen2.5-VL-7B-Instruct-AWQ  --max-images 2  --batch 32  --limit 20
"""
import argparse, glob, json, os, time
import pandas as pd
from PIL import Image
import baseline as B
from llm_stage import extract_json, DATA

PROMPT = """These are photos of one retail product: {name} (brand: {brand}).
Transcribe ONLY what is printed on the packaging. Do not guess or add knowledge. If a photo shows a different product, ignore it.
Return one JSON object (use "" or [] when not visible):
{{"product_type":"", "claims":[], "description_text":"", "ingredients":[], "may_contain":"",
 "nutrition":{{"serving_size":"", "per_100g":{{}}, "per_serving":{{}}}},
 "directions":"", "warnings":"", "storage":[], "net_quantity":"", "variant":"", "packaging_type":""}}
- claims: short claims as printed (e.g. "fragrance free", "SPF 30", "vegan").
- description_text: any descriptive sentences printed on the pack, verbatim.
- ingredients: ONLY if an ingredient list (e.g. "Ingredients:") is printed; copy it in order, one item per ingredient. Flavour names are not ingredients.
- nutrition: nutrient name -> number exactly as printed, e.g. {{"Energy (kJ)": 288, "Protein (g)": 0.8}}.
- variant: shade / flavour / fragrance / colour name printed on the pack.
- packaging_type: Box, Bottle, Tube, Tub, Jar, Pouch, Bag, Can, Tin, Sachet, Blister Pack, Aerosol or Packet; "" if unclear."""


def image_index(root):
    idx = {}
    for p in glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True):
        idx["images/" + os.path.basename(p)] = p
    return idx


def load_img(path, max_side=1024):
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--images", required=True, help="folder that contains the extracted images (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct-AWQ")
    ap.add_argument("--max-images", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=900)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-no-desc", action="store_true", help="only products with no Product Description")
    a = ap.parse_args()

    df = pd.read_csv(a.input, dtype=str, keep_default_na=False, na_values=[""])
    if a.only_no_desc:
        df = df[df["Product Description"].isna()]
    if a.limit:
        df = df.head(a.limit)
    m = pd.read_excel(os.path.join(DATA, "image_mapping.xlsx"), dtype=str).dropna(subset=["img_filename"])
    m["img_filename"] = m.img_filename.str.replace("\\", "/")
    idx = image_index(a.images)
    print(f"indexed {len(idx)} images")
    imgs = {rid: [idx[f] for f in g.img_filename if f in idx][:a.max_images] for rid, g in m.groupby("record_id")}
    rows = [r for _, r in df.iterrows() if imgs.get(B.s(r["record_id"]))]
    print(f"{len(rows)} records with images")

    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8")}
    rows = [r for r in rows if B.s(r["record_id"]) not in done]

    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype="half", max_model_len=8192, gpu_memory_utilization=0.90, seed=42,
              limit_mm_per_prompt={"image": a.max_images},
              mm_processor_kwargs={"min_pixels": 256 * 28 * 28, "max_pixels": 1024 * 28 * 28})
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_new, seed=42)

    def build(r, extra=""):
        rid = B.s(r["record_id"]); paths = imgs[rid]
        content = [{"type": "image"} for _ in paths] + [{"type": "text", "text": PROMPT.format(
            name=B.s(r["Product Name"]), brand=B.s(r["T_BRAND"])) + extra}]
        prompt = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                          add_generation_prompt=True)
        return {"prompt": prompt, "multi_modal_data": {"image": [load_img(p) for p in paths]}}

    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as fh:
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            outs = llm.generate([build(r) for r in chunk], sp, use_tqdm=False)
            for r, o in zip(chunk, outs):
                j = extract_json(o.outputs[0].text)
                if j is None:  # one retry
                    j = extract_json(llm.generate([build(r, "\nReturn valid JSON only.")], sp, use_tqdm=False)[0].outputs[0].text)
                fh.write(json.dumps({"id": B.s(r["record_id"]), "vision": j}, ensure_ascii=False) + "\n")
            fh.flush()
            n = i + len(chunk); el = time.time() - t0
            print(f"{n}/{len(rows)}  {el/60:.1f} min  ETA {el/n*(len(rows)-n)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
