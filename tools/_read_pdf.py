
import os, sys
from pypdf import PdfReader
base = r"C:\Users\王子康\Desktop\工创赛\data\参考\视觉培训\视觉"
outdir = r"C:\Users\王子康\Desktop\工创赛\data\参考\视觉培训\_txt"
os.makedirs(outdir, exist_ok=True)

def dump(name, limit_pages=None, head=6000):
    path = os.path.join(base, name)
    r = PdfReader(path)
    pages = r.pages if limit_pages is None else r.pages[:limit_pages]
    text = []
    for i, p in enumerate(pages):
        try:
            t = p.extract_text() or ""
        except Exception as e:
            t = f"[page {i+1} error {e}]"
        text.append(f"\n----- p{i+1} -----\n{t}")
    full = "".join(text)
    safe = name.replace(".pdf", "").replace("《","").replace("》","").replace("（","(").replace("）",")")
    with open(os.path.join(outdir, safe + ".txt"), "w", encoding="utf-8") as f:
        f.write(full)
    print(f"\n########## {name}  pages={len(r.pages)} chars={len(full)} ##########")
    print(full[:head])

dump("《视觉组介绍与入门指南》.pdf", head=9000)
dump("视觉招新2026（供参考）.pdf", head=2500)
