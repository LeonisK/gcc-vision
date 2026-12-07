
import os
from pypdf import PdfReader
p = r"C:\Users\王子康\Desktop\工创赛\data\参考\规则\intelligence20260617.pdf"
r = PdfReader(p)
print("PAGES", len(r.pages))
texts = []
for i, page in enumerate(r.pages):
    try:
        t = page.extract_text() or ""
    except Exception as e:
        t = f"[error {e}]"
    texts.append(f"\n===== 第 {i+1} 页 =====\n{t}")
full = "".join(texts)
out = r"C:\Users\王子康\Desktop\工创赛\data\参考\规则\intelligence20260617.txt"
with open(out, "w", encoding="utf-8") as f:
    f.write(full)
print("CHARS", len(full))
print(full[:6000])
