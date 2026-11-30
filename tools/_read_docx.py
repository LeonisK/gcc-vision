
import importlib.util, sys, os, glob
base = r"C:\Users\王子康\Desktop\工创赛\data\参考\视觉培训\视觉"
print("PY", sys.version.split()[0])
for m in ["docx","pypdf","fitz","pdfplumber","PyPDF2","PIL"]:
    print(m, "OK" if importlib.util.find_spec(m) else "MISSING")

# docx
try:
    import docx
    d = docx.Document(os.path.join(base, "视觉招新2027.docx"))
    print("\n===== 视觉招新2027.docx =====")
    for p in d.paragraphs:
        t = p.text.strip()
        if t: print(t)
    for i, tb in enumerate(d.tables):
        print(f"--- table {i} ---")
        for row in tb.rows:
            print(" | ".join(c.text.strip().replace("\n"," ") for c in row.cells))
except Exception as e:
    print("DOCX ERROR", repr(e))
