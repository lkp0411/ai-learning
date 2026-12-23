import os, re

base = r"C:\Users\27200\Documents\deepseek-harness\default-workspace\python-demo\learning\week_4_5_6"
lines = open(os.path.join(base, "shiwuwu_source.txt"), encoding="utf-8").read().split("\n")

# drop leading html attr / news lead lines
start = 0
for i, l in enumerate(lines):
    if l.startswith("中华人民共和国国民经济和社会发展第十五个五年"):
        start = i
        break

# TOC ends at the second occurrence of a line starting with 第一篇
pian_idx = [i for i, l in enumerate(lines) if re.match(r"^第[一二三四五六七八九十百]+篇", l)]
print("pian occurrences", pian_idx[:4])
if len(pian_idx) >= 2:
    body_start = pian_idx[1]
else:
    body_start = start

body = lines[body_start:]
# trim useless tail
cut = len(body)
for i, l in enumerate(body):
    if "扫一扫在手机打开当前页" in l or "【打印" in l or "【关闭" in l:
        cut = i
        break
body = body[:cut]

pian_re = re.compile(r"^第([一二三四五六七八九十百]+)篇\s*(.*)$")
zhang_re = re.compile(r"^第([一二三四五六七八九十百]+)章\s*(.*)$")
jie_re = re.compile(r"^第([一二三四五六七八九十百]+)节\s*(.*)$")
col_re = re.compile(r"^专栏[0-9一二三四五六七八九十]+")

files = []
cur = None
naming = []

outdir = os.path.join(base, "docs")
os.makedirs(outdir, exist_ok=True)

for l in body:
    m = pian_re.match(l)
    if m:
        # start a new file
        if cur:
            files.append(cur)
        cur = {"title": l, "lines": [l]}
        continue
    if cur is None:
        continue
    mz = zhang_re.match(l)
    if mz:
        cur["lines"].append("## " + l)
        continue
    mj = jie_re.match(l)
    if mj:
        cur["lines"].append("### " + l)
        continue
    cur["lines"].append(l)
if cur:
    files.append(cur)

print("pian files", len(files))
for i, f in enumerate(files, 1):
    title = f["lines"][0]
    clean = re.sub(r"\s+", "_", title).replace("/", "_")
    # keep short: 十五五_01
    fname = f"十五五_{i:02d}_{clean}.md"
    content = "\n".join(["# " + f["lines"][0]] + [x for x in f["lines"][1:]])
    open(os.path.join(outdir, fname), "w", encoding="utf-8").write(content)
    naming.append((fname, len(content)))
print(len(naming), sum(n for _, n in naming))
for n in naming:
    print(n)
