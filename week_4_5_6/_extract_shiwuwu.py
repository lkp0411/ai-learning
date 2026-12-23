import re, html, os

src = os.path.join(os.environ.get("TEMP", "."), "shiwuwu.html")
h = open(src, encoding="utf-8", errors="ignore").read()
i = h.find('id="UCAP-CONTENT"')
j = h.find('id="UCAP-CONTENT"', i + 20)
body = h[i:]
# cut at first page nav / end marker
for marker in ['<div class="pages', 'id="pages"', "相关稿件", "扫一扫在手机打开当前页"]:
    k = body.find(marker)
    if k > 0:
        body = body[:k]
        break
body = re.sub(r"<script.*?</script>|<style.*?</style>", "", body, flags=re.S)
body = re.sub(r"<br\s*/?>|</p>|</div>", "\n", body)
body = re.sub(r"<[^>]+>", "", body)
body = html.unescape(body)
lines = [l.strip() for l in body.split("\n")]
lines = [l for l in lines if l]
txt = "\n".join(lines)
out = os.path.join(r"C:\Users\27200\Documents\deepseek-harness\default-workspace\python-demo\learning\week_4_5_6", "shiwuwu_source.txt")
open(out, "w", encoding="utf-8").write(txt)
print("chars", len(txt))
print(txt[:300])
chs = [l for l in lines if re.match(r"^第[一二三四五六七八九十百]+(篇|章|节)", l)]
print("headings", len(chs))
print(chs[:40])
