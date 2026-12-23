import requests, zipfile, os, time, io
from concurrent.futures import ThreadPoolExecutor, as_completed

pkg, ver = 'nvidia-cublas', '13.5.1.27'
j = requests.get(f'https://pypi.org/pypi/{pkg}/{ver}/json', timeout=20).json()
info = next(u for u in j['urls'] if u['filename'].endswith('win_amd64.whl'))
url, total = info['url'], info['size']
CHUNK = 8 << 20
parts = [(s, min(s + CHUNK - 1, total - 1)) for s in range(0, total, CHUNK)]
out = os.path.join('deploy/_dl', info['filename'])
with open(out, 'wb') as f:
    f.truncate(total)

def fetch(part):
    for attempt in range(8):
        try:
            r = requests.get(url, headers={'Range': f'bytes={part[0]}-{part[1]}', 'User-Agent': 'Mozilla/5.0'}, timeout=(15, 30))
            r.raise_for_status()
            if len(r.content) == part[1] - part[0] + 1:
                with open(out, 'r+b') as f:
                    f.seek(part[0]); f.write(r.content)
                return len(r.content)
        except Exception as e:
            print('retry', part[0], type(e).__name__, str(e)[:60], flush=True)
        time.sleep(2)
    raise RuntimeError(part)

t0 = time.time(); done = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(fetch, p) for p in parts]
    for fut in as_completed(futs):
        done += fut.result()
        print(f'{done/1e6:.0f}/{total/1e6:.0f} MB {done/1e6/max(time.time()-t0,.1):.2f} MB/s', flush=True)
with zipfile.ZipFile(out) as z:
    for n in z.namelist():
        if n.lower().endswith('.dll'):
            base = os.path.basename(n)
            with open(os.path.join('deploy/llama', base), 'wb') as f:
                f.write(z.read(n))
            print('extracted', base, flush=True)
print('ALL DONE')
