import requests, zipfile, os, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13435'
CHUNK = 8 << 20
NTHREADS = 6

def get_assets():
    r = requests.get(API, timeout=20, headers={'User-Agent': 'x'})
    r.raise_for_status()
    return {a['name']: a for a in r.json()['assets']}

def fetch_chunk(asset_url, path, start, end, total):
    for attempt in range(8):
        try:
            h = {'Accept': 'application/octet-stream', 'User-Agent': 'x', 'Range': f'bytes={start}-{end}'}
            with requests.get(asset_url, headers=h, stream=True, timeout=(15, 30)) as r:
                r.raise_for_status()
                data = r.content
            if len(data) == end - start + 1:
                with open(path, 'r+b') as f:
                    f.seek(start)
                    f.write(data)
                return len(data)
            print(f'  bad chunk {start}-{end}: got {len(data)}', flush=True)
        except Exception as e:
            print(f'  chunk {start}-{end} attempt {attempt+1}: {type(e).__name__} {str(e)[:60]}', flush=True)
        time.sleep(2)
    raise RuntimeError(f'chunk {start}-{end} failed')

def download(asset, path, nthreads=NTHREADS):
    total = asset['size']
    with open(path, 'wb') as f:
        f.truncate(total)
    ranges = [(s, min(s + CHUNK - 1, total - 1)) for s in range(0, total, CHUNK)]
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=nthreads) as ex:
        futs = {ex.submit(fetch_chunk, asset['url'], path, s, e, total): (s, e) for s, e in ranges}
        for fut in as_completed(futs):
            done += fut.result()
            if done % (64 << 20) < CHUNK or done >= total:
                el = time.time() - t0
                print(f'{done/1e6:.0f}/{total/1e6:.0f} MB, {done/1e6/max(el,0.1):.2f} MB/s', flush=True)
    print(f'done {path} in {time.time()-t0:.0f}s', flush=True)

if __name__ == '__main__':
    assets = get_assets()
    names = ['llama-b13435-bin-win-cuda-13.5-x64.zip', 'cudart-llama-bin-win-cuda-13.5-x64.zip']
    os.makedirs('deploy/llama', exist_ok=True)
    for name in names:
        p = os.path.join('deploy/_dl', name)
        if not (os.path.exists(p) and os.path.getsize(p) == assets[name]['size']):
            download(assets[name], p)
        with zipfile.ZipFile(p) as z:
            z.extractall('deploy/llama')
        print('extracted', name, flush=True)
    print('ALL DONE')
