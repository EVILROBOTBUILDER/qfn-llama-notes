#!/usr/bin/env python3
"""QFN disk-MoE sweep at short context.

Varies --moe-stream-cache (slots) and --moe-stream-io-threads at a fixed -ngl,
records first-token latency, decode rate, process disk I/O, peak VRAM/RSS/swap.
Refuses to start a config when the factory leaves too little VRAM.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

BIN   = "/home/mark/projects/inference/llama.cpp/build-qfn/bin/llama-server"
MODEL = "/home/mark/models/gguf/qwen3.8-flash-next/UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf"
OUT   = "/home/mark/sessions/artifacts/qfn-llama-spike"
PORT  = 11610
NGL   = int(os.environ.get("NGL", "99"))
CTX   = int(os.environ.get("CTX", "1024"))
MAXTOK= int(os.environ.get("MAXTOK", "64"))
CACHES  = [int(x) for x in os.environ.get("CACHES", "48,96,128,192").split(",")]
THREADS = [int(x) for x in os.environ.get("THREADS", "4,8,16").split(",")]

PROMPT = "List three prime numbers greater than 10. Answer briefly."

def free_mib():
    o = subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"]).decode()
    return int(o.strip().splitlines()[0])

def proc_status(pid, key):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith(key):
                return int(line.split()[1])
    except FileNotFoundError:
        pass
    return 0

def proc_io(pid):
    d = {}
    try:
        for line in open(f"/proc/{pid}/io"):
            k, v = line.split(":")
            d[k.strip()] = int(v)
    except FileNotFoundError:
        pass
    return d

def diskstats(dev="nvme1n1"):
    sectors = 0
    for line in open("/proc/diskstats"):
        p = line.split()
        if len(p) > 12 and p[2] == dev:
            sectors = int(p[5])  # sectors read
    return sectors

def req_stream(timeout=300):
    body = json.dumps({"model":"qfn","messages":[{"role":"user","content":PROMPT}],
                       "max_tokens":MAXTOK,"temperature":0.0,"stream":True}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                               headers={"Content-Type":"application/json"})
    t0 = time.time(); ttft = None; last = None; text = ""; timings = None
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                d = json.loads(data)
            except Exception:
                continue
            if "timings" in d:
                timings = d["timings"]
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            piece = delta.get("content") or ""
            if piece:
                now = time.time()
                if ttft is None:
                    ttft = now - t0
                text += piece
                last = now
    total = time.time() - t0
    n = max(1, len(re.findall(r"\S+", text)))
    decode = (n - 1) / (last - t0 - (ttft or 0)) if last and ttft and last > t0 + (ttft or 0) else None
    return {"ttft_s": ttft, "total_s": total, "text": text[:200],
            "approx_tokens": n, "approx_decode_tps": decode, "timings": timings}

def wait_health(pid, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if subprocess.run(["kill","-0",str(pid)], capture_output=True).returncode != 0:
            return False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1).read()
            return True
        except Exception:
            time.sleep(0.5)
    return False

def main():
    rows = []
    os.makedirs(OUT, exist_ok=True)
    for cache in CACHES:
        need = cache*48*1.3056/1024 + 5.5  # GB: cache + trunk/ctx/buffers
        for thr in THREADS:
            label = f"sw-c{cache}-t{thr}"
            fm = free_mib()
            if fm < need*1024 + 1024:
                rows.append({"label":label,"skipped":f"only {fm} MiB free, need {int(need*1024)}"})
                print(label, "SKIP", fm, "MiB free"); continue
            cmd = [BIN,"-m",MODEL,"--host","127.0.0.1","--port",str(PORT),
                   "-ngl",str(NGL),"-c",str(CTX),"-t","16","--parallel","1","-fa","on",
                   "--moe-stream","--moe-stream-cache",f"{cache}s",
                   "--moe-stream-direct","--moe-stream-io-threads",str(thr),
                   "--lazy-mode","on","--no-warmup"]
            log = open(f"{OUT}/server-{label}.log","w")
            subprocess.run(["sudo","sh","-c","sync; echo 3 > /proc/sys/vm/drop_caches"],
                           capture_output=True)
            t_load = time.time()
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            peak_vram = 0; peak_rss = 0; peak_swap = 0; stop = False
            def sample():
                nonlocal peak_vram, peak_rss, peak_swap
                while not stop:
                    peak_vram = max(peak_vram, int(subprocess.check_output(
                        ["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"]).decode().split()[0]))
                    peak_rss = max(peak_rss, proc_status(p.pid,"VmRSS:"))
                    peak_swap = max(peak_swap, proc_status(p.pid,"VmSwap:"))
                    time.sleep(0.5)
            th = threading.Thread(target=sample, daemon=True); th.start()
            if not wait_health(p.pid):
                stop = True; th.join(timeout=2)
                rows.append({"label":label,"error":"load failed","log":f"server-{label}.log"})
                print(label,"LOAD FAILED"); p.kill(); p.wait(); log.close(); continue
            load_s = time.time()-t_load
            io0 = proc_io(p.pid); disk0 = diskstats()
            try:
                res = req_stream()
            except Exception as e:
                res = {"error":repr(e)}
            io1 = proc_io(p.pid); disk1 = diskstats()
            stop = True; th.join(timeout=2)
            t = res.get("timings") or {}
            row = {"label":label,"cache":cache,"threads":thr,"ngl":NGL,"ctx":CTX,
                   "prompt_n":t.get("prompt_n"),"prompt_ms":t.get("prompt_ms"),
                   "prompt_tps":t.get("prompt_per_second"),
                   "predicted_n":t.get("predicted_n"),"predicted_tps":t.get("predicted_per_second"),
                   "load_s":round(load_s,2),"peak_vram_mib":peak_vram,
                   "peak_rss_kib":peak_rss,"peak_swap_kib":peak_swap,
                   "read_bytes":io1.get("read_bytes",0)-io0.get("read_bytes",0),
                   "rchar":io1.get("rchar",0)-io0.get("rchar",0),
                   "disk_sectors_read":disk1-disk0, **res}
            rows.append(row); print(json.dumps({k:v for k,v in row.items() if k!="timings"}))
            p.terminate()
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
            log.close(); time.sleep(1)
    with open(f"{OUT}/sweep.json","w") as f: json.dump(rows,f,indent=1)
    with open(f"{OUT}/sweep.csv","w") as f:
        keys=["label","cache","threads","ngl","ctx","load_s","ttft_s","prompt_n","prompt_ms","prompt_tps",
              "predicted_n","predicted_tps","total_s","approx_decode_tps",
              "peak_vram_mib","peak_rss_kib","peak_swap_kib","read_bytes","disk_sectors_read","skipped","error"]
        f.write(",".join(keys)+"\n")
        for r in rows:
            f.write(",".join(str(r.get(k,"")) for k in keys)+"\n")
    print("written", f"{OUT}/sweep.csv")

if __name__ == "__main__":
    main()
