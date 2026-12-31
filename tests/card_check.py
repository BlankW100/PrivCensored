"""Several searches on the graphics card at once, like in a real session. For Windows."""
import subprocess, sys, threading, time
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]

def one(folder, card):
    sys.path.insert(0, folder)
    from privcensored import engine
    engine.CARDS = (card,)
    engine._result = engine.GpuTest(True, "pretend", 0)
    print("providers", __import__("onnxruntime").get_available_providers(), flush=True)
    count, stop, gap, last = [0], [False], 0.0, time.perf_counter()
    def search(name, wait):
        time.sleep(wait)
        net, blob = engine.Net(name, gpu=True, streams=True), np.random.default_rng(1).uniform(0, 1, (1, 3, 640, 640)).astype(np.float32)
        while not stop[0]:
            net.run(blob, whole=True); count[0] += 1
    names = ["centerface.onnx"] * 4 + ["nudenet_320n.onnx"] * 4 + ["nudenet_640m.onnx"] * 3
    threads = [threading.Thread(target=search, args=(n, 0 if "center" in n else 3 if "320" in n else 4), daemon=True) for n in names]
    for t in threads: t.start()
    end = time.perf_counter() + 25
    while time.perf_counter() < end:  # this thread stands for the window
        time.sleep(0.005); now = time.perf_counter(); gap = max(gap, now - last); last = now
    stop[0] = True
    cards = getattr(engine, "_cards", None)
    state = [(c.failed, sorted(c._loaded)) for c in cards.values()] if cards else sorted(getattr(engine._CardModel, "_loaded", {}))
    print(f"RESULT pictures {count[0]}, longest freeze {gap:.2f} s, card {state}", flush=True)
    __import__("os")._exit(0)

if len(sys.argv) > 2:
    one(sys.argv[1], eval(sys.argv[2]))
for card in ({"device_id": "0"}, {"device_filter": "any"}):
    for label, folder in (("OLD", root / "old"), ("NEW", root)):
        for turn in range(2):
            p = subprocess.run([sys.executable, "-X", "faulthandler", __file__, str(folder), repr(card)], capture_output=True, text=True, timeout=200)
            lines = [l for l in p.stdout.splitlines() if "RESULT" in l or "providers" in l]
            print(card, label, "exit", hex(p.returncode & 0xffffffff), lines[-1:] , p.stderr.strip().splitlines()[:2], flush=True)
