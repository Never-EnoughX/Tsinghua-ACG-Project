"""Serve the simulation inspector on loopback. All simulation happens locally."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import webbrowser
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent


def frame_data(cache):
    import numpy as np

    def values(data, places=4):
        return np.asarray(data, dtype=float).round(places).tolist()

    x, y = cache["water_x"], cache["water_y"]
    water = cache["water_z"]
    # Use the exact primary water lattice, including the far banks.
    grid = water
    # Cross-section through the central abdominal row.
    rest = cache["belly_rest"]
    cut_y = float(np.median(rest[:, 1]))
    row = int(np.argmin(abs(y - cut_y)))
    slice_ids = np.argsort(abs(rest[:, 1] - cut_y))[:max(9, len(rest) // 6)]
    surface = rest[slice_ids] + cache["belly_delta"][:, slice_ids]
    # Keep the upper envelope at each x station to visualize the contact surface.
    bins = np.linspace(rest[:, 0].min() - 1.e-5, rest[:, 0].max() + 1.e-5, 14)
    sections = []
    for lo, hi in zip(bins, bins[1:]):
        ids = np.flatnonzero((rest[slice_ids, 0] >= lo) & (rest[slice_ids, 0] < hi))
        if len(ids):
            top = ids[np.argmax(rest[slice_ids[ids], 2])]
            sections.append(top)
    surface = surface[:, sections][:, :, [0, 2]]
    scale = max(0.015, float(np.quantile(abs(grid[::2,::2,::2]), 0.992)))
    height_bytes = np.rint(np.clip(grid / scale, -1, 1) * 127).astype(np.int8)
    hull_x=np.linspace(-.76,.76,49)
    hull=np.zeros((len(water),len(hull_x)))
    if "body_node_xy" in cache:
        nodes=np.asarray(cache["body_node_xy"]).reshape(-1,2)
        xs,ys=np.unique(nodes[:,0]),np.unique(nodes[:,1])
        order=np.lexsort((nodes[:,0],nodes[:,1]))
        dz=(cache["body_node_z"]-np.asarray(cache["body_node_rest_z"]).reshape(-1))[:,order].reshape(len(water),len(ys),len(xs))
        j=np.clip(np.searchsorted(ys,cut_y)-1,0,len(ys)-2)
        u=np.clip((cut_y-ys[j])/(ys[j+1]-ys[j]),0.,1.)
        between=(1-u)*dz[:,j]+u*dz[:,j+1]
        torso=cache["torso_z"]
        for f in range(len(water)):
            hull[f]=np.interp(hull_x,xs,between[f])-torso[f]
    strip = cache["ribbon_pos"].reshape(len(water), -1, 5, 3)
    near_half = strip[:, :strip.shape[1] // 2 + 1]
    band_profile = np.concatenate((near_half[:, :, 0], near_half[:, ::-1, -1]), axis=1)
    contacts = []
    abdomen = cache["belly_impulse"]
    pairs = cache["bunny_pair_impulse"] if "bunny_pair_impulse" in cache else np.zeros_like(abdomen)
    for j in range(cache["bunny_pos"].shape[1]):
        hits = np.flatnonzero((abdomen[:,j]>1.e-6)|(pairs[:,j]>1.e-6))
        if len(hits):
            f=int(hits[0])
            contacts.append({"rabbit": j+1,"frame":f,"kind":"肚皮" if abdomen[f,j]>1.e-6 else "另一只兔子"})
    return {
        "time": values(cache["time"]), "torso": values(cache["torso_z"]), "contacts": contacts,
        "sphere": values(cache["bunny_pos"]), "radius": values(cache["bunny_radius"]),
        "waterX": values(x), "waterY": values(y),
        "waterLine": values(water[:,row,:]), "hullXs":values(hull_x),"hullOffsets":values(hull),
        "waterBytes": base64.b64encode(height_bytes.tobytes()).decode("ascii"),
        "waterScale": scale, "belly": values(surface), "row": round(float(y[row]), 3),
        "bandZ": values(cache["ribbon_pos"][:, cache["ribbon_pos"].shape[1] // 2, 2]),
        "bandProfile": values(band_profile[:, :, [0, 2]]),
        "indent": values(cache["indentation"]),
    }


def serve(port, open_browser):
    import numpy as np
    from simulate import load_config, run_scene

    base = load_config()
    @lru_cache(maxsize=6)
    def dataset(mode):
        if mode == "film" and (ROOT / "results/scene.npz").is_file():
            with np.load(ROOT / "results/scene.npz", allow_pickle=False) as saved:
                data = frame_data(saved)
        else:
            cfg = dict(base)
            if mode == "empty":
                cfg["bunny_count"] = 0
            elif mode == "single":
                cfg["bunny_count"] = 1
            elif mode == "heavy":
                cfg["bunny_count"] = 1
                cfg["bunny_mass"] *= 1.45
            cache, _ = run_scene(cfg)
            data = frame_data(cache)
        return gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(),compresslevel=1)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                body = (ROOT / "demo.html").read_bytes()
                mime = "text/html; charset=utf-8"
            elif url.path == "/data":
                mode = parse_qs(url.query).get("mode", ["film"])[0]
                if mode not in ("film", "empty", "single", "heavy"):
                    self.send_error(400)
                    return
                # Taichi's CUDA context belongs to the thread that creates it.
                # Every numerical request uses the same persistent worker.
                try:
                    body = solver.submit(dataset,mode).result()
                except RuntimeError as exc:
                    self.log_error("Simulation failed: %s",exc)
                    self.send_error(500,"Simulation failed; see the local console")
                    return
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            if url.path=="/data":
                self.send_header("Content-Encoding","gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    with ThreadPoolExecutor(max_workers=1) as solver, ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    from runtime import simulation_python
    interpreter = simulation_python()
    if Path(interpreter).resolve() != Path(sys.executable).resolve():
        sys.exit(subprocess.call([interpreter,str(Path(__file__).resolve()),*sys.argv[1:]]))
    args = argparse.ArgumentParser()
    args.add_argument("--port", type=int, default=0)
    args.add_argument("--no-browser", action="store_true")
    options = args.parse_args()
    serve(options.port, not options.no_browser)
