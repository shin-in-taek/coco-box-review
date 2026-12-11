"""coco-box-review: a small web tool for reviewing and fixing COCO-format bounding-box annotations.

Standard library + OpenCV only. The original annotation file is never modified: every change (removed boxes, newly drawn boxes,
dropped images, reviewed images) is stored in <out_dir>/state.json together with the user name and time, and a cleaned COCO file
is written on export.

Usage:  python server.py --gt annotations.json --img_dir images/ --out_dir review_out/ [--port 8765] [--name MyDataset]
Then open the printed URL (it contains an access token) in a browser.
"""
import argparse, collections, functools, json, os, re, secrets, shutil, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True); ap.add_argument("--img_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--port", type=int, default=8765); ap.add_argument("--name", default="GT"); ap.add_argument("--host", default="127.0.0.1", help="bind address; keep 127.0.0.1 and use an SSH tunnel unless you know the network is trusted")
ap.add_argument("--group_regex", default=None, help="optional regex with one capture group applied to file_name to group images in the sidebar (default: the directory part of file_name)")
A = ap.parse_args()
os.makedirs(A.out_dir, exist_ok=True); CACHE = os.path.join(A.out_dir, "_jpg_cache"); os.makedirs(CACHE, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__)); STATE = os.path.join(A.out_dir, "state.json"); LOCK = threading.Lock(); DLOCK = threading.Lock(); NEW_BASE = 0   # ids of newly drawn boxes start above this value (set after loading)
TOKF = os.path.join(A.out_dir, ".token")
TOKEN = open(TOKF).read().strip() if os.path.exists(TOKF) else secrets.token_urlsafe(12)
open(TOKF, "w").write(TOKEN); os.chmod(TOKF, 0o600)

G = json.load(open(A.gt)); IMG = {i["id"]: i for i in G["images"]}; ANN = {a["id"]: a for a in G["annotations"]}
BY = collections.defaultdict(list)
for a in G["annotations"]: BY[a["image_id"]].append(a)
NAMES = {c["id"]: c.get("name", str(c["id"])) for c in G.get("categories", [])} or {c: str(c) for c in sorted({a["category_id"] for a in G["annotations"]})}
NEW_BASE = max(list(ANN) + [0]) + 10_000_000
GRX = re.compile(A.group_regex) if A.group_regex else None


def group_of(f):
    if GRX:
        m = GRX.search(f); return m.group(1) if m else "(other)"
    return os.path.dirname(f) or "all"


def load_state():
    """excluded: {box id: {u: user, t: time}}, reviewed / dropped: {image id: {u, t}}, added: {new id: {image_id, category_id, bbox, u, t}}."""
    s = json.load(open(STATE)) if os.path.exists(STATE) else {}
    def norm(v): return {int(k): x for k, x in v.items()} if isinstance(v, dict) else {int(k): {"u": "?", "t": ""} for k in (v or [])}
    return {"excluded": norm(s.get("excluded")), "reviewed": norm(s.get("reviewed")), "added": {int(k): v for k, v in (s.get("added") or {}).items()}, "dropped": norm(s.get("dropped"))}


def public(s):
    users = collections.Counter(v["u"] for v in s["excluded"].values())
    return {"excluded": sorted(s["excluded"]), "reviewed": sorted(s["reviewed"]), "who": {k: v["u"] for k, v in s["excluded"].items()},
            "rwho": {k: v["u"] for k, v in s["reviewed"].items()}, "users": dict(users), "dropped": {k: v["u"] for k, v in s["dropped"].items()},
            "added": [[k, v["image_id"], v["category_id"]] + v["bbox"] + [v["u"]] for k, v in sorted(s["added"].items())]}


def write_tsv(s):
    """Keep human-readable TSV tables of every change up to date."""
    p = os.path.join(A.out_dir, "excluded_boxes.tsv"); L = ["ann_id\timage_id\tfile_name\tclass_id\tclass\tx\ty\tw\th\tuser\ttime"]
    for k in sorted(s["excluded"]):
        a = ANN[k]; v = s["excluded"][k]; x, y, w, h = a["bbox"]
        L.append("%d\t%d\t%s\t%d\t%s\t%.1f\t%.1f\t%.1f\t%.1f\t%s\t%s" % (k, a["image_id"], IMG[a["image_id"]]["file_name"], a["category_id"], NAMES.get(a["category_id"], ""), x, y, w, h, v["u"], v["t"]))
    open(p + ".tmp", "w").write("\n".join(L) + "\n"); os.replace(p + ".tmp", p)
    p = os.path.join(A.out_dir, "added_boxes.tsv"); L = ["new_id\timage_id\tfile_name\tclass_id\tclass\tx\ty\tw\th\tuser\ttime"]
    for k, v in sorted(s["added"].items()):
        L.append("%d\t%d\t%s\t%d\t%s\t%.1f\t%.1f\t%.1f\t%.1f\t%s\t%s" % ((k, v["image_id"], IMG[v["image_id"]]["file_name"], v["category_id"], NAMES.get(v["category_id"], "")) + tuple(v["bbox"]) + (v["u"], v["t"])))
    open(p + ".tmp", "w").write("\n".join(L) + "\n"); os.replace(p + ".tmp", p)
    p = os.path.join(A.out_dir, "dropped_images.tsv"); L = ["image_id\tfile_name\tn_boxes\tuser\ttime"] + ["%d\t%s\t%d\t%s\t%s" % (k, IMG[k]["file_name"], len(BY[k]), v["u"], v["t"]) for k, v in sorted(s["dropped"].items())]
    open(p + ".tmp", "w").write("\n".join(L) + "\n"); os.replace(p + ".tmp", p)
    p = os.path.join(A.out_dir, "reviewed_images.tsv"); L = ["image_id\tfile_name\tuser\ttime"] + ["%d\t%s\t%s\t%s" % (k, IMG[k]["file_name"], v["u"], v["t"]) for k, v in sorted(s["reviewed"].items())]
    open(p + ".tmp", "w").write("\n".join(L) + "\n"); os.replace(p + ".tmp", p)


def save_state(s):
    with LOCK:
        if os.path.exists(STATE): shutil.copyfile(STATE, os.path.join(A.out_dir, "state.bak.json"))
        tmp = STATE + ".tmp"; json.dump({"excluded": s["excluded"], "reviewed": s["reviewed"], "added": s["added"], "dropped": s["dropped"], "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "gt": A.gt}, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, STATE)
        write_tsv(s)


def jpg_path(iid):
    p = os.path.join(CACHE, "%d.jpg" % iid)
    if not os.path.exists(p):
        im = cv2.imread(os.path.join(A.img_dir, IMG[iid]["file_name"]))
        if im is None: return None
        cv2.imwrite(p + ".tmp.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90]); os.replace(p + ".tmp.jpg", p)
    return p


@functools.lru_cache(maxsize=48)
def decoded(iid):
    p = jpg_path(iid); return cv2.imread(p) if p else None


def crop_jpg(aid, pad=3.0, size=176):
    a = ANN[aid]; im = decoded(a["image_id"])
    if im is None: return None
    x, y, w, h = a["bbox"]; s = max(max(w, h) * pad, 96); cx, cy = x + w / 2, y + h / 2; H, W = im.shape[:2]
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2)); s = int(round(s)); c = np.zeros((s, s, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if sx1 > sx0 and sy1 > sy0: c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = im[sy0:sy1, sx0:sx1]
    k = size / s; c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    cv2.rectangle(c, (int((x - x0) * k), int((y - y0) * k)), (int((x + w - x0) * k), int((y + h - y0) * k)), (80, 255, 80), 1)
    return cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def export(s):
    ex = set(s["excluded"]); rv = set(s["reviewed"]); out = {}; write_tsv(s)
    dr = set(s["dropped"])
    for tag, keep_img in (("gt_cleaned.json", lambda i: i not in dr), ("gt_cleaned_reviewed_only.json", lambda i: i in rv and i not in dr)):
        g = {k: v for k, v in G.items() if k not in ("images", "annotations")}
        g["images"] = [i for i in G["images"] if keep_img(i["id"])]; ids = {i["id"] for i in g["images"]}
        g["annotations"] = [a for a in G["annotations"] if a["id"] not in ex and a["image_id"] in ids]
        g["annotations"] += [{"id": k, "image_id": v["image_id"], "category_id": v["category_id"], "bbox": v["bbox"], "area": v["bbox"][2] * v["bbox"][3], "iscrowd": 0, "added_by": v["u"]}
                             for k, v in sorted(s["added"].items()) if v["image_id"] in ids]
        g["info"] = {"source_gt": A.gt, "cleaned": time.strftime("%Y-%m-%d %H:%M:%S"), "excluded_boxes": len(ex), "reviewed_images": len(rv), "added_boxes": len(s["added"]), "dropped_images": len(dr), "excluded_by_user": dict(collections.Counter(v["u"] for v in s["excluded"].values())), "note": "original annotations with reviewer changes applied (removed boxes, drawn boxes, dropped images)"}
        p = os.path.join(A.out_dir, tag); json.dump(g, open(p, "w")); out[tag] = {"path": p, "images": len(g["images"]), "boxes": len(g["annotations"])}
    out["dropped_images.tsv"] = {"path": os.path.join(A.out_dir, "dropped_images.tsv"), "images": len(dr), "boxes": sum(len(BY[k]) for k in dr)}
    out["added_boxes.tsv"] = {"path": os.path.join(A.out_dir, "added_boxes.tsv"), "images": len({v["image_id"] for v in s["added"].values()}), "boxes": len(s["added"])}
    out["excluded_boxes.tsv"] = {"path": os.path.join(A.out_dir, "excluded_boxes.tsv"), "images": len({ANN[k]["image_id"] for k in ex}), "boxes": len(ex)}
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def ok(self):
        if ("gtc=" + TOKEN) in (self.headers.get("Cookie") or ""): return True
        return parse_qs(urlparse(self.path).query).get("k", [""])[0] == TOKEN

    def send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)): body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if not self.ok(): return self.send(403, b"forbidden: open the URL printed by the server (with ?k=...)", "text/plain")
        try:
            if u.path == "/":
                return self.send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8",
                                 {"Set-Cookie": "gtc=%s; Path=/; SameSite=Strict" % TOKEN, "Cache-Control": "no-store"})
            if u.path == "/api/data":
                imgs = [{"id": i["id"], "f": i["file_name"], "g": group_of(i["file_name"]), "w": i["width"], "h": i["height"],
                         "a": [[a["id"], a["category_id"]] + [round(v, 1) for v in a["bbox"]] for a in BY[i["id"]]]} for i in G["images"]]
                return self.send(200, {"name": A.name, "classes": NAMES, "images": imgs, "state": public(load_state())}, extra={"Cache-Control": "no-store"})
            if u.path == "/api/state": return self.send(200, public(load_state()), extra={"Cache-Control": "no-store"})
            if u.path.startswith("/img/"):
                p = jpg_path(int(u.path.split("/")[2]))
                return self.send(200, open(p, "rb").read(), "image/jpeg", {"Cache-Control": "max-age=86400"}) if p else self.send(404, b"", "text/plain")
            if u.path.startswith("/crop/"):
                b = crop_jpg(int(u.path.split("/")[2]))
                return self.send(200, b, "image/jpeg", {"Cache-Control": "max-age=86400"}) if b else self.send(404, b"", "text/plain")
            self.send(404, b"not found", "text/plain")
        except Exception as e:
            self.send(500, str(e).encode(), "text/plain")

    def do_POST(self):
        if not self.ok(): return self.send(403, b"forbidden", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path.startswith("/api/delta"):   # clients send only what changed, so several reviewers can work at the same time
                with DLOCK:
                    s = load_state(); u = (str(body.get("user") or "?").strip() or "?")[:30]; t = time.strftime("%Y-%m-%d %H:%M:%S"); log = []
                    for x in body.get("ex_add", []):
                        x = int(x)
                        if x in ANN and x not in s["excluded"]: s["excluded"][x] = {"u": u, "t": t}; log.append((t, u, "exclude", x))
                    for x in body.get("ex_del", []):
                        if s["excluded"].pop(int(x), None): log.append((t, u, "restore", int(x)))
                    for x in body.get("rv_add", []):
                        x = int(x)
                        if x in IMG and x not in s["reviewed"]: s["reviewed"][x] = {"u": u, "t": t}
                    for x in body.get("drop_add", []):   # drop a whole image
                        x = int(x)
                        if x in IMG and x not in s["dropped"]:
                            s["dropped"][x] = {"u": u, "t": t}; log.append((t, u, "drop_image", x)); s["reviewed"].setdefault(x, {"u": u, "t": t})
                    for x in body.get("drop_del", []):
                        if s["dropped"].pop(int(x), None): log.append((t, u, "restore_image", int(x)))
                    for b in body.get("add_new", []):   # newly drawn box
                        iid = int(b["image_id"]); c = int(b["category_id"]); x, y, w, h = [round(float(v), 1) for v in b["bbox"]]
                        if iid in IMG and c in NAMES and w >= 2 and h >= 2:
                            nid = max([NEW_BASE] + list(s["added"])) + 1; s["added"][nid] = {"image_id": iid, "category_id": c, "bbox": [x, y, w, h], "u": u, "t": t}; log.append((t, u, "add", nid))
                    for x in body.get("add_del", []):
                        if s["added"].pop(int(x), None): log.append((t, u, "delete_added", int(x)))
                    save_state(s)
                    if log: open(os.path.join(A.out_dir, "actions_log.tsv"), "a").write("".join("%s\t%s\t%s\t%d\n" % r for r in log))
                return self.send(200, public(s))
            if self.path.startswith("/api/export"): return self.send(200, export(load_state()))
            self.send(404, b"not found", "text/plain")
        except Exception as e:
            self.send(500, str(e).encode(), "text/plain")


if __name__ == "__main__":
    print("%s: %d images, %d boxes, %d classes" % (A.name, len(IMG), len(ANN), len(NAMES)))
    print("Open: http://localhost:%d/?k=%s" % (A.port, TOKEN), flush=True)
    ThreadingHTTPServer((A.host, A.port), H).serve_forever()
