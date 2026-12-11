"""Create a small synthetic COCO dataset (colored shapes) with a few deliberately bad boxes, to try the tool without any real data.

Usage: python make_demo.py [out_dir=demo] [n_images=30]
"""
import json, os, random, sys

import cv2
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "demo"; n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
random.seed(0); np.random.seed(0); W, H = 1280, 720
os.makedirs(os.path.join(out, "images", "set_a"), exist_ok=True); os.makedirs(os.path.join(out, "images", "set_b"), exist_ok=True)
cats = [{"id": 1, "name": "circle"}, {"id": 2, "name": "square"}, {"id": 3, "name": "triangle"}]
images, anns = [], []
for i in range(n):
    im = np.full((H, W, 3), (random.randint(60, 110), random.randint(90, 140), random.randint(60, 110)), np.uint8)
    im = cv2.add(im, np.random.randint(0, 18, im.shape, dtype=np.uint8))
    name = "set_%s/img_%03d.jpg" % ("a" if i < n // 2 else "b", i + 1)
    for _ in range(random.randint(3, 8)):
        c = random.choice(cats)["id"]; s = random.randint(18, 110); x = random.randint(0, W - s); y = random.randint(0, H - s)
        col = tuple(int(v) for v in np.random.randint(120, 255, 3))
        if c == 1: cv2.circle(im, (x + s // 2, y + s // 2), s // 2, col, -1)
        elif c == 2: cv2.rectangle(im, (x, y), (x + s, y + s), col, -1)
        else: cv2.fillPoly(im, [np.array([[x + s // 2, y], [x, y + s], [x + s, y + s]])], col)
        box = [x, y, s, s]; r = random.random()
        if r < 0.10: box = [x + s * 0.5, y + s * 0.4, s * 0.6, s * 0.7]          # shifted / too small box
        elif r < 0.15: box = [random.randint(0, W - s), random.randint(0, H - s), s, s]   # box on empty background
        elif r < 0.20: c = c % 3 + 1                                               # wrong class
        anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": c, "bbox": [float(v) for v in box], "area": float(box[2] * box[3]), "iscrowd": 0})
    cv2.imwrite(os.path.join(out, "images", name), im); images.append({"id": i + 1, "file_name": name, "width": W, "height": H})
json.dump({"images": images, "annotations": anns, "categories": cats}, open(os.path.join(out, "annotations.json"), "w"))
print("wrote %d images, %d boxes to %s/" % (len(images), len(anns), out))
