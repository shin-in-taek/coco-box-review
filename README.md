# coco-box-review

A small web tool for **reviewing and fixing COCO-format bounding-box annotations** in the browser.
One Python file and one HTML file, no build step, no database. Only the standard library and OpenCV.

Use it when a dataset's ground-truth boxes are noisy and you want people to go through them, throw out the bad ones,
redraw the wrong ones, and end up with a cleaned annotation file — without ever touching the original.

## What it does

- **Remove / restore boxes** with one click. Removed boxes are shown in red with a cross.
- **Draw new boxes** with `Shift` + drag, then pick the class.
- **Drop a whole image** (`Del`) when it should not be used at all.
- **Two views**
  - *Image view*: the image with all its boxes, zoom (wheel) and pan (drag).
  - *Box grid*: crops of every box of one class on one page, for fast triage. Sort by size to find tiny or huge outliers.
- **Several reviewers at once**: each client sends only what it changed, and pulls the others' changes every few seconds.
- **Who did what**: every change is stored with the user name and time.
- **The original file is never modified.** Changes live in a separate folder and a cleaned COCO file is written on export.

## Quick start

```bash
pip install opencv-python numpy

# 1. make a small synthetic dataset to play with (colored shapes, with some bad boxes on purpose)
python make_demo.py demo 30

# 2. start the server
python server.py --gt demo/annotations.json --img_dir demo/images --out_dir demo/review --name Demo

# 3. open the URL it prints, e.g.  http://localhost:8765/?k=<token>
```

With your own data, point `--gt` at a COCO json (`images`, `annotations`, `categories`) and `--img_dir` at the folder
that the `file_name` fields are relative to.

| Option | Default | Meaning |
|---|---|---|
| `--gt` | (required) | COCO annotation file to review. Read-only. |
| `--img_dir` | (required) | Root folder of the images. |
| `--out_dir` | (required) | Where the review state and outputs are written. |
| `--port` | `8765` | Port to listen on. |
| `--host` | `127.0.0.1` | Bind address. See *Remote use* below before changing it. |
| `--name` | `GT` | Title shown in the page. |
| `--group_regex` | directory of `file_name` | Regex with one capture group, used to group images in the sidebar. |

## Keys

| Key | Action |
|---|---|
| Click on a box | Remove / restore it (the smallest box under the cursor is picked) |
| `D` / `→`, `A` / `←` | Next / previous image. Both mark the image you leave as *reviewed* |
| `X` | Remove / restore all visible boxes in the image |
| `Shift` + drag | Draw a new box, then choose its class (`Esc` cancels) |
| Click on a drawn box | Delete it |
| `Del` | Drop / restore the whole image |
| `H` | Hide boxes to see the image underneath |
| Wheel, drag, `F` | Zoom, pan, fit to window |
| `Z` | Undo the last remove / restore |

Clicking a class in the sidebar hides or shows it. In the box grid, clicking a class shows only that class.

## Output files

Everything is written to `--out_dir`. All files except the two `gt_cleaned*.json` are updated on every change.

| File | Content |
|---|---|
| `state.json` | The full review state (the source of truth). `state.bak.json` is the previous version. |
| `excluded_boxes.tsv` | Removed boxes: annotation id, image, class, box, user, time |
| `added_boxes.tsv` | Newly drawn boxes: new id, image, class, box, user, time |
| `dropped_images.tsv` | Dropped images: image id, file name, number of boxes, user, time |
| `reviewed_images.tsv` | Images marked as reviewed: image id, file name, user, time |
| `actions_log.tsv` | Append-only log of every action (time, user, action, id) |
| `gt_cleaned.json` | **Export**: original annotations minus removed boxes and dropped images, plus drawn boxes |
| `gt_cleaned_reviewed_only.json` | **Export**: same, restricted to images marked as reviewed |

The two export files are written when you press **Export cleaned annotations**; press it again after more review.
Drawn boxes get ids above every original id and carry an `added_by` field, so they are easy to tell apart.

Use `gt_cleaned_reviewed_only.json` to evaluate while the review is still in progress: it never mixes reviewed and
unreviewed images.

## Remote use

The server usually runs on a machine that holds the data, and you open the page from your laptop.

**SSH tunnel (recommended).** Keep the default `--host 127.0.0.1` and forward the port:

```bash
ssh -L 8765:localhost:8765 user@server
# then open http://localhost:8765/?k=<token> on your laptop
```

In VS Code Remote-SSH the same thing is *Ports → Forward a Port → 8765*. Every reviewer with an account on the server
can do this independently, and they all work on the same state.

**Server inside a Docker container.** Bind inside the container with `--host 0.0.0.0`, then forward from the host to
the container address (`docker inspect` shows it), e.g. `ssh -L 8765:172.17.0.2:8765 user@server`, or publish the port
when you create the container (`-p 127.0.0.1:8765:8765`).

**Access token.** The server creates a random token on first start (`<out_dir>/.token`) and refuses requests without it.
Opening the printed URL once stores it in a cookie. To revoke access, delete `.token` and restart.

The token is a shared password sent over plain HTTP, and user names are self-declared. That is fine behind an SSH tunnel
or on a trusted network. Do not expose the port to the public internet as it is.

## Notes and limits

- Boxes cannot be resized in place: remove the box and draw a new one.
- Deleting a drawn box cannot be undone with `Z` (it stays in `actions_log.tsv`).
- If two reviewers toggle the same box, the last action wins. Split the work by group.
- Images are converted to JPEG once and cached in `<out_dir>/_jpg_cache` to keep the page fast with large PNGs.
- Only `bbox` annotations are handled; segmentation masks and keypoints are passed through unchanged for kept boxes.

## License

MIT
