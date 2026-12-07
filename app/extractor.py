"""
Product image extractor for sportswear design sheets (PDF).

Pipeline per page
  1. Make two cleaned copies of the PDF with pikepdf:
       A = "shape" copy: no text, no red/magenta guide strokes  -> used to find product outlines
       B = "art" copy:   only the guide strokes that cross a product edge (or lie outside
                         every product) are removed; text that is printed ON a garment stays
  2. Render A at low resolution, find product blobs (handles grey panels / frames).
  3. Decide which stroke paths are guide lines (they leave the product outline).
  4. For each product render A and B crops at high resolution, build the silhouette from A,
     cut B with it -> transparent master image (trimmed tight).
  5. Sizes / formats are produced later from the master, so they can change instantly.
"""
import io
import math
import re

import cv2
import numpy as np
import pikepdf
import pypdfium2 as pdfium
from PIL import Image

LOW_DPI = 50          # page scan resolution for finding products
MASTER_MIN_DPI = 300  # master images are never rendered below this
MAX_MASTER_PIXELS = 18_000_000

CM = 2.54

# ---------------------------------------------------------------- size presets
# (canvas cm, product box cm or None for "canvas = product")
SIZE_PRESETS = {
    "garment":          {"label": "Garment 6.1 x 8.47 cm (product 5.3 x 7.4)", "canvas": (6.1, 8.47), "box": (5.3, 7.4)},
    "garment_nomargin": {"label": "Garment without margin (5.3 x 7.4 max)",    "canvas": None,         "box": (5.3, 7.4)},
    "old":              {"label": "Old 6.1 x 8.47 cm (product fills it)",      "canvas": (6.1, 8.47), "box": (6.1, 8.47)},
    "small":            {"label": "Shorts / cap / hat 5.38 x 4.98 cm",         "canvas": (5.38, 4.98), "box": (5.38 * 0.92, 4.98 * 0.92)},
    "original":         {"label": "Original size (as on the sheet)",           "canvas": None,         "box": None},
}

SMALL_WORDS = re.compile(r"\b(shorts?|skorts?|cap|caps|hat|hats|beanie|bucket|visor|headband|socks?)\b", re.I)


def cm_px(cm, dpi):
    return int(round(cm / CM * dpi))


# ---------------------------------------------------------------- file type
def detect_file_type(path):
    with open(path, "rb") as f:
        head = f.read(4096)
    if b"%PDF" in head[:1024]:
        return "pdf"
    if head[:4] == b"RIFF" and head[8:11].lower() == b"cdr":
        return "cdr"
    if head[:4] == b"PK\x03\x04":
        import zipfile
        try:
            with zipfile.ZipFile(path) as z:
                names = [n.lower() for n in z.namelist()]
            if any(n.startswith("content/") and (n.endswith(".cdr") or n.endswith("root.dat") or "riffdata" in n) for n in names):
                return "cdr"
        except Exception:
            pass
        return "zip"
    if head[:4] == b"8BPS":
        return "psd"
    if head[:4] in (b"\x89PNG",) or head[:3] == b"\xff\xd8\xff":
        return "image"
    if head[:10].startswith(b"%!PS"):
        return "eps"
    return "unknown"


# ---------------------------------------------------------------- geometry helpers
def mat_mul(m, n):
    """m applied first, then n (PDF convention: new_ctm = m x ctm)."""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F)


def apply(m, x, y):
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


class PageGeom:
    """Maps PDF user space -> display space (points, origin top-left, rotation applied)."""

    def __init__(self, pk_page):
        box = pk_page.obj.get("/CropBox") or pk_page.obj.get("/MediaBox")
        if box is None:
            box = pk_page.mediabox
        x0, y0, x1, y1 = [float(v) for v in box]
        mb = [float(v) for v in pk_page.mediabox]
        # crop box is clipped to media box
        x0, x1 = max(min(x0, x1), min(mb[0], mb[2])), min(max(x0, x1), max(mb[0], mb[2]))
        y0, y1 = max(min(y0, y1), min(mb[1], mb[3])), min(max(y0, y1), max(mb[1], mb[3]))
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.W, self.H = x1 - x0, y1 - y0
        self.rot = int(pk_page.obj.get("/Rotate", 0)) % 360
        if self.rot in (90, 270):
            self.dw, self.dh = self.H, self.W
        else:
            self.dw, self.dh = self.W, self.H

    def to_display(self, x, y):
        u, v = x - self.x0, self.y1 - y
        if self.rot == 90:
            return self.H - v, u
        if self.rot == 180:
            return self.W - u, self.H - v
        if self.rot == 270:
            return v, self.W - u
        return u, v


# ---------------------------------------------------------------- colours
def to_rgb(vals):
    v = [float(x) for x in vals]
    if len(v) == 1:
        return (v[0], v[0], v[0])
    if len(v) == 3:
        return tuple(v)
    if len(v) == 4:
        c, m, y, k = v
        return (1 - min(1, c + k), 1 - min(1, m + k), 1 - min(1, y + k))
    return None


def is_guide_colour(rgb):
    if rgb is None:
        return False
    r, g, b = rgb
    red = r >= 0.55 and g <= 0.42 and b <= 0.42 and r - max(g, b) >= 0.33
    magenta = r >= 0.7 and b >= 0.6 and g <= 0.3
    return red or magenta


# ---------------------------------------------------------------- content stream cleaning
TEXT_SHOW = {"Tj", "TJ", "'", '"'}
PATH_CONS = {"m", "l", "c", "v", "y", "h", "re"}
STROKE_ONLY = {"S", "s"}
FILL_ONLY = {"f", "F", "f*"}
PAINT_ALL = {"S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "n"}


def _num(o):
    try:
        return float(o)
    except Exception:
        return None


class Cleaner:
    """Walks content streams.  mode 'scan' (collect) / 'A' / 'B'."""

    def __init__(self, pdf, geom, mode, removals=None):
        self.pdf = pdf
        self.geom = geom
        self.mode = mode
        self.removals = removals or set()
        self.cands = {}   # id -> dict(points, red, kind)
        self.done_forms = set()

    def run_page(self, page):
        ops = pikepdf.parse_content_stream(page)
        res = page.obj.get("/Resources", pikepdf.Dictionary())
        out = self._walk(ops, res, (1, 0, 0, 1, 0, 0), "page", 0)
        if self.mode != "scan":
            page.obj.Contents = self.pdf.make_stream(pikepdf.unparse_content_stream(out))
            if "/Annots" in page.obj:
                del page.obj["/Annots"]

    def _walk(self, ops, res, ctm, key, depth):
        out = []
        st = {"ctm": ctm, "sc": (0, 0, 0), "fc": (0, 0, 0), "scs": 1, "fcs": 1, "tr": 0}
        stack = []
        pts = []          # on-curve points, display coords
        n_seg = 0
        cs_res = res.get("/ColorSpace", {}) if res is not None else {}

        def cs_ncomp(name):
            n = str(name)
            if n in ("/DeviceGray", "/G", "/CalGray"):
                return 1
            if n in ("/DeviceRGB", "/RGB", "/CalRGB"):
                return 3
            if n in ("/DeviceCMYK", "/CMYK"):
                return 4
            try:
                obj = cs_res[n]
                if isinstance(obj, pikepdf.Array):
                    kind = str(obj[0])
                    if kind == "/ICCBased":
                        return int(obj[1].get("/N", 3))
                    if kind in ("/Separation",):
                        return -1
                    if kind == "/DeviceN":
                        return -1
                    if kind == "/Pattern":
                        return 0
                    return cs_ncomp(obj[0])
                return cs_ncomp(obj)
            except Exception:
                return 0

        def add_pt(x, y):
            dx, dy = self.geom.to_display(*apply(st["ctm"], x, y))
            pts.append((dx, dy))

        for i, (operands, op) in enumerate(ops):
            o = str(op)
            new = (operands, op)
            if o == "q":
                stack.append(dict(st))
            elif o == "Q":
                if stack:
                    st = stack.pop()
            elif o == "cm" and len(operands) == 6:
                m = tuple(_num(x) or 0 for x in operands)
                st["ctm"] = mat_mul(m, st["ctm"])
            elif o in ("RG", "K", "G"):
                st["sc"] = to_rgb(operands)
            elif o in ("rg", "k", "g"):
                st["fc"] = to_rgb(operands)
            elif o == "CS":
                st["scs"] = cs_ncomp(operands[0])
            elif o == "cs":
                st["fcs"] = cs_ncomp(operands[0])
            elif o in ("SC", "SCN"):
                nums = [x for x in operands if _num(x) is not None]
                st["sc"] = to_rgb(nums) if st["scs"] == len(nums) and st["scs"] > 0 else None
            elif o in ("sc", "scn"):
                nums = [x for x in operands if _num(x) is not None]
                st["fc"] = to_rgb(nums) if st["fcs"] == len(nums) and st["fcs"] > 0 else None
            elif o == "Tr" and operands:
                st["tr"] = int(_num(operands[0]) or 0)
            elif o in PATH_CONS:
                nums = [_num(x) or 0 for x in operands]
                if o == "re" and len(nums) == 4:
                    x, y, w, h = nums
                    for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h)):
                        add_pt(px, py)
                    n_seg += 4
                elif o in ("m", "l") and len(nums) >= 2:
                    add_pt(nums[-2], nums[-1])
                    n_seg += o == "l"
                elif o in ("c", "v", "y") and len(nums) >= 4:
                    add_pt(nums[-2], nums[-1])
                    n_seg += 1
            elif o in PAINT_ALL:
                cid = (key, i)
                if o in STROKE_ONLY:
                    red = is_guide_colour(st["sc"])
                    self.cands.setdefault(cid, {"points": list(pts), "red": red, "kind": "line", "segs": n_seg})
                    if (self.mode == "A" and red) or (self.mode == "B" and cid in self.removals):
                        new = ([], pikepdf.Operator("n"))
                elif o in FILL_ONLY and is_guide_colour(st["fc"]) and pts:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    if max(xs) - min(xs) < 12 and max(ys) - min(ys) < 12:   # small red dot / arrow head
                        self.cands.setdefault(cid, {"points": list(pts), "red": True, "kind": "dot", "segs": n_seg})
                        if self.mode == "A" or (self.mode == "B" and cid in self.removals):
                            new = ([], pikepdf.Operator("n"))
                pts = []
                n_seg = 0
            elif o in TEXT_SHOW:
                if self.mode == "A" and st["tr"] < 4:
                    new = None
            elif o == "Do" and operands and depth < 12:
                self._do_form(operands[0], res, st["ctm"], depth)
            if new is not None:
                out.append(new)
        return out

    def _do_form(self, name, res, ctm, depth):
        try:
            xobj = res["/XObject"][str(name)]
        except Exception:
            return
        if xobj.get("/Subtype") != "/Form":
            return
        key = xobj.objgen if xobj.is_indirect else ("form", str(name), depth)
        m = tuple(float(v) for v in xobj.get("/Matrix", [1, 0, 0, 1, 0, 0]))
        fres = xobj.get("/Resources", res)
        try:
            ops = pikepdf.parse_content_stream(xobj)
        except Exception:
            return
        out = self._walk(ops, fres, mat_mul(m, ctm), key, depth + 1)
        if self.mode != "scan" and key not in self.done_forms:
            xobj.write(pikepdf.unparse_content_stream(out))
            self.done_forms.add(key)


GUIDE_LAYER = re.compile(r"guide|callout|label|note|annot|dimension|measure|instruction|spec|text", re.I)


def hide_guide_layers(pdf):
    try:
        ocp = pdf.Root.get("/OCProperties")
        if ocp is None:
            return
        off = [g for g in ocp.OCGs if GUIDE_LAYER.search(str(g.get("/Name", "")))]
        if not off:
            return
        d = ocp.D
        on = d.get("/ON")
        if on is not None:
            d.ON = pikepdf.Array([g for g in on if g.objgen not in {x.objgen for x in off}])
        d.OFF = pikepdf.Array(list(d.get("/OFF", [])) + off)
    except Exception:
        pass


def make_variant(src_path, page_index, mode, removals=None):
    pdf = pikepdf.open(src_path)
    hide_guide_layers(pdf)
    page = pdf.pages[page_index]
    geom = PageGeom(page)
    cl = Cleaner(pdf, geom, mode, removals)
    try:
        cl.run_page(page)
    except Exception:
        # unusual content stream: fall back to the page as it is (shape finding still works)
        import traceback
        traceback.print_exc()
        pdf.close()
        pdf = pikepdf.open(src_path)
        page = pdf.pages[page_index]
    # keep only this page -> smaller, faster render (layers / resources stay intact)
    for i in reversed(range(len(pdf.pages))):
        if i != page_index:
            del pdf.pages[i]
    buf = io.BytesIO()
    pdf.save(buf)
    pdf.close()
    return buf.getvalue(), cl.cands, geom


# ---------------------------------------------------------------- rendering
def render(pdf_bytes_or_doc, scale, crop=None, alpha=False):
    doc = pdf_bytes_or_doc if isinstance(pdf_bytes_or_doc, pdfium.PdfDocument) else pdfium.PdfDocument(pdf_bytes_or_doc)
    page = doc[0] if len(doc) == 1 else doc[0]
    kw = {}
    if crop is not None:
        kw["crop"] = crop
    bm = page.render(scale=scale, fill_color=(255, 255, 255, 0 if alpha else 255), may_draw_forms=False, **kw)
    img = bm.to_pil().convert("RGBA" if alpha else "RGB")
    return np.array(img)


def crop_margins(geom, box):
    """display-space box (x0,y0,x1,y1) -> pdfium crop tuple (left,bottom,right,top)."""
    x0, y0, x1, y1 = box
    return (max(0, x0), max(0, geom.dh - y1), max(0, geom.dw - x1), max(0, y0))


# ---------------------------------------------------------------- segmentation
def border_colour(img):
    b = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, 3)
    q = (b // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    k = vals[counts.argmax()]
    sel = b[keys == k]
    return sel.mean(axis=0)


def fg_mask(img, bg, tol=22):
    d = np.abs(img.astype(np.int16) - np.asarray(bg, dtype=np.int16)[None, None, :]).max(axis=2)
    return (d > tol).astype(np.uint8)


def fill_holes(mask, max_hole_area=None):
    h, w = mask.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = mask
    inv = (1 - pad).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    out = pad.copy()
    outside = lab[0, 0]
    for i in range(1, n):
        if i == outside:
            continue
        if max_hole_area is None or stats[i, cv2.CC_STAT_AREA] <= max_hole_area:
            out[lab == i] = 1
    return out[1:-1, 1:-1]


def dominant_colour(pixels):
    q = (pixels // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    j = counts.argmax()
    return pixels[keys == vals[j]].mean(axis=0), counts[j] / len(pixels)


def segment(img, px_per_mm, page_area, bg=None, depth=0):
    """Return list of dict(x,y,w,h, mask(bool, bbox-sized), bg) in img pixel coords."""
    h, w, _ = img.shape
    if bg is None:
        bg = border_colour(img)
    raw = fg_mask(img, bg)
    filled = fill_holes(raw, max_hole_area=0.2 * page_area)
    k_open = max(3, int(round(1.2 * px_per_mm)) | 1)
    k_close = max(3, int(round(1.0 * px_per_mm)) | 1)
    m = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    res = []
    min_area = (4 * px_per_mm) ** 2
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < min_area:
            continue
        cm_ = lab[y:y + ch, x:x + cw] == i
        sub = img[y:y + ch, x:x + cw]
        rawsub = raw[y:y + ch, x:x + cw].astype(bool) & cm_
        fill_ratio = area / float(cw * ch)
        if depth < 3 and fill_ratio > 0.85 and cw > 10 and ch > 10:
            dom, frac = dominant_colour(sub[cm_])
            edge = np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]]).astype(np.int16)
            edge_dom = (np.abs(edge - dom.astype(np.int16)).max(axis=1) <= 14).mean()
            raw_ratio = rawsub.sum() / float(area)
            inner = None
            if raw_ratio < 0.5:
                # a frame / box drawn around products: blank out its border band and look inside
                band = max(2, int(1.5 * px_per_mm))
                inner_img = sub.copy()
                inner_img[:band] = bg
                inner_img[-band:] = bg
                inner_img[:, :band] = bg
                inner_img[:, -band:] = bg
                inner = segment(inner_img, px_per_mm, page_area, bg=bg, depth=depth + 1)
            elif frac > 0.35 and edge_dom > 0.9:
                # a coloured panel (or a stored picture with its own background)
                inner = segment(sub, px_per_mm, page_area, bg=dom, depth=depth + 1)
            if inner and max(r["w"] * r["h"] for r in inner) < 0.8 * cw * ch \
                    and sum(r["area"] for r in inner) > 0.08 * area:
                for r in inner:
                    r["x"] += x
                    r["y"] += y
                res.extend(inner)
                continue
        res.append({"x": int(x), "y": int(y), "w": int(cw), "h": int(ch), "mask": cm_, "bg": tuple(float(c) for c in bg),
                    "area": int(area)})
    return res


def reading_order(items):
    if not items:
        return items
    items = sorted(items, key=lambda r: r["y"])
    rows, cur = [], [items[0]]
    for r in items[1:]:
        ref = cur[0]
        if r["y"] < ref["y"] + ref["h"] * 0.5:
            cur.append(r)
        else:
            rows.append(cur)
            cur = [r]
    rows.append(cur)
    out = []
    for row in rows:
        out.extend(sorted(row, key=lambda r: r["x"]))
    return out


# ---------------------------------------------------------------- page words (for type guess)
def page_words(src_path, page_index, geom):
    words = []
    try:
        doc = pdfium.PdfDocument(src_path)
        tp = doc[page_index].get_textpage()
        n = tp.count_chars()
        cur, box = "", None
        for i in range(n):
            ch = tp.get_text_range(i, 1)
            if not ch or ch.isspace():
                if cur:
                    words.append((cur, box))
                cur, box = "", None
                continue
            l, b, r, t = tp.get_charbox(i)
            p1 = geom.to_display(l, b)
            p2 = geom.to_display(r, t)
            bb = (min(p1[0], p2[0]), min(p1[1], p2[1]), max(p1[0], p2[0]), max(p1[1], p2[1]))
            box = bb if box is None else (min(box[0], bb[0]), min(box[1], bb[1]), max(box[2], bb[2]), max(box[3], bb[3]))
            cur += ch
        if cur:
            words.append((cur, box))
    except Exception:
        pass
    return words


def guess_kind(prod_box, words, aspect):
    x0, y0, x1, y1 = prod_box
    w, h = x1 - x0, y1 - y0
    near = []
    for txt, (a, b, c, d) in words:
        cx, cy = (a + c) / 2, (b + d) / 2
        if x0 - 0.3 * w <= cx <= x1 + 0.3 * w and y0 - 0.35 * h <= cy <= y1 + 0.35 * h:
            near.append(txt)
    if SMALL_WORDS.search(" ".join(near)):
        return "small", "label"
    if aspect > 1.4:
        return "small", "shape"
    return "garment", "default"


# ---------------------------------------------------------------- main per-page extraction
def extract_page(src_path, page_index, out_items, progress=None):
    """Appends products / small items of one page to out_items (list of dicts with 'rgba' master)."""
    A_bytes, cands, geom = make_variant(src_path, page_index, "A")
    docA = pdfium.PdfDocument(A_bytes)

    s_low = LOW_DPI / 72.0
    low = render(docA, s_low)
    px_mm = LOW_DPI / 25.4
    regions = segment(low, px_mm, low.shape[0] * low.shape[1])
    if not regions:
        return

    largest = max(r["area"] for r in regions)
    max_h = max(r["h"] for r in regions)
    for r in regions:
        big = r["area"] >= 0.12 * largest and r["h"] >= 0.3 * max_h and min(r["w"], r["h"]) >= 8 * px_mm
        r["role"] = "product" if big else "small"

    # --- decide which stroke paths are guide lines: they leave the product outline
    sil = np.zeros(low.shape[:2], np.uint8)
    for r in regions:
        sil[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]] |= r["mask"].astype(np.uint8)
    dil = cv2.dilate(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3 * px_mm) | 1,) * 2))
    H, W = dil.shape
    removals = set()
    line_ends = []
    for cid, c in cands.items():
        if c["kind"] != "line" or not c["points"]:
            continue
        inside = 0
        for (dx, dy) in c["points"]:
            px, py = int(dx * s_low), int(dy * s_low)
            if 0 <= px < W and 0 <= py < H and dil[py, px]:
                inside += 1
        if inside < len(c["points"]):
            removals.add(cid)
            line_ends.extend(c["points"])
    for cid, c in cands.items():
        if c["kind"] == "dot":
            xs = [p[0] for p in c["points"]]
            ys = [p[1] for p in c["points"]]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            if any(abs(cx - x) < 8 and abs(cy - y) < 8 for x, y in line_ends):
                removals.add(cid)
    B_bytes, _, _ = make_variant(src_path, page_index, "B", removals)
    docB = pdfium.PdfDocument(B_bytes)
    words = page_words(src_path, page_index, geom)

    regions = reading_order(regions)
    total = len(regions)
    for idx, r in enumerate(regions):
        if progress:
            progress(idx, total)
        item = cut_region(docA, docB, geom, r, s_low, words)
        if item is not None:
            item["page"] = page_index + 1
            out_items.append(item)


def cut_region(docA, docB, geom, r, s_low, words):
    pad_pt = 4.0
    bx0 = r["x"] / s_low - pad_pt
    by0 = r["y"] / s_low - pad_pt
    bx1 = (r["x"] + r["w"]) / s_low + pad_pt
    by1 = (r["y"] + r["h"]) / s_low + pad_pt
    bx0, by0 = max(0, bx0), max(0, by0)
    bx1, by1 = min(geom.dw, bx1), min(geom.dh, by1)
    w_pt, h_pt = bx1 - bx0, by1 - by0
    if w_pt < 2 or h_pt < 2:
        return None

    # resolution: at least 300 dpi, and enough that every size preset is a down-scale
    need = MASTER_MIN_DPI / 72.0
    for p in SIZE_PRESETS.values():
        box = p["box"] or p["canvas"]
        if box:
            bw, bh = cm_px(box[0], 300), cm_px(box[1], 300)
            need = max(need, min(bw / w_pt, bh / h_pt) * 1.05)
    s = need
    if w_pt * s * h_pt * s > MAX_MASTER_PIXELS:
        s = math.sqrt(MAX_MASTER_PIXELS / (w_pt * h_pt))

    crop = crop_margins(geom, (bx0, by0, bx1, by1))
    a = render(docA, s, crop)
    b = render(docB, s, crop)
    hh, ww = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:hh, :ww], b[:hh, :ww]

    px_mm = s * 72 / 25.4
    bg = np.array(r["bg"])
    raw = fg_mask(a, bg)
    # region mask from the page scan, scaled up -> selects which blobs belong to this product
    guide = np.zeros((hh, ww), np.uint8)
    rm = cv2.resize(r["mask"].astype(np.uint8), (max(1, int(r["w"] / s_low * s)), max(1, int(r["h"] / s_low * s))),
                    interpolation=cv2.INTER_NEAREST)
    ox, oy = int((r["x"] / s_low - bx0) * s), int((r["y"] / s_low - by0) * s)
    gy1, gx1 = min(hh, oy + rm.shape[0]), min(ww, ox + rm.shape[1])
    guide[max(0, oy):gy1, max(0, ox):gx1] = rm[max(0, -oy):gy1 - oy, max(0, -ox):gx1 - ox]
    guide = cv2.dilate(guide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * px_mm) | 1,) * 2))

    filled = fill_holes(raw)
    k = max(3, int(round(0.5 * px_mm)) | 1)
    m = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        comp = lab == i
        area = stats[i, cv2.CC_STAT_AREA]
        if (comp & (guide > 0)).sum() > 0.5 * area:
            keep[comp] = 1
    if keep.sum() == 0:
        return None
    # holes that show a coloured panel are real gaps (e.g. between drawstrings) -> keep transparent
    holes = fill_holes(keep) & (1 - keep)
    if holes.any() and np.abs(bg - 255).max() > 12:
        is_bg = fg_mask(a, bg, tol=10) == 0
        holes = holes & (~is_bg).astype(np.uint8)
    keep = keep | holes
    # thin guide remnants of the "art" copy sitting just outside the edge are cut by the mask
    alpha = keep.astype(np.uint8) * 255
    ys, xs = np.nonzero(alpha)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgba = np.dstack([b[y0:y1, x0:x1], alpha[y0:y1, x0:x1]])
    # soften the cut edge by one pixel
    al = cv2.GaussianBlur(rgba[:, :, 3].astype(np.float32), (3, 3), 0.6)
    rgba[:, :, 3] = np.clip(al, 0, 255).astype(np.uint8)

    master_dpi = s * 72
    disp_box = (bx0 + x0 / s, by0 + y0 / s, bx0 + x1 / s, by0 + y1 / s)
    aspect = (x1 - x0) / float(y1 - y0)
    kind, why = guess_kind(disp_box, words, aspect)
    return {
        "role": r["role"],
        "rgba": Image.fromarray(rgba, "RGBA"),
        "master_dpi": master_dpi,
        "kind": kind,
        "kind_reason": why,
        "box_pt": disp_box,
    }


# ---------------------------------------------------------------- output sizing
def make_output(master, master_dpi, preset, dpi, fmt):
    """master: RGBA PIL image. Returns PIL image ready to save."""
    p = SIZE_PRESETS[preset]
    mw, mh = master.size
    if p["box"] is None:
        f = dpi / master_dpi
        tw, th = max(1, round(mw * f)), max(1, round(mh * f))
        prod = master.resize((tw, th), Image.LANCZOS) if (tw, th) != (mw, mh) else master.copy()
        canvas_size = (tw, th)
    else:
        bw, bh = cm_px(p["box"][0], dpi), cm_px(p["box"][1], dpi)
        f = min(bw / mw, bh / mh)
        tw, th = max(1, round(mw * f)), max(1, round(mh * f))
        prod = master.resize((tw, th), Image.LANCZOS)
        canvas_size = (cm_px(p["canvas"][0], dpi), cm_px(p["canvas"][1], dpi)) if p["canvas"] else (tw, th)
    cw, ch = canvas_size
    canvas = Image.new("RGBA", (cw, ch), (255, 255, 255, 0))
    canvas.alpha_composite(prod, ((cw - prod.size[0]) // 2, (ch - prod.size[1]) // 2))
    if fmt == "jpg":
        white = Image.new("RGB", canvas.size, (255, 255, 255))
        white.paste(canvas, mask=canvas.split()[3])
        return white
    return canvas


def save_image(img, fmt, dpi):
    buf = io.BytesIO()
    if fmt == "jpg":
        img.save(buf, "JPEG", quality=95, dpi=(dpi, dpi), subsampling=0)
    else:
        img.save(buf, "PNG", dpi=(dpi, dpi), optimize=False, compress_level=6)
    return buf.getvalue()


# ---------------------------------------------------------------- optional extras
def render_full_page(src_path, page_index, dpi):
    doc = pdfium.PdfDocument(src_path)
    page = doc[page_index]
    bm = page.render(scale=dpi / 72.0, may_draw_forms=False)
    return bm.to_pil().convert("RGB")


def stored_pictures(src_path, min_px=48):
    out = []
    seen = set()
    with pikepdf.open(src_path) as pdf:
        for pno, page in enumerate(pdf.pages):
            for name, raw in page.images.items():
                key = raw.objgen
                if key in seen:
                    continue
                seen.add(key)
                try:
                    im = pikepdf.PdfImage(raw).as_pil_image()
                except Exception:
                    continue
                if im.width < min_px or im.height < min_px:
                    continue
                if im.mode not in ("RGB", "RGBA", "L"):
                    im = im.convert("RGB")
                out.append(im)
    return out
