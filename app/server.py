import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
import zipfile

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from PIL import Image

import extractor as E

VERSION = "v1.1"
JOBS_DIR = os.environ.get("JOBS_DIR", "/tmp/productcut_jobs")
KEEP_SECONDS = int(os.environ.get("KEEP_SECONDS", "3600"))
MAX_MB = int(os.environ.get("MAX_MB", "200"))
INKSCAPE = os.environ.get("INKSCAPE", "inkscape")

os.makedirs(JOBS_DIR, exist_ok=True)
app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

JOBS = {}
LOCK = threading.Lock()
EXTRACT_SEM = threading.Semaphore(1)   # one heavy job at a time (small servers)

TYPE_NAMES = {"pdf": "PDF", "cdr": "CorelDRAW (CDR)", "psd": "Photoshop (PSD)", "zip": "ZIP archive",
              "image": "Image (PNG/JPG)", "eps": "EPS / PostScript", "unknown": "Unknown"}


def job_dir(jid):
    if not re.fullmatch(r"[a-f0-9]{32}", jid or ""):
        abort(404)
    d = os.path.join(JOBS_DIR, jid)
    if not os.path.isdir(d):
        abort(404, "This result has expired. Please upload the file again.")
    return d


def safe_stem(name):
    stem = os.path.splitext(os.path.basename(name or "file"))[0]
    stem = re.sub(r"[^\w\- .]+", "_", stem, flags=re.UNICODE).strip(" .") or "file"
    return stem[:80]


def set_job(jid, **kw):
    with LOCK:
        JOBS.setdefault(jid, {}).update(kw)


# ---------------------------------------------------------------- cleanup
def cleanup_loop():
    while True:
        now = time.time()
        for name in os.listdir(JOBS_DIR):
            p = os.path.join(JOBS_DIR, name)
            try:
                if now - os.path.getmtime(p) > KEEP_SECONDS:
                    shutil.rmtree(p, ignore_errors=True)
                    with LOCK:
                        JOBS.pop(name, None)
            except FileNotFoundError:
                pass
        time.sleep(300)


threading.Thread(target=cleanup_loop, daemon=True).start()


# ---------------------------------------------------------------- CDR conversion
def convert_cdr(src, dst_pdf):
    if shutil.which(INKSCAPE) is None:
        raise UserError("The CDR converter (Inkscape) is not installed on this server. "
                        "Please ask the designer for a PDF, or tell the admin.")
    tmp_cdr = src if src.lower().endswith(".cdr") else src + ".cdr"
    if tmp_cdr != src:
        shutil.copyfile(src, tmp_cdr)
    env = dict(os.environ, HOME="/tmp", XDG_RUNTIME_DIR="/tmp")
    try:
        r = subprocess.run([INKSCAPE, tmp_cdr, "--export-type=pdf", f"--export-filename={dst_pdf}"],
                           capture_output=True, text=True, timeout=240, env=env)
    except subprocess.TimeoutExpired:
        raise UserError("The CDR file took too long to convert. Please ask the designer for a PDF.")
    if r.returncode != 0 or not os.path.exists(dst_pdf) or os.path.getsize(dst_pdf) < 200:
        raise UserError("This CDR file could not be converted. It is probably saved in a newer CorelDRAW "
                        "version than the converter can read. Ask the designer to send a PDF, or to "
                        "'Save As' CorelDRAW X7 (or older) and send it again.")
    return dst_pdf


class UserError(Exception):
    pass


# ---------------------------------------------------------------- processing
def process(jid, src, ftype):
    d = os.path.join(JOBS_DIR, jid)
    try:
        with EXTRACT_SEM:
            pdf = src
            if ftype == "cdr":
                set_job(jid, status="working", progress=5, message="Converting CDR to PDF on the server...")
                pdf = convert_cdr(src, os.path.join(d, "converted.pdf"))
            set_job(jid, status="working", progress=10, message="Reading the file...")
            import pypdfium2 as pdfium
            try:
                n_pages = len(pdfium.PdfDocument(pdf))
            except Exception:
                raise UserError("This PDF could not be opened. It may be damaged or password protected.")
            items = []
            for p in range(n_pages):
                def prog(i, total, p=p):
                    pct = 10 + 85 * (p + (i / max(1, total))) / n_pages
                    set_job(jid, progress=int(pct), message=f"Cutting products on page {p + 1} of {n_pages}...")
                prog(0, 1)
                E.extract_page(pdf, p, items, prog)
            products, smalls = [], []
            os.makedirs(os.path.join(d, "items"), exist_ok=True)
            for it in items:
                lst = products if it["role"] == "product" else smalls
                prefix = "product" if it["role"] == "product" else "logo"
                iid = f"{prefix}{len(lst) + 1}"
                it["rgba"].save(os.path.join(d, "items", iid + ".png"))
                lst.append({"id": iid, "name": iid, "page": it["page"], "master_dpi": it["master_dpi"],
                            "kind": it["kind"] if it["role"] == "product" else "original",
                            "kind_reason": it["kind_reason"], "w": it["rgba"].width, "h": it["rgba"].height})
            meta = {"pdf": os.path.basename(pdf), "pages": n_pages, "products": products, "smalls": smalls}
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(meta, f)
            if not products:
                set_job(jid, status="done", progress=100, message="No products were found in this file.", meta=meta)
            else:
                set_job(jid, status="done", progress=100, message=f"Found {len(products)} products.", meta=meta)
    except UserError as e:
        set_job(jid, status="error", progress=100, message=str(e))
    except Exception:
        traceback.print_exc()
        set_job(jid, status="error", progress=100,
                message="Something went wrong while reading this file. Please try again, or send the file to the admin.")


# ---------------------------------------------------------------- routes
@app.get("/")
def index():
    html = open(os.path.join(app.static_folder, "index.html"), encoding="utf-8").read()
    return html.replace("{{VERSION}}", VERSION), 200, {"Content-Type": "text/html; charset=utf-8",
                                                        "Cache-Control": "no-store"}


@app.get("/api/version")
def version():
    return {"version": VERSION, "inkscape": shutil.which(INKSCAPE) is not None}


@app.get("/api/presets")
def presets():
    return {k: v["label"] for k, v in E.SIZE_PRESETS.items()}


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return {"error": "Please choose a file first."}, 400
    jid = uuid.uuid4().hex
    d = os.path.join(JOBS_DIR, jid)
    os.makedirs(d)
    orig_name = os.path.basename(f.filename).replace("/", "_").replace("\\", "_") or "upload"
    src = os.path.join(d, "original_" + re.sub(r"[^\w.\- ]+", "_", orig_name))
    f.save(src)
    ftype = E.detect_file_type(src)
    label = TYPE_NAMES.get(ftype, "Unknown")
    if ftype not in ("pdf", "cdr"):
        shutil.rmtree(d, ignore_errors=True)
        hint = {
            "psd": "This is a Photoshop file. Please upload the PDF or CDR product sheet instead.",
            "image": "This is a picture, not a design sheet. Please upload the PDF or CDR file.",
            "eps": "EPS files are not supported. Please ask the designer for a PDF.",
        }.get(ftype, "This file is not a PDF or CDR. Please upload a PDF or CorelDRAW (CDR) file.")
        return {"error": hint, "type": label}, 400
    with open(os.path.join(d, "upload.json"), "w") as fh:
        json.dump({"name": orig_name, "stored": os.path.basename(src), "type": ftype}, fh)
    set_job(jid, status="queued", progress=2, message="Waiting to start...", type=label, name=orig_name)
    threading.Thread(target=process, args=(jid, src, ftype), daemon=True).start()
    return {"job": jid, "type": label, "name": orig_name}


@app.get("/api/job/<jid>")
def job(jid):
    d = job_dir(jid)
    with LOCK:
        j = dict(JOBS.get(jid, {}))
    if not j:
        mp = os.path.join(d, "meta.json")
        if os.path.exists(mp):
            j = {"status": "done", "progress": 100, "meta": json.load(open(mp))}
        else:
            j = {"status": "error", "message": "This result is no longer available. Please upload again."}
    return jsonify(j)


def load_meta(d):
    return json.load(open(os.path.join(d, "meta.json")))


def find_item(meta, iid):
    for it in meta["products"] + meta["smalls"]:
        if it["id"] == iid:
            return it
    abort(404)


def render_item(d, meta, iid, preset, dpi, fmt):
    it = find_item(meta, iid)
    if preset not in E.SIZE_PRESETS:
        preset = "garment"
    master = Image.open(os.path.join(d, "items", iid + ".png")).convert("RGBA")
    img = E.make_output(master, it["master_dpi"], preset, dpi, fmt)
    return E.save_image(img, fmt, dpi)


def arg_dpi(v):
    try:
        v = int(v)
    except Exception:
        v = 300
    return v if v in (72, 150, 300) else 300


@app.get("/api/job/<jid>/img/<iid>")
def img(jid, iid):
    d = job_dir(jid)
    meta = load_meta(d)
    fmt = "jpg" if request.args.get("fmt") == "jpg" else "png"
    dpi = arg_dpi(request.args.get("dpi"))
    preset = request.args.get("size", "garment")
    data = render_item(d, meta, iid, preset, dpi, fmt)
    os.utime(d)
    resp = send_file(io.BytesIO(data), mimetype="image/jpeg" if fmt == "jpg" else "image/png",
                     as_attachment=request.args.get("dl") == "1", download_name=f"{iid}.{fmt}")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/job/<jid>/page/<int:pno>")
def page_img(jid, pno):
    d = job_dir(jid)
    meta = load_meta(d)
    if not 1 <= pno <= meta["pages"]:
        abort(404)
    fmt = "jpg" if request.args.get("fmt") == "jpg" else "png"
    dpi = arg_dpi(request.args.get("dpi"))
    if request.args.get("thumb") == "1":
        dpi = 40
    im = E.render_full_page(os.path.join(d, meta["pdf"]) if meta["pdf"] != "" else None, pno - 1, dpi)
    data = E.save_image(im, fmt, dpi)
    return send_file(io.BytesIO(data), mimetype="image/jpeg" if fmt == "jpg" else "image/png",
                     as_attachment=request.args.get("dl") == "1", download_name=f"page{pno}.{fmt}")


def pictures_cached(d, meta):
    pdir = os.path.join(d, "pictures")
    if not os.path.isdir(pdir):
        os.makedirs(pdir + "_tmp", exist_ok=True)
        for i, im in enumerate(E.stored_pictures(os.path.join(d, meta["pdf"]))):
            im.save(os.path.join(pdir + "_tmp", f"picture{i + 1}.png"))
        os.replace(pdir + "_tmp", pdir)
    return sorted(os.listdir(pdir), key=lambda n: int(re.sub(r"\D", "", n) or 0))


@app.get("/api/job/<jid>/pictures")
def pictures(jid):
    d = job_dir(jid)
    return {"pictures": [n[:-4] for n in pictures_cached(d, load_meta(d))]}


@app.get("/api/job/<jid>/picture/<name>")
def picture(jid, name):
    d = job_dir(jid)
    if not re.fullmatch(r"picture\d+", name):
        abort(404)
    fmt = "jpg" if request.args.get("fmt") == "jpg" else "png"
    dpi = arg_dpi(request.args.get("dpi"))
    im = Image.open(os.path.join(d, "pictures", name + ".png"))
    if fmt == "jpg":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[3])
        im = bg
    data = E.save_image(im, fmt, dpi)
    return send_file(io.BytesIO(data), mimetype="image/jpeg" if fmt == "jpg" else "image/png",
                     as_attachment=request.args.get("dl") == "1", download_name=f"{name}.{fmt}")


@app.post("/api/job/<jid>/zip")
def make_zip(jid):
    d = job_dir(jid)
    meta = load_meta(d)
    body = request.get_json(force=True, silent=True) or {}
    fmts = [f for f in body.get("formats", ["png"]) if f in ("png", "jpg")] or ["png"]
    dpi = arg_dpi(body.get("dpi"))
    sizes = body.get("sizes", {})
    inc = body.get("include", {})
    up = json.load(open(os.path.join(d, "upload.json")))
    folder = safe_stem(up["name"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for it in meta["products"]:
            for fmt in fmts:
                z.writestr(f"{folder}/{it['id']}.{fmt}", render_item(d, meta, it["id"], sizes.get(it["id"], it["kind"]), dpi, fmt))
        if inc.get("smalls"):
            for it in meta["smalls"]:
                for fmt in fmts:
                    z.writestr(f"{folder}/{it['id']}.{fmt}", render_item(d, meta, it["id"], sizes.get(it["id"], "original"), dpi, fmt))
        if inc.get("pictures"):
            for name in pictures_cached(d, meta):
                im = Image.open(os.path.join(d, "pictures", name))
                for fmt in fmts:
                    out = im
                    if fmt == "jpg":
                        out = Image.new("RGB", im.size, (255, 255, 255))
                        out.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[3])
                    z.writestr(f"{folder}/{name[:-4]}.{fmt}", E.save_image(out, fmt, dpi))
        if inc.get("pages"):
            for p in range(meta["pages"]):
                im = E.render_full_page(os.path.join(d, meta["pdf"]), p, dpi)
                for fmt in fmts:
                    z.writestr(f"{folder}/page{p + 1}.{fmt}", E.save_image(im, fmt, dpi))
        z.write(os.path.join(d, up["stored"]), f"{folder}/{up['name']}")
    buf.seek(0)
    os.utime(d)
    return send_file(buf, mimetype="application/zip", as_attachment=True, download_name=f"{folder}.zip")


@app.errorhandler(413)
def too_big(e):
    return {"error": f"This file is too big. The limit is {MAX_MB} MB."}, 413


@app.errorhandler(404)
def nf(e):
    if request.path.startswith("/api/"):
        return {"error": getattr(e, "description", None) or "Not found. The result may have expired; please upload again."}, 404
    return e


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), threaded=True)
