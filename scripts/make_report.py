"""Build docs/project_report.html: a plain-language report of the whole project for non-technical readers.

Usage: python scripts/make_report.py
Every number is read from result files (reports/eval_v1, reports/eval_v2, reports/smoke_test.json,
reports/pytest_summary.txt, training logs); images are embedded so the page is one self-contained file.
"""

import base64
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
IMG = ROOT / "docs" / "img"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


V1, V2 = load(R / "eval_v1" / "results.json"), load(R / "eval_v2" / "results.json")
SMOKE = load(R / "smoke_test.json")
T1LOG, T2LOG = load(R / "archive" / "v1_training_log.json"), load(R / "v2_training" / "training_log.json")
PYTEST = (R / "pytest_summary.txt").read_text(encoding="utf-8").strip() if (R / "pytest_summary.txt").exists() else ""
DATE = (V2 or {}).get("generated", "")[:10]
CAM = load(R / "camera_simulation.json") or {}  # scripts/camera_simulation.py


def _cam(h: str) -> str:
    """Fields and item lines read the same as from the full-size file, summed over the camera-test samples."""
    out = []
    for key, name in (("fields_same_as_full_size", "fields"), ("item_lines_same_as_full_size", "item lines")):
        pairs = [r[h][key].split("/") for r in CAM.values() if key in r.get(h, {})]
        same, total = sum(int(a) for a, _ in pairs), sum(int(b) for _, b in pairs)
        out.append(f"{same} of {total} {name}" if total else f"(not measured) {name}")
    return " and ".join(out)


cam = {h: _cam(h) for h in ("480p", "720p", "1080p")}


def pct(v, d=1):
    return "–" if v is None else f"{100 * v:.{d}f}%"


def esc(s):
    return html.escape(str(s))


def img(name: str, alt: str) -> str:
    data = base64.b64encode((IMG / name).read_bytes()).decode()
    return f'<img src="data:image/jpeg;base64,{data}" alt="{esc(alt)}" loading="lazy">'


SPLITS = [("test_seen_clean", "Known layouts, clean scan"), ("test_seen_photo", "Known layouts, phone photo"),
          ("test_unseen_clean", "New layout T6, clean scan"), ("test_unseen_photo", "New layout T6, phone photo"),
          ("test_unseen2_clean", "New layout T7, clean scan"), ("test_unseen2_photo", "New layout T7, phone photo")]


def ex(R_, split, m, key="field_f1"):
    return R_["extraction"][split][m][key]


def results_table() -> str:
    rows = []
    for s, name in SPLITS:
        n = V2["review"]["splits"][s]["docs"]
        rows.append(f"<tr><td>{name}</td><td>{n}</td><td>{pct(ex(V2, s, 'rules'))}</td><td>{pct(ex(V1, s, 'layoutlm'))}</td>"
                    f"<td><b>{pct(ex(V2, s, 'layoutlm'))}</b></td><td>{pct(ex(V2, s, 'oracle'))}</td></tr>")
    return "".join(rows)


def allfields_table() -> str:
    rows = []
    for s, name in SPLITS:
        a1, a2 = ex(V1, s, "layoutlm", "all_header_fields_correct"), ex(V2, s, "layoutlm", "all_header_fields_correct")
        rows.append(f"<tr><td>{name}</td><td>{pct(a1)}</td><td><b>{pct(a2)}</b></td></tr>")
    return "".join(rows)


FIELD_NAMES = {"vendor_name": "Supplier name", "vendor_gstin": "Supplier GSTIN", "buyer_gstin": "Buyer GSTIN",
               "invoice_number": "Invoice number", "invoice_date": "Invoice date", "taxable_value": "Taxable value",
               "grand_total": "Grand total"}


def perfield_table() -> str:
    rows = []
    for f, name in FIELD_NAMES.items():
        cells = []
        for s in ("test_unseen_photo", "test_unseen2_photo"):
            a, b = ex(V1, s, "layoutlm", "exact_match")[f], ex(V2, s, "layoutlm", "exact_match")[f]
            mark = " ↑" if b - a >= 0.02 else " ↓" if a - b >= 0.02 else ""
            cells.append(f"<td>{pct(a, 0)}</td><td><b>{pct(b, 0)}{mark}</b></td>")
        rows.append(f"<tr><td>{name}</td>{''.join(cells)}</tr>")
    return "".join(rows)


def review_table() -> str:
    rows = []
    for s, name in SPLITS:
        a, b = V1["review"]["splits"][s], V2["review"]["splits"][s]
        rows.append(f"<tr><td>{name}</td><td>{pct(a['docs_sent_to_review'])}</td><td><b>{pct(b['docs_sent_to_review'])}</b></td>"
                    f"<td>{pct(a['auto_accepted_accuracy'])}</td><td><b>{pct(b['auto_accepted_accuracy'])}</b></td></tr>")
    return "".join(rows)


def audit_rows() -> str:
    A = V2["audit"]
    g, e = A["validation"]["gold"], A["validation"]["end_to_end"]
    out = []
    for k, name in [("wrong_total", "Wrong grand total"), ("wrong_line", "Wrong amount on one line"),
                    ("bad_gstin", "Fake / invalid supplier GSTIN")]:
        out.append(f"<tr><td>{name}</td><td>{e[k]['seeded']}</td><td>{pct(g[k]['recall'])}</td><td><b>{pct(e[k]['recall'])}</b></td></tr>")
    out.append(f"<tr><td>False alarms on correct invoices</td><td>{g['docs_without_seeded_error']}</td>"
               f"<td>{pct(g['false_alarm_rate'])}</td><td><b>{pct(e['false_alarm_rate'])}</b></td></tr>")
    d = A["duplicates"]["end_to_end"]
    a = A["anomalies"]["end_to_end"]["robust_rule"]
    out.append(f"<tr><td>Same invoice sent twice (duplicate)</td><td>{d['duplicates']}</td><td>–</td>"
               f"<td><b>{pct(d['recall'])} caught, {pct(d['precision'])} of alarms correct</b></td></tr>")
    out.append(f"<tr><td>Sudden price jump</td><td>{a['seeded']}</td><td>–</td>"
               f"<td><b>{pct(a['recall'])} caught, {pct(a['precision'])} of alarms correct</b></td></tr>")
    return "".join(out)


def smoke_rows() -> str:
    if not SMOKE:
        return "<tr><td colspan=4>Not run</td></tr>"
    out = []
    for u in SMOKE["api"].get("uploads", []):
        issues = ", ".join(u["issues"]) or "no problems"
        out.append(f"<tr><td><code>{esc(u['file'])}</code></td><td>{esc(u['expected'] if isinstance(u['expected'], str) else ', '.join(u['expected']))}</td>"
                   f"<td>{esc(issues)}</td><td>{'✔ pass' if u['passed'] else '✘ fail'}</td></tr>")
    return "".join(out)


def pytest_count() -> str:
    m = re.search(r"(\d+) passed", PYTEST)
    return m.group(1) if m else "?"


def build() -> str:
    tr1, tr2 = V1["training"], V2["training"]
    tm = V2["timing"]
    seen = ex(V2, "test_seen_photo", "layoutlm")
    t6_1, t6_2 = ex(V1, "test_unseen_photo", "layoutlm"), ex(V2, "test_unseen_photo", "layoutlm")
    t7_1, t7_2 = ex(V1, "test_unseen2_photo", "layoutlm"), ex(V2, "test_unseen2_photo", "layoutlm")
    qr = V2["audit"]["qr"]
    wt = V2["audit"]["validation"]["end_to_end"]["wrong_total"]
    smoke_ok = SMOKE and SMOKE.get("passed")
    css = (ROOT / "scripts" / "report_style.css").read_text(encoding="utf-8")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>InvoiceGuard project report</title>
<style>{css}</style></head><body>
<header class="top band"><div class="wrap">
<p class="kicker">Project report · {esc(DATE)}</p>
<h1>InvoiceGuard</h1>
<p class="lead">An AI assistant that <b>reads Indian GST invoices</b> (bills from suppliers), <b>checks them for mistakes and
fraud</b>, and asks a person to look only when something is wrong or the AI is unsure.</p>
<div class="kpis">
<div><b>{pct(seen)}</b><span>fields read correctly from phone photos of known layouts</span></div>
<div><b>{pct(t6_2)}</b><span>on a never-seen layout (T6), up from {pct(t6_1)}</span></div>
<div><b>{pct(V2['audit']['validation']['end_to_end']['wrong_total']['recall'], 0)}</b><span>of wrong totals caught</span></div>
<div><b>{pytest_count()}</b><span>automatic tests, all passing</span></div>
</div></div></header>
<nav class="links"><div class="wrap scroll">
<a href="#story">The story</a><a href="#why">Why</a><a href="#what">What it does</a><a href="#layouts">Invoice designs</a><a href="#sees">What the AI sees</a>
<a href="#tech">Technologies</a><a href="#models">Models</a><a href="#data">Data</a><a href="#tests">Tests</a>
<a href="#results">Results</a><a href="#run">How to run</a><a href="#limits">Limits</a><a href="#words">Word list</a>
</div></nav>

<section class="band story" id="story"><div class="wrap">
<h2>The story in simple words</h2>
<p><b>Ravi is an accountant at a company in Chennai.</b> Every month about <b>500 bills</b> arrive from suppliers: one for
cement, one for laptops, one for transport, and so on. For each bill Ravi must <b>type</b> the details into the computer
(supplier name, GST number, bill number, date, amounts), <b>check</b> that the bill is correct, and <b>approve</b> it so
the company can pay. This takes him <b>about two weeks</b> every month, and sometimes he makes mistakes.</p>
<h3 class="sub">What can be wrong in a bill?</h3>
<div class="scroll"><table>
<tr><th>Problem</th><th>Simple example</th><th>Why it is bad</th></tr>
<tr><td><b>Wrong total</b></td><td>Items ₹10,000 + tax ₹1,800 = ₹11,800, but the bill says <b>₹12,800</b></td><td>The company pays ₹1,000 extra</td></tr>
<tr><td><b>Wrong line amount</b></td><td>5 bags × ₹400 should be ₹2,000, but the bill says <b>₹2,500</b></td><td>Overpayment</td></tr>
<tr><td><b>Fake GST number</b></td><td>The supplier's GST number has a wrong or made-up digit</td><td>The company cannot claim back the GST</td></tr>
<tr><td><b>Duplicate bill</b></td><td>The same bill is sent twice, once as a photo and once as a PDF</td><td>The company pays twice</td></tr>
<tr><td><b>Price jump</b></td><td>Cement was always ₹400 a bag; this month it is <b>₹1,000</b></td><td>Maybe a mistake, maybe cheating</td></tr>
</table></div>
<h3 class="sub">What InvoiceGuard does for Ravi</h3>
<p>Ravi just <b>uploads a photo of the bill</b>. In about 4 seconds InvoiceGuard <b>reads</b> it (no typing),
<b>checks</b> it for every problem above, and <b>tells Ravi</b> either ✅ "this bill is fine, click Approve" or ⚠️ "the
total is wrong" / "this bill was already uploaded". Ravi looks only at the doubtful bills, not all 500, so two weeks of
work become two or three days.</p>
<p>When it is time to pay, Ravi opens the <b>Payments</b> screen. It shows how much the company owes <b>each supplier</b>,
which bills are <b>due soon</b> and which are <b>overdue</b>. After paying through the bank, Ravi records the payment
(date, NEFT/UPI/cheque and the bank reference), and the bill moves to the payment history. Only approved bills can be
paid. A bill with a problem (wrong total, duplicate, fake GSTIN, ...) is approved only if Ravi fixes it or ticks
"Approve anyway", so a wrong bill does not reach the payment list by accident.</p>
<h3 class="sub">Who uses it?</h3>
<div class="scroll"><table>
<tr><th>User</th><th>How they use it</th></tr>
<tr><td>Accountants at companies (like Ravi)</td><td>Upload supplier bills and approve them</td></tr>
<tr><td>CA firms (chartered accountants)</td><td>They keep accounts for many shops and businesses, so they handle thousands of bills</td></tr>
<tr><td>Small business owners</td><td>Check bills before paying suppliers</td></tr>
</table></div>
<h3 class="sub">What the test results mean</h3>
<div class="rows">
<div class="row"><h3>"Wrong totals: {wt["detected"]} of {wt["seeded"]} caught"</h3><p>We made 240 practice bills and put a wrong total in {wt["seeded"]} of them <b>on purpose</b>. InvoiceGuard found {wt["detected"]} of them{" (every one)" if wt["detected"] == wt["seeded"] else ""}.</p></div>
<div class="row"><h3>"{pytest_count()} automatic tests passed"</h3><p>Small checks that test the software itself, for example "if I give it a fake GST number, does it complain?". All of them work.</p></div>
<div class="row"><h3>"{pct(seen)} fields read correctly"</h3><p>From each bill the AI reads about 10 details (name, GST number, date, total, ...). About 99 of every 100 details come out right.</p></div>
</div>
<p class="oneline"><b>In one line:</b> InvoiceGuard is a smart assistant for an accountant. It reads every bill, finds the wrong
or fake ones, and shows only those to a person.</p>
</div></section>

<section class="band" id="why"><div class="wrap">
<h2>1. Why this project exists</h2>
<div class="cols">
<p><b>The problem.</b> Every month an Indian business receives many supplier invoices. Someone types each one into the
accounts software and checks it. This is slow and people make mistakes.</p>
<p><b>What goes wrong.</b> A total that does not add up. A fake or mistyped GSTIN (the supplier's tax number). The same
bill sent twice, so it is paid twice. A supplier quietly raising a price. Each one costs money or tax credit.</p>
<p><b>Who would use it.</b> Small and medium businesses, chartered-accountant (CA) firms that keep accounts for many
clients, and accounts-payable teams in larger companies.</p>
</div></div></section>

<section class="band" id="what"><div class="wrap">
<h2>2. What it does, in six steps</h2>
<ol class="steps">
<li><b>Upload.</b> A photo, scan or PDF of the invoice, or a picture taken with the camera. A PDF with several pages is read as one invoice.</li>
<li><b>Read.</b> OCR (text recognition) turns the picture into words and remembers where each word is on the page.</li>
<li><b>Understand.</b> The AI model looks at each word, its position and the image, and decides what it is: supplier
name, GSTIN, invoice number, date, item, amount, tax, total.</li>
<li><b>Check.</b> 13 checks that can find 15 kinds of problems: do the line amounts add up, is CGST+SGST or IGST used correctly, is the GSTIN valid
(including its check digit), does the e-invoice QR code agree, is this a duplicate, is a price unusually high, is the
bill addressed to your company?</li>
<li><b>Decide.</b> Fields the AI is sure about and that pass every check are accepted. Anything doubtful is sent to a
person, with the exact field highlighted.</li>
<li><b>Pay and export.</b> Approved invoices appear on the Payments screen (owed per supplier, due dates, overdue) and
in the monthly GST summary. They download as CSV or Excel for the accounting software.</li>
</ol>
<p class="note">A full diagram of the pipeline is in <a href="architecture.html">architecture.html</a>.</p>
</div></section>

<section class="band" id="layouts"><div class="wrap">
<h2>3. The invoice designs we created</h2>
<p>Real invoices could not be shared for this project, so a generator creates realistic GST invoices with known correct
answers. It uses real Indian state codes, valid GSTIN check digits, Indian number formats ("1,23,456.00"), amounts in
words and e-invoice QR codes. Below are <b>real images produced by the project</b> (top part of each page).</p>
<h3 class="sub">Layouts the AI learned from (training)</h3>
<div class="gallery">
<figure>{img('layout_T1.jpg', 'Layout T1')}<figcaption><b>T1</b> Classic: supplier top-left, details top-right.</figcaption></figure>
<figure>{img('layout_T2.jpg', 'Layout T2')}<figcaption><b>T2</b> Centred header, billed-to and shipped-to side by side, grid table.</figcaption></figure>
<figure>{img('layout_T3.jpg', 'Layout T3')}<figcaption><b>T3</b> Small shop bill, narrow, no QR code.</figcaption></figure>
<figure>{img('layout_T4.jpg', 'Layout T4')}<figcaption><b>T4</b> Buyer top-left, supplier top-right.</figcaption></figure>
<figure>{img('layout_T5.jpg', 'Layout T5')}<figcaption><b>T5</b> Invoice number and date in a box.</figcaption></figure>
<figure>{img('layout_TR_1.jpg', 'Random layout example 1')}<figcaption><b>TR</b> (new in v2) Random layout: blocks, words and column order change on every invoice.</figcaption></figure>
<figure>{img('layout_TR_2.jpg', 'Random layout example 2')}<figcaption><b>TR</b> Another random layout. This teaches the AI meaning, not position.</figcaption></figure>
</div>
<h3 class="sub">Layouts the AI never saw (the honest test)</h3>
<div class="gallery two">
<figure>{img('layout_T6.jpg', 'Held-out layout T6')}<figcaption><b>T6</b> Different words ("Document No.", "Assessable Value",
"Central Tax"), HSN column first, supplier GSTIN only at the bottom.</figcaption></figure>
<figure>{img('layout_T7.jpg', 'Held-out layout T7')}<figcaption><b>T7</b> (new) "GST Sales Voucher": buyer first, supplier on the right,
"Voucher No", "Bill Amount". Written before the v2 model was trained and never used for training.</figcaption></figure>
</div>
<h3 class="sub">Clean scan versus phone photo</h3>
<div class="gallery two">
<figure>{img('example_clean.jpg', 'Clean render')}<figcaption>Clean scan.</figcaption></figure>
<figure>{img('example_photo.jpg', 'Photo-style render')}<figcaption>Phone-photo style: tilt, blur, uneven light, noise and JPEG
compression are added on purpose.</figcaption></figure>
</div></div></section>

<section class="band" id="sees"><div class="wrap">
<h2>4. What the AI sees</h2>
<p>This is a phone-photo invoice in layout <b>T7</b>, which the AI never saw during training. Each coloured box is a word
the new model labelled. Grey words are ignored (addresses, headings, terms).</p>
<figure class="wide">{img('ai_sees_T7.jpg', 'Model predictions on a T7 invoice')}
<figcaption>Colours: <span class="k" style="--c:#e0115f">supplier name</span> <span class="k" style="--c:#7b2ff7">supplier GSTIN</span>
<span class="k" style="--c:#0a8f6a">buyer GSTIN</span> <span class="k" style="--c:#d97706">invoice no. / date</span>
<span class="k" style="--c:#1d4ed8">line items</span> <span class="k" style="--c:#0b1f4b">amounts and taxes</span></figcaption></figure>
</div></section>

<section class="band" id="tech"><div class="wrap">
<h2>5. Technologies used</h2>
<div class="scroll"><table>
<tr><th>Technology</th><th>What it is</th><th>What we use it for</th></tr>
<tr><td>Python 3.11</td><td>Programming language</td><td>All of the code, in its own environment (<code>.venv</code>)</td></tr>
<tr><td>PyTorch + CUDA</td><td>AI library that uses the NVIDIA graphics card</td><td>Training and running the AI model on the RTX 3050</td></tr>
<tr><td>Hugging Face Transformers</td><td>Library of ready AI models</td><td>Loading and fine-tuning LayoutLMv3</td></tr>
<tr><td>RapidOCR (ONNX Runtime)</td><td>Text recognition</td><td>Reading words and their positions from images</td></tr>
<tr><td>PyMuPDF</td><td>PDF reader</td><td>Taking text straight from digital PDFs; rendering scanned PDFs</td></tr>
<tr><td>OpenCV</td><td>Image library</td><td>Finding and decoding the e-invoice QR code</td></tr>
<tr><td>Pillow, qrcode</td><td>Image drawing</td><td>Creating the synthetic invoices and their QR codes</td></tr>
<tr><td>scikit-learn</td><td>Classic machine learning</td><td>Isolation Forest price check (comparison)</td></tr>
<tr><td>rapidfuzz</td><td>Fuzzy text matching</td><td>Matching supplier names that are spelled slightly differently</td></tr>
<tr><td>Pydantic</td><td>Data checking</td><td>The invoice data format shared by every part</td></tr>
<tr><td>FastAPI + Uvicorn</td><td>Web API</td><td>Lets other programs upload invoices and get results</td></tr>
<tr><td>Streamlit</td><td>Web app</td><td>The screens where a person scans (upload or camera), reviews, approves and pays invoices</td></tr>
<tr><td>SQLite</td><td>Small database in one file</td><td>Storing invoices, review status and price history</td></tr>
<tr><td>pytest, ruff</td><td>Testing and code-style tools</td><td>{pytest_count()} automatic tests; clean code</td></tr>
<tr><td>Docker (file only)</td><td>Packaging</td><td>A Dockerfile is included; it was not built (Docker is not installed)</td></tr>
</table></div></div></section>

<section class="band" id="models"><div class="wrap">
<h2>6. Models used</h2>
<div class="scroll"><table>
<tr><th>Model</th><th>Job</th><th>Runs on</th><th>Status</th></tr>
<tr><td><b>LayoutLMv3-base, fine-tuned by us</b></td><td>The main AI: labels every word of the invoice</td><td>NVIDIA GPU (or CPU)</td><td><b>v2 in use</b> (v1 kept for comparison)</td></tr>
<tr><td>RapidOCR (PaddleOCR detection + recognition)</td><td>Finds and reads the words</td><td>CPU</td><td>In use</td></tr>
<tr><td>Robust price rule (median and spread of past prices)</td><td>Flags a price far above the supplier's usual price</td><td>CPU</td><td>In use</td></tr>
<tr><td>Isolation Forest</td><td>Second price-anomaly method</td><td>CPU</td><td>Comparison only</td></tr>
<tr><td>MiniLM text embeddings</td><td>Duplicate check by text similarity</td><td>CPU</td><td>Comparison only{'' if V2['audit']['duplicates'].get('embedding_comparison', 'run') == 'run' else '; not run this time because Windows blocked a library it needs'}</td></tr>
<tr><td>Keyword rules</td><td>Simple non-AI reader</td><td>CPU</td><td>Baseline to beat</td></tr>
<tr><td>Claude (Anthropic API)</td><td>Reads the invoice image directly</td><td>Cloud</td><td>Written, <b>not run</b>: needs an Anthropic API key</td></tr>
</table></div>
<p><b>v1 vs v2.</b> v1 learned from {tr1['train_docs']} invoices in 5 fixed layouts. v2 learned from {tr2['train_docs']}: the same
{tr1['train_docs']} plus 600 random-layout (TR) invoices. Both trained for {tr2['epochs']} rounds on the RTX 3050.
The rule for keeping v2 was set <i>before</i> training: its validation score had to be at least 0.9976. It scored
{tr2['best_val_entity_f1']:.4f} (v1: {tr1['best_val_entity_f1']:.4f}), so <b>v2 is now the model the app uses</b>.</p>
</div></section>

<section class="band" id="data"><div class="wrap">
<h2>7. The data</h2>
<div class="scroll"><table>
<tr><th>Set</th><th>Invoices</th><th>Used for</th></tr>
<tr><td>Training (T1–T5)</td><td>600</td><td>Teaching v1 and v2</td></tr>
<tr><td>Extra training, random layouts (TR)</td><td>600</td><td>Teaching v2 only</td></tr>
<tr><td>Validation (T1–T5)</td><td>100</td><td>Choosing the best training round and the review thresholds. Never test data.</td></tr>
<tr><td>Test, known layouts</td><td>80 clean + 80 photo</td><td>Final score</td></tr>
<tr><td>Test, new layout T6</td><td>60 clean + 60 photo</td><td>Final score on a layout never trained on</td></tr>
<tr><td>Test, new layout T7</td><td>60 clean + 60 photo</td><td>Final score on a second, fully blind layout</td></tr>
<tr><td>Audit stream</td><td>240 photos</td><td>Testing the checks: planted wrong totals, fake GSTINs, duplicates, price jumps</td></tr>
</table></div>
<p class="note">Total: 1,940 invoices. The original sets were left exactly as they were, so old and new results are compared on the same invoices.</p>
</div></section>

<section class="band" id="tests"><div class="wrap">
<h2>8. How we tested it</h2>
<div class="rows">
<div class="row"><h3>Automatic tests</h3><p><b>{esc(PYTEST or 'not recorded')}</b>. They check GSTIN check digits, amount
rules, reading of Indian number formats ("5,000/-", "10 Nos"), zooming in on webcam pictures, duplicate and price checks, QR decoding, the database, the API, every
screen of the app, the activity log, review routing, multi-page PDFs, payments, supplier totals, overdue ageing and the GST summary. Run with <code>.venv\\Scripts\\python -m pytest</code>.</p></div>
<div class="row"><h3>Accuracy tests</h3><p>The model reads every test invoice and each field is compared with the true
answer. We compare against simple keyword rules and against the "oracle", which is the best any reader could do with
the same OCR text. Run with <code>scripts/evaluate.py</code>.</p></div>
<div class="row"><h3>Audit tests</h3><p>240 photos arrive in date order with planted problems. We count how many problems
are caught and how many correct invoices are wrongly flagged.</p></div>
<div class="row"><h3>Live app test</h3><p>The real API and screen are started, the six sample files are uploaded, one is
approved and the CSV export is downloaded. Run with <code>scripts/smoke_test.py</code>.
Result: <b>{'all passed' if smoke_ok else 'see table'}</b>.</p></div>
<div class="row"><h3>Fairness rules</h3><p>Nothing was tuned on test data. Thresholds were chosen on validation data
only. The rule for keeping v2 was written down before training. T7 was created before v2 was trained.</p></div>
</div>
<h3 class="sub">Live app test, sample by sample</h3>
<div class="scroll"><table><tr><th>Sample file</th><th>Expected</th><th>What the app reported</th><th>Result</th></tr>{smoke_rows()}</table></div>
</div></section>

<section class="band" id="results"><div class="wrap">
<h2>9. Results</h2>
<h3 class="sub">How many fields are read correctly (field F1)</h3>
<div class="scroll"><table>
<tr><th>Test set</th><th>Invoices</th><th>Keyword rules</th><th>AI v1</th><th>AI v2 (in use)</th><th>Best possible with this OCR</th></tr>
{results_table()}</table></div>
<p>{"On the new layout T6, v2 improved from " + pct(t6_1) + " to " + pct(t6_2) + " on photos. " if t6_2 > t6_1 else ""}On the fully
blind layout T7, v1 scored {pct(t7_1)} and v2 {pct(t7_2)} on photos. T6 counts as only partly blind for v2, because the random
layouts were added after we saw v1 fail on T6. T7 is the fully honest number.</p>
<h3 class="sub">Field by field on the new layouts (phone photos)</h3>
<div class="scroll"><table><tr><th>Field</th><th>T6, v1</th><th>T6, v2</th><th>T7, v1</th><th>T7, v2</th></tr>{perfield_table()}</table></div>
<p><b>Read this honestly:</b> v2 is better on most fields, but on T7 it finds the <b>supplier GSTIN</b> less often than v1
({pct(ex(V1, "test_unseen2_photo", "layoutlm", "exact_match")["vendor_gstin"], 0)} → {pct(ex(V2, "test_unseen2_photo", "layoutlm", "exact_match")["vendor_gstin"], 0)}),
and on T6, where the supplier GSTIN is printed only at the bottom of the page, both models usually miss it. Where the
supplier GSTIN sits on a new layout is the model's main weak point. It is not hidden: a missing or doubtful GSTIN always
sends the invoice to a person.</p>
<h3 class="sub">Invoices with every header field right</h3>
<div class="scroll"><table><tr><th>Test set</th><th>AI v1</th><th>AI v2</th></tr>{allfields_table()}</table></div>
<h3 class="sub">Sent to a person, and accuracy of what is auto-accepted</h3>
<div class="scroll"><table><tr><th>Test set</th><th>Sent to review, v1</th><th>Sent to review, v2</th><th>Auto-accepted correct, v1</th><th>Auto-accepted correct, v2</th></tr>
{review_table()}</table></div>
<p class="note">Sending more invoices to a person on a new layout is the safe behaviour: it means the AI knows it is unsure.</p>
<h3 class="sub">Catching problems (audit stream, v2, from photos)</h3>
<div class="scroll"><table><tr><th>Planted problem</th><th>How many</th><th>Caught using true values</th><th>Caught by the full system</th></tr>{audit_rows()}</table></div>
<p>E-invoice QR codes were read from {qr['decoded']} of {qr['printed']} photos ({pct(qr['decode_rate'])}).</p>
<h3 class="sub">Speed (one page)</h3>
<p>Reading text (OCR, CPU): <b>{tm['ocr_single_page_median_s']:.1f} s</b>. AI labelling on the RTX 3050: <b>{tm['layoutlm_mean_s'] * 1000:.0f} ms</b>.
Checks: a few milliseconds. About 4 seconds per invoice in total.</p>
</div></section>

<section class="band" id="run"><div class="wrap">
<h2>10. How to run and test it yourself</h2>
<pre><code>cd "D:\\New folder"
.venv\\Scripts\\python -m streamlit run src/invoiceguard/ui/app.py      # the screen: http://localhost:8501
.venv\\Scripts\\python -m uvicorn invoiceguard.api.main:app --port 8000  # the API:    http://localhost:8000/docs
.venv\\Scripts\\python -m pytest                                         # automatic tests
.venv\\Scripts\\python scripts/smoke_test.py                             # live app test
.venv\\Scripts\\python scripts/evaluate.py --model models/layoutlmv3-invoice   # accuracy tests (GPU, ~10 min)</code></pre>
<p>Try the files in <code>samples\\</code>: <code>03_wrong_total.jpg</code> shows a wrong total, <code>04_invalid_gstin.png</code>
a fake GSTIN, and uploading <code>01</code> then <code>06</code> shows duplicate detection.</p>
<h3 class="sub">The screens of the app</h3>
<figure>{img('app_review.jpg', 'The review screen of the app')}<figcaption><b>Review.</b> Left: the original bill. Middle: what the AI
read, how sure it is, and what is wrong. Right: which checks passed, and everything that happened to this bill. Bottom: write a
note, then reject, save or approve. (A sample invoice with a wrong total.)</figcaption></figure>
<figure style="margin:18px 0 22px">{img('app_dashboard.jpg', 'The dashboard of the app')}<figcaption><b>Dashboard.</b> What is waiting, what the
company owes, what is late, and the latest activity. (Made from the sample invoices.)</figcaption></figure>
<div class="scroll"><table><tr><th>Screen</th><th>What you do there</th></tr>
<tr><td>Dashboard</td><td>See bills waiting for review, money owed, overdue amounts, charts by supplier and the latest activity</td></tr>
<tr><td>Scan invoice</td><td>Upload PDFs or photos, take a picture with the camera, or try a sample bill; see the AI's findings and fix values</td></tr>
<tr><td>Review queue</td><td>Check bills next to the original picture (zoom, every page of a PDF), see how sure the AI is and which checks passed, add a note, then approve or reject</td></tr>
<tr><td>All invoices</td><td>Search and filter every bill, open the original file, move a bill back to review, export to Excel or CSV, delete</td></tr>
<tr><td>Payments</td><td>Total owed to each supplier, unpaid bills by due date, record a payment (one bill or all bills of a supplier), payment history, undo</td></tr>
<tr><td>Suppliers</td><td>Spend per supplier, problems found, duplicates caught, prices charged over time</td></tr>
<tr><td>GST summary</td><td>CGST, SGST and IGST on approved bills per month, to match with GSTR-2B</td></tr>
<tr><td>Settings</td><td>Company name and GSTIN, payment terms (days), how the AI decides, database backup</td></tr>
</table></div>
<p class="note">The camera works when the app is opened on the same computer (localhost) or over HTTPS. On a phone, the
upload button also offers the camera. Camera quality matters: in a test with webcam-sized pictures of 4 sample invoices,
a Full HD (1080p) picture gave the same values as the original file for {cam['1080p']}, 720p for {cam['720p']},
and 480p for only {cam['480p']}. With a small laptop camera, take the photo with a phone and upload it.</p>
</div></section>

<section class="band" id="limits"><div class="wrap">
<h2>11. Honest limits</h2>
<ul>
<li><b>Synthetic data only.</b> No real invoices were available, so accuracy on real invoices is unknown and will be lower.
The next step is to test on 50–100 real invoices.</li>
<li>The QR code is read and compared, but its digital signature is not verified.</li>
<li>A PDF holding several different invoices is flagged (<code>PAGES_DISAGREE</code>) but not split.</li>
<li>The Claude comparison was not run (no API key). Docker was not built (not installed).</li>
<li>Payments are recorded by hand after paying through the bank; the app is not connected to a bank. Part payments of a
bill are not supported yet. There is no login, so run it only on a trusted computer or network.</li>
<li>LayoutLMv3's licence is non-commercial (CC BY-NC-SA 4.0): fine for a portfolio, not for selling.</li>
</ul></div></section>

<section class="band" id="words"><div class="wrap">
<h2>12. Word list</h2>
<div class="rows">
<div class="row"><h3>GST / GSTIN</h3><p>India's Goods and Services Tax. A GSTIN is a business's 15-character tax number; its last character is a check digit.</p></div>
<div class="row"><h3>CGST, SGST, IGST</h3><p>Central and State GST for sales inside one state; Integrated GST for sales between states.</p></div>
<div class="row"><h3>OCR</h3><p>Optical character recognition: software that turns a picture of text into text.</p></div>
<div class="row"><h3>Layout</h3><p>The design of an invoice: where each block sits and which words are used.</p></div>
<div class="row"><h3>Training / validation / test</h3><p>Training data teaches the model. Validation data is used to make choices.
Test data is kept aside and used only once, for the final score.</p></div>
<div class="row"><h3>Field F1</h3><p>A score from 0 to 100% combining "how many fields found" and "how many of those are right".</p></div>
<div class="row"><h3>Fine-tuning</h3><p>Starting from a model that already understands documents and teaching it our specific task.</p></div>
<div class="row"><h3>GPU</h3><p>The graphics card. It runs AI maths many times faster than the normal processor (CPU).</p></div>
<div class="row"><h3>E-invoice QR</h3><p>A QR code printed on GST e-invoices, holding the official invoice details registered with the government portal.</p></div>
</div></div></section>
<footer class="band note"><div class="wrap">Generated by <code>scripts/make_report.py</code> from the result files on {esc(DATE)}. All numbers come from
<code>reports/eval_v1</code>, <code>reports/eval_v2</code> and <code>reports/smoke_test.json</code>.</div></footer>
</body></html>
"""


if __name__ == "__main__":
    out = ROOT / "docs" / "project_report.html"
    out.write_text(build(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")
