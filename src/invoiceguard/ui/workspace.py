"""The review workspace: the document, its fields, the checks, the activity timeline and the action bar.

Review queue and Scan invoice use it to edit and approve; All invoices shows the same panels read-only.

The inputs are not inside an st.form, because the document card between them needs its own buttons (zoom, page, download)
and a form does not allow those. They use on_change="ignore" instead: typing does not rerun the page, and the values
arrive together with the next button click.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from invoiceguard import checks
from invoiceguard.extraction.normalize import normalize_gstin, parse_amount, parse_date
from invoiceguard.schemas import Invoice, LineItem
from invoiceguard.storage import changes
from invoiceguard.ui import look
from invoiceguard.ui.common import (
    AMOUNT_FIELDS,
    FIELD_LABELS,
    ISSUE_TITLES,
    ai_confidence,
    fmt_date,
    get_checker,
    inr,
    page_count,
    page_image,
    person_checked,
    store,
)

FIELD_ICONS = {
    "vendor_name": "storefront", "vendor_gstin": "badge", "buyer_gstin": "apartment", "invoice_number": "description",
    "invoice_date": "calendar_month", "taxable_value": "receipt", "cgst": "percent", "sgst": "percent", "igst": "percent",
    "grand_total": "payments",
}
EXTRACTORS = {"layoutlmv3": "LayoutLMv3", "rules": "basic rules"}
QR_TEXT = {"decoded": "E-invoice QR code read and compared (its signature is not verified)",
           "unreadable": "A QR code was found, but it is not an e-invoice QR code", "absent": "No e-invoice QR code on the page"}
ZOOMS = [100, 125, 150, 200, 250, 300]


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _issues(row: dict) -> list[dict]:
    return row["result"].get("issues") or []


def _errors(row: dict) -> int:
    return sum(i.get("severity") == "error" for i in _issues(row))


def _readable(message: str) -> str:
    """Messages from the checks name fields as in the code (vendor_gstin); show the words the user knows."""
    for field, label in FIELD_LABELS.items():
        if "_" in field:
            message = message.replace(field, label)
    return message.replace("vendor", "supplier").replace(" gstin", " GSTIN")


def verdict(row: dict) -> tuple[str, str]:
    """(tone, short text) for where this invoice stands."""
    errors, flagged = _errors(row), len(row["result"].get("review_fields") or [])
    if row["status"] == "approved":
        return "teal", "Approved"
    if row["status"] == "rejected":
        return "red", "Rejected"
    if errors:
        return "red", _plural(errors, "problem") + " found"
    if row["result"].get("needs_review"):
        return "amber", f"Check {_plural(flagged, 'field')}" if flagged else "Please check"
    return "teal", "Ready to approve"


# --- document -------------------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=24)
def _page_png(path: str, invoice_id: int, created_at: str, page: int, _data: bytes, _name: str):
    """One page as a picture, kept so that zooming and saving do not draw the PDF again."""
    return page_image(_data, _name, page)


def _step_zoom(key: str, step: int) -> None:
    i = ZOOMS.index(st.session_state.get(key, 100)) + step
    st.session_state[key] = ZOOMS[max(0, min(len(ZOOMS) - 1, i))]


@st.fragment
def _document(invoice_id: int, created_at: str, place: str) -> None:
    doc = store().get_document(invoice_id)
    if doc is None:
        st.html(look.head("Document"))
        st.info("The original file was not kept for this invoice (it was added before files were stored).",
                icon=":material/image_not_supported:")
        return
    name, data = doc
    uid = f"{place}_{invoice_id}"
    zoom = st.session_state.get(f"zoom_{uid}", 100)
    with st.container(horizontal=True, vertical_alignment="center", gap="xsmall", key=f"igdochead-{uid}"):
        st.html(look.head(Path(name).name))
        st.button("", icon=":material/zoom_out:", key=f"zoomout_{uid}", help="Zoom out", size="small", disabled=zoom == ZOOMS[0],
                  on_click=_step_zoom, args=(f"zoom_{uid}", -1))
        st.html(f'<span class="ig-zoom">{zoom}%</span>', width="content")
        st.button("", icon=":material/zoom_in:", key=f"zoomin_{uid}", help="Zoom in", size="small", disabled=zoom == ZOOMS[-1],
                  on_click=_step_zoom, args=(f"zoom_{uid}", 1))
        st.download_button("", data, file_name=Path(name).name, icon=":material/download:", key=f"dl_doc_{uid}", size="small",
                           help="Download the original file", on_click="ignore")
    pages, page = min(page_count(data, name), 10), 1  # the pipeline reads at most 10 pages
    if pages > 1:
        page = st.pagination(pages, key=f"page_{uid}")
        st.caption(f"Page {page} of {pages}. Totals are usually on the last page.")
    img = _page_png(store().path, invoice_id, created_at, page - 1, data, name)
    if img is None:
        st.warning("This file cannot be shown as a picture.", icon=":material/broken_image:")
        return
    if zoom > 100:
        st.html(f"<style>.st-key-igdoc-{uid} img{{width:{zoom}% !important;max-width:none !important}}"
                f".st-key-igdoc-{uid} [data-testid]{{max-width:none}}</style>")
    with st.container(key=f"igdoc-{uid}", height=640 if zoom > 100 else "content", border=False):
        st.image(img, width="stretch", alt=f"Page {page} of the uploaded invoice {name}")


def document_card(row: dict, place: str) -> None:
    with st.container(key=f"igcard-doc-{place}-{row['id']}", height="stretch"):
        _document(row["id"], row["created_at"], place)


# --- fields ---------------------------------------------------------------------------------------------------------------
def _shown(inv: Invoice, field: str) -> str:
    v = getattr(inv, field)
    if v is None:
        return ""
    return v.strftime("%d/%m/%Y") if field == "invoice_date" else str(v)


def _mark(row: dict, field: str) -> tuple[str, str, str]:
    """(tone, pill text, icon) for one field. A green tick only if nothing is wrong with it."""
    inv, res = row["invoice"], row["result"]
    sev = {i.get("severity") for i in _issues(row) if i.get("field") == field}
    flagged = field in (res.get("review_fields") or [])
    if getattr(inv, field) in (None, ""):
        return ("amber" if flagged else "grey"), "Not found", ("error" if flagged else "remove")
    if person_checked(row):
        text = "Checked"
    elif field in inv.confidence:
        text = f"{int(inv.confidence[field] * 100)}%"  # rounded down, so 99.6% never reads as 100%
    else:
        text = "No score"
    if "error" in sev:
        return "red", text, "warning"
    if flagged or sev:
        return "amber", text, "error"
    return "teal", text, "check_circle"


def _label_html(field: str) -> str:
    return f'<div class="ig-label">{look.icon(FIELD_ICONS[field])}{look.escape(FIELD_LABELS[field])}</div>'


def _mark_html(row: dict, field: str) -> str:
    tone, text, icon = _mark(row, field)
    return f'<div class="ig-mark {tone}">{look.pill(text, tone)}{look.icon(icon)}</div>'


def _fields_head(row: dict) -> str:
    found = sum(getattr(row["invoice"], f) not in (None, "") for f in FIELD_LABELS)
    return look.head("Extracted data", look.pill(f"{found} of {len(FIELD_LABELS)} fields"))


def fields_editor(row: dict) -> dict[str, str]:
    """One row per field: icon, label, value (editable), AI confidence and a mark. Returns the typed values."""
    inv_id, inv = row["id"], row["invoice"]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.html(_fields_head(row))
        order = st.selectbox("Order of the fields", ["Invoice order", "Lowest AI score"], key=f"order_{inv_id}",
                             label_visibility="collapsed", width=148)
    fields = list(FIELD_LABELS)
    if order != "Invoice order":
        fields.sort(key=lambda f: inv.confidence.get(f, 0.0 if getattr(inv, f) in (None, "") else 1.0))
    values = {}
    with st.container(gap="xsmall", key=f"igrows-{inv_id}"):
        for field in fields:
            tone = _mark(row, field)[0]
            with st.container(horizontal=True, vertical_alignment="center", gap="xsmall", key=f"igrow-{tone}-{inv_id}-{field}"):
                st.html(_label_html(field), width=138)
                values[field] = st.text_input(
                    FIELD_LABELS[field], value=_shown(inv, field), key=f"f_{inv_id}_{field}", label_visibility="collapsed",
                    on_change="ignore", placeholder="DD/MM/YYYY" if field == "invoice_date" else "Type a value")
                st.html(_mark_html(row, field), width="content")
    st.caption(":material/edit: Click a value to correct it.")
    return values


def fields_view(row: dict) -> None:
    rows = []
    for field in FIELD_LABELS:
        v = getattr(row["invoice"], field)
        text = fmt_date(v) if field == "invoice_date" else inr(v) if field in AMOUNT_FIELDS else (v or "-")
        rows.append(f'<div class="ig-row {_mark(row, field)[0]}">{_label_html(field)}<span class="ig-value">{look.escape(str(text))}</span>'
                    f"{_mark_html(row, field)}</div>")
    st.html(_fields_head(row) + "".join(rows))


ITEM_COLUMNS = ["description", "hsn_sac", "quantity", "unit_price", "amount"]


def items_card(row: dict, *, editable: bool) -> pd.DataFrame:
    inv_id, items = row["id"], row["invoice"].line_items
    text = st.column_config.TextColumn
    config = {"description": text("Description"), "hsn_sac": "HSN/SAC", "quantity": text("Qty", alignment="right"),
              "unit_price": text("Rate", alignment="right"), "amount": text("Amount", alignment="right")}
    df = pd.DataFrame([it.model_dump() for it in items], columns=ITEM_COLUMNS).astype("string")
    with st.container(key=f"igcard-items-{inv_id}"):
        st.html(look.head("Line items", look.pill(_plural(len(items), "item"))))
        if not editable:
            st.dataframe(df, width="stretch", hide_index=True, column_config=config, placeholder="-", key=f"items_view_{inv_id}",
                         alt="Line items of this invoice.")
            return df
        return st.data_editor(df, num_rows="dynamic", width="stretch", key=f"items_{inv_id}", hide_index=True, on_change="ignore",
                              column_config=config, alt="Line items of this invoice; click a cell to correct it.")


# --- problems, checks and timeline -----------------------------------------------------------------------------------------
def _issue_title(issue: dict) -> str:
    code = str(issue.get("code", "Problem"))
    return ISSUE_TITLES.get(code, code.replace("_", " ").capitalize())


def problems(row: dict) -> None:
    issues = sorted(_issues(row), key=lambda i: i.get("severity") != "error")
    errors, warnings = _errors(row), len(issues) - _errors(row)
    pills = ((look.pill(_plural(errors, "problem"), "red") if errors else "")
             + (look.pill(_plural(warnings, "warning"), "amber") if warnings else "")) or look.pill("None", "green")
    rows = [look.issue(_issue_title(i), _readable(str(i.get("message", ""))), error=i.get("severity") == "error") for i in issues]
    st.html(look.head("Problems found", pills) + "".join(rows))


def _check_counts(row: dict) -> tuple[list[checks.Check], dict[str, int]]:
    found = checks.summarize(row["invoice"], row["result"])
    return found, checks.counts(found)


def checks_card(row: dict) -> None:
    _, n = _check_counts(row)
    text = f"{n['passed']} of {n['ran']} checks passed, {n['warning']} warnings, {n['failed']} failed"
    with st.container(key=f"igcard-checks-{row['id']}"):
        st.html(look.head("Validation checks") + look.ring_with_legend(
            look.split_ring(n["passed"], n["warning"], n["failed"], f"{n['passed']}/{n['ran']}", "Passed", label=text),
            look.legend([("green", "Passed", n["passed"]), ("amber", "Warnings", n["warning"]), ("red", "Failed", n["failed"])]),
            f"{_plural(n['skipped'], 'check')} could not run (see Audit trail)." if n["skipped"] else ""))


def local_time(at: str) -> str:
    """A UTC time from the database as local time, for example 26 Dec 2026, 09:14."""
    t = datetime.fromisoformat(at)
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone().strftime("%d %b %Y, %H:%M")


def _found_text(d: dict) -> str:
    if d.get("errors"):
        return _plural(d["errors"], "problem") + " found"
    return _plural(d["warnings"], "warning") if d.get("warnings") else "No problems found"


def describe(event: dict) -> look.Event:
    """One entry of the activity log in plain words."""
    kind, d, when = event["kind"], event["detail"], local_time(event["at"])
    if kind == "checked":
        tone = "red" if d.get("errors") else "amber" if d.get("warnings") else "teal"
        return look.Event("warning" if d.get("errors") else "rule", "Checks finished", _found_text(d), when, tone)
    if kind == "corrected":
        parts = ["Line items changed" if f == "line_items" else f"{FIELD_LABELS.get(f, f)}: {a or 'empty'} \u2192 {b or 'empty'}"
                 for f, (a, b) in d.get("changes", {}).items()]
        return look.Event("edit", "Corrected by hand", "; ".join(parts) + (f". Checked again: {_found_text(d).lower()}" if "errors" in d else ""),
                          when)
    if kind == "confirmed":
        return look.Event("done_all", "Values confirmed", "Saved by hand, nothing changed", when)
    if kind == "paid":
        detail = ", ".join(x for x in (d.get("mode"), d.get("reference") and f"ref {d['reference']}",
                                       d.get("paid_on") and f"on {fmt_date(d['paid_on'])}") if x)
        return look.Event("payments", "Paid", detail, when)
    if kind == "reopened":
        return look.Event("undo", "Moved back to review", "The payment record was cleared" if d.get("payment_cleared") else "", when, "grey")
    if kind == "due_date":
        return look.Event("event", "Due date changed", fmt_date(d.get("due_date")) if d.get("due_date") else "removed", when)
    if kind == "note":
        return look.Event("sticky_note_2", "Note", str(d.get("text", "")), when, "grey")
    return {"approved": look.Event("check_circle", "Approved", "", when), "rejected": look.Event("cancel", "Rejected", "", when, "red"),
            "unpaid": look.Event("undo", "Payment removed", "", when, "grey")}.get(
        kind, look.Event("info", kind.replace("_", " ").capitalize(), "", when, "grey"))


def history(row: dict, events: list[dict]) -> list[look.Event]:
    """Everything known about one invoice, oldest first. Times that were never recorded are not made up."""
    res, t = row["result"], row["result"].get("timings") or {}
    how = EXTRACTORS.get(res.get("extractor"), res.get("extractor") or "unknown reader")
    detail = how + (f", {t['total_s']:.1f} seconds" if t.get("total_s") else "")
    out = [look.Event("upload_file", "Invoice added", row["file_name"], local_time(row["created_at"])),
           look.Event("document_scanner", "Read by the AI" if res.get("extractor") == "layoutlmv3" else "Read", detail)]
    if not any(e["kind"] == "checked" for e in events):
        out.append(look.Event("history_toggle_off", "Older steps were not recorded", "This invoice is older than the activity log.", tone="grey"))
    return out + [describe(e) for e in events]


def timeline_card(row: dict, last: int = 5) -> None:
    events = history(row, store().events(row["id"]))
    with st.container(key=f"igcard-time-{row['id']}", height="stretch"):
        st.html(look.head("Activity timeline") + look.timeline(events[-last:])
                + ('<div class="ig-foot">Earlier steps are in the Audit trail tab.</div>' if len(events) > last else ""))


def audit_trail(row: dict) -> None:
    left, right = st.columns(2)
    icons = {checks.PASSED: ("check_circle", "teal"), checks.WARNING: ("error", "amber"), checks.FAILED: ("warning", "red"),
             checks.SKIPPED: ("remove", "grey")}
    words = {checks.PASSED: "Passed", checks.WARNING: "Warning", checks.FAILED: "Failed", checks.SKIPPED: "Did not run"}
    found, n = _check_counts(row)
    res = row["result"]
    with left.container(key=f"igcard-trail-{row['id']}", height="stretch"):
        st.html(look.head("Everything that happened") + look.timeline(history(row, store().events(row["id"]))))
        st.caption(f"{QR_TEXT.get(res.get('qr_status'), 'QR code not checked')}. {_plural(res.get('page_count') or 1, 'page')} read.")
    with right.container(key=f"igcard-allchecks-{row['id']}", height="stretch"):
        rows = "".join(
            f'<div class="ig-check {icons[c.status][1]}">{look.icon(icons[c.status][0])}<div><b>{look.escape(c.name)}</b>'
            + (f'<span class="ig-note">{look.escape(_readable(c.detail))}</span>' if c.detail else "")
            + f"</div>{look.pill(words[c.status], icons[c.status][1])}</div>" for c in found)
        st.html(look.head("All checks", look.pill(f"{n['passed']} of {n['ran']} passed", "red" if n["failed"] else "teal")) + rows)


# --- saving ---------------------------------------------------------------------------------------------------------------
def _read_form(row: dict, values: dict[str, str], edited: pd.DataFrame) -> tuple[Invoice | None, list[str]]:
    """The typed values as an Invoice, or the names of the values that could not be understood."""
    rows = edited.fillna("").to_dict("records")
    unreadable = [FIELD_LABELS[f] for f in AMOUNT_FIELDS if values[f].strip() and parse_amount(values[f]) is None]
    if values["invoice_date"].strip() and parse_date(values["invoice_date"]) is None:
        unreadable.append("Invoice date")
    if any(str(r.get(c) or "").strip() and parse_amount(r.get(c)) is None
           for r in rows for c in ("quantity", "unit_price", "amount")):
        unreadable.append("a number in the line items")
    if unreadable:
        return None, unreadable
    return Invoice(
        vendor_name=values["vendor_name"].strip() or None,
        vendor_gstin=normalize_gstin(values["vendor_gstin"])[0], buyer_gstin=normalize_gstin(values["buyer_gstin"])[0],
        invoice_number=values["invoice_number"].strip() or None, invoice_date=parse_date(values["invoice_date"]),
        taxable_value=parse_amount(values["taxable_value"]), cgst=parse_amount(values["cgst"]),
        sgst=parse_amount(values["sgst"]), igst=parse_amount(values["igst"]), grand_total=parse_amount(values["grand_total"]),
        line_items=[LineItem(description=r.get("description") or None, hsn_sac=r.get("hsn_sac") or None,
                             quantity=parse_amount(r.get("quantity")), unit_price=parse_amount(r.get("unit_price")),
                             amount=parse_amount(r.get("amount")))
                    for r in rows if any(r.values())],
        confidence=row["invoice"].confidence,
    ), []


def _action_bar(row: dict, values: dict[str, str], edited: pd.DataFrame, override: bool) -> None:
    inv_id, conf = row["id"], ai_confidence(row)
    tone, text = verdict(row)
    note_key = f"note_{inv_id}"
    if st.session_state.pop(f"note_saved_{inv_id}", False):
        st.session_state[note_key] = ""  # it is in the timeline now; without this the next click would store it twice
    with st.container(key=f"igbar-{inv_id}"):
        message = st.container()
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            checked = person_checked(row)
            if checked:
                about, centre, title = "The values were saved by hand", "\u2713", "Checked by a person"
            elif conf is not None:
                scores = {f: row["invoice"].confidence[f] for f in FIELD_LABELS if f in row["invoice"].confidence}
                low = min(scores, key=scores.get)
                about, centre = f"Lowest: {FIELD_LABELS[low]} {int(scores[low] * 100)}%", f"{conf:.1%}"
                title = "Average AI confidence"
            else:
                about = "The AI found no values here" if row["result"].get("extractor") == "layoutlmv3" else "This reader gives no scores"
                centre, title = "-", "AI confidence"
            if first := next((i for i in _issues(row) if i.get("severity") == "error"), None):
                about = _issue_title(first)  # visible here even when the list of problems is further down the page
            ring = look.ring(1.0 if checked else conf, centre, label=f"{title}: {centre}", size=74)
            st.html(f'<div class="ig-score">{ring}<div><span>{look.escape(title)}</span><b class="{tone}">{look.escape(text)}</b>'
                    f"<span>{look.escape(about)}</span></div></div>", width="content")
            st.text_input("Review note", key=note_key, placeholder="Add an internal note (optional)", max_chars=300, on_change="ignore",
                          help="Saved in the activity timeline of this invoice when you press one of the buttons.")
            with st.container(horizontal=True, vertical_alignment="center", gap="small", width="content", key=f"igactions-{inv_id}"):
                reject = st.button("Reject", icon=":material/close:", key=f"reject_{inv_id}")
                save = st.button("Save corrections", icon=":material/save:", key=f"save_{inv_id}")
                approve = st.button("Save and approve", type="primary", icon=":material/check_circle:", key=f"approve_{inv_id}", size="large")
    if left_over := st.session_state.pop(f"review_note_{inv_id}", None):
        message.warning(left_over, icon=":material/priority_high:")
    if not (approve or save or reject):
        return
    new, unreadable = _read_form(row, values, edited)
    if new is None:
        message.error("Not saved. These values could not be understood: " + ", ".join(unreadable)
                      + ". Use numbers like 1,18,000.50 and dates like 10/07/2026.", icon=":material/error:")
        return
    if approve and new.grand_total is None:
        message.error("Not approved. Enter the grand total first: it is the amount to pay.", icon=":material/error:")
        return
    store().add_note(inv_id, st.session_state.get(note_key) or "")
    st.session_state[f"note_saved_{inv_id}"] = True
    changed = bool(changes(row["invoice"], new))
    if reject:
        if changed:
            get_checker().save_corrections(inv_id, new, "rejected")
        else:  # rejecting alone does not confirm the values, so they keep their AI scores
            store().set_status(inv_id, "rejected")
        st.toast(f"Invoice #{inv_id} rejected", icon=":material/close:")
        st.rerun()
    if approve and not override:
        # Every check runs again on the values in the form. Approve only if no problem is left, or if the reviewer has
        # ticked "Approve anyway". Typed values are kept; values nobody touched stay "read by the AI", with their scores.
        result = get_checker().save_corrections(inv_id, new, confirmed=changed)
        if errors := [i for i in result["issues"] if i["severity"] == "error"]:
            st.session_state[f"review_note_{inv_id}"] = (
                f"{'Saved but not approved' if changed else 'Not approved'}: {_plural(len(errors), 'problem')} left (see Problems "
                "found). Fix the values, or tick \"Approve anyway\" if you have checked that the problem is not real.")
            st.rerun()
    get_checker().save_corrections(inv_id, new, "approved" if approve else None)
    st.toast(f"Invoice #{inv_id} {'approved' if approve else 'saved'}", icon=":material/check:" if approve else ":material/save:")
    st.rerun()


# --- the whole screen -----------------------------------------------------------------------------------------------------
def workspace(row: dict, *, editable: bool = True) -> None:
    """The three panels, the line items and (when editable) the action bar. All tabs are always drawn, so changing the
    tab never loses what was typed."""
    inv_id = row["id"]
    data_tab, source_tab, trail_tab = st.tabs(["Extracted data", "Source document", "Audit trail"], key=f"igtabs-{inv_id}")
    values, override = {}, False
    with data_tab:
        left, middle, right = st.columns([1.02, 1.12, 0.72])
        with left:
            document_card(row, "side")
        with middle.container(key=f"igcard-fields-{inv_id}", height="stretch"):
            if editable:
                values = fields_editor(row)
            else:
                fields_view(row)
            problems(row)
            if editable and _errors(row):
                override = st.checkbox("Approve anyway: I have checked the problems listed above", key=f"override_{inv_id}",
                                       help="Only approved invoices can be paid. Tick this only if the problem is not real.",
                                       on_change="ignore")
        with right:
            checks_card(row)
            timeline_card(row)
        edited = items_card(row, editable=editable)
    with source_tab:
        document_card(row, "full")
    with trail_tab:
        audit_trail(row)
    if editable:
        _action_bar(row, values, edited, override)
