"""Optional LLM extractor (Claude, vision + JSON-schema output). Used as a comparison baseline.

Needs Anthropic credentials: `ant auth login` (browser sign-in), or set ANTHROPIC_API_KEY.
Not part of the default pipeline; enable with `python scripts/evaluate.py --llm 50`.
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass

from PIL import Image

from invoiceguard.extraction.normalize import normalize_gstin, normalize_invoice_number, parse_amount, parse_date
from invoiceguard.schemas import Invoice, LineItem

MODEL = "claude-opus-5-5"
# USD per million tokens for claude-opus-5-5 (input, output), from the Anthropic price list cached 2026-11-03.
PRICE_PER_MTOK = (4.00, 20.00)

_TEXT_FIELDS = ["vendor_name", "vendor_gstin", "buyer_gstin", "invoice_number", "invoice_date", "taxable_value",
                "cgst", "sgst", "igst", "grand_total"]
_ITEM_FIELDS = ["description", "hsn_sac", "quantity", "unit_price", "amount"]

SCHEMA = {
    "type": "object",
    "properties": {
        **{f: {"type": "string"} for f in _TEXT_FIELDS},
        "line_items": {
            "type": "array",
            "items": {"type": "object", "properties": {f: {"type": "string"} for f in _ITEM_FIELDS},
                      "required": _ITEM_FIELDS, "additionalProperties": False},
        },
    },
    "required": _TEXT_FIELDS + ["line_items"],
    "additionalProperties": False,
}

PROMPT = """You are reading one Indian GST tax invoice (image attached). Extract the fields exactly as printed.

Rules:
- vendor = the supplier who issued the invoice; buyer = the customer billed.
- Report every value as printed, even if it looks wrong. Do not recompute totals or fix typos: this output is used to audit the invoice.
- Use an empty string for any field that is not printed (for example IGST on an intra-state invoice).
- invoice_date as YYYY-MM-DD. Indian invoices write dates day-first.
- Amounts as plain numbers without commas or currency, e.g. 12345.60.
- Copy GSTINs and the invoice number character for character."""


class LLMExtractionError(RuntimeError):
    pass


@dataclass
class LLMResult:
    invoice: Invoice
    input_tokens: int
    output_tokens: int
    seconds: float
    model: str

    @property
    def cost_usd(self) -> float:
        return self.input_tokens / 1e6 * PRICE_PER_MTOK[0] + self.output_tokens / 1e6 * PRICE_PER_MTOK[1]


def _image_block(image: Image.Image) -> dict:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=85)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def _to_invoice(data: dict) -> Invoice:
    g = lambda k: (data.get(k) or "").strip() or None  # noqa: E731
    items = [LineItem(description=(it.get("description") or None), hsn_sac=(it.get("hsn_sac") or None),
                      quantity=parse_amount(it.get("quantity")), unit_price=parse_amount(it.get("unit_price")),
                      amount=parse_amount(it.get("amount"))) for it in data.get("line_items", [])]
    return Invoice(vendor_name=g("vendor_name"), vendor_gstin=normalize_gstin(g("vendor_gstin"))[0],
                   buyer_gstin=normalize_gstin(g("buyer_gstin"))[0], invoice_number=normalize_invoice_number(g("invoice_number")),
                   invoice_date=parse_date(g("invoice_date")), taxable_value=parse_amount(g("taxable_value")),
                   cgst=parse_amount(g("cgst")), sgst=parse_amount(g("sgst")), igst=parse_amount(g("igst")),
                   grand_total=parse_amount(g("grand_total")), line_items=items)


class LLMExtractor:
    def __init__(self, model: str = MODEL, effort: str = "medium"):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()  # credentials from ANTHROPIC_API_KEY or an `ant auth login` profile
        self.model = model
        self.effort = effort

    def extract(self, image: Image.Image) -> LLMResult:
        a = self._anthropic
        t = time.perf_counter()
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # if the model declines, the API retries on a fallback model
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": [_image_block(image), {"type": "text", "text": PROMPT}]}],
            )
        except a.AuthenticationError as e:
            raise LLMExtractionError("No valid Anthropic credentials (run `ant auth login` or set ANTHROPIC_API_KEY)") from e
        except a.RateLimitError as e:
            raise LLMExtractionError("Rate limited after retries") from e
        except a.APIStatusError as e:
            raise LLMExtractionError(f"API error {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise LLMExtractionError("Network error reaching the Anthropic API") from e

        if response.stop_reason == "refusal":
            raise LLMExtractionError("Model declined the request")
        if response.stop_reason == "max_tokens":
            raise LLMExtractionError("Output was cut off at max_tokens")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise LLMExtractionError("No text block in the response")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMExtractionError("Response was not valid JSON") from e
        return LLMResult(invoice=_to_invoice(data), input_tokens=response.usage.input_tokens,
                         output_tokens=response.usage.output_tokens, seconds=time.perf_counter() - t,
                         model=response.model)
