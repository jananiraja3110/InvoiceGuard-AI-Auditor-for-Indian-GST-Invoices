LABELS = ["O", "VENDOR_NAME", "VENDOR_GSTIN", "BUYER_GSTIN", "INVOICE_NO", "INVOICE_DATE", "TAXABLE", "CGST", "SGST",
          "IGST", "TOTAL", "ITEM_DESC", "ITEM_HSN", "ITEM_QTY", "ITEM_RATE", "ITEM_AMOUNT"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

HEADER_FIELDS = {
    "VENDOR_NAME": "vendor_name", "VENDOR_GSTIN": "vendor_gstin", "BUYER_GSTIN": "buyer_gstin",
    "INVOICE_NO": "invoice_number", "INVOICE_DATE": "invoice_date", "TAXABLE": "taxable_value",
    "CGST": "cgst", "SGST": "sgst", "IGST": "igst", "TOTAL": "grand_total",
}
ITEM_FIELDS = {"ITEM_DESC": "description", "ITEM_HSN": "hsn_sac", "ITEM_QTY": "quantity", "ITEM_RATE": "unit_price",
               "ITEM_AMOUNT": "amount"}
