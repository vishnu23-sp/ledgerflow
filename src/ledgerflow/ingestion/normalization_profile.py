"""Column mappings for the approved restaurant export."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TableSpec:
    table: str
    sheet: str
    key: str
    fields: dict[str, str]
    required: frozenset[str]


TABLES = (
    TableSpec("dim_location", "Outlets", "location_id", {
        "outlet_code": "Outlet code", "location_name": "Outlet", "format": "Format",
        "seats": "Seats", "upi_merchant_id": "UPI MID", "card_merchant_id": "Card MID",
    }, frozenset({"outlet_code", "location_name"})),
    TableSpec("dim_vendor", "Vendors", "vendor_id", {
        "vendor_code": "Vendor ID", "vendor_name": "Vendor name", "category": "Category",
        "source_status": "Status", "gstin": "GSTIN", "credit_days": "Credit days",
        "onboarded_on": "Onboarded on",
    }, frozenset({"vendor_code", "vendor_name"})),
    TableSpec("dim_account", "Bank accounts", "account_id", {
        "account_label": "Account", "account_type": "Type", "institution": "Bank",
    }, frozenset({"account_label", "account_type"})),
    TableSpec("fact_daily_sale", "Daily sales", "sale_id", {
        "source_outlet_code": "Outlet code", "source_outlet_name": "Outlet", "sale_date": "Date",
        "channel": "Channel", "orders": "Orders", "gross_sales": "Gross sales", "discounts": "Discounts",
        "loyalty_redeemed": "Loyalty redeemed", "net_sales": "Net sales", "gst": "GST @5%",
        "total_billed": "Total billed", "cash": "Cash", "upi": "UPI", "card": "Card",
        "aggregator_or_credit": "Collected by aggregator / on credit", "aggregator_commission": "Aggregator commission",
        "commission_gst": "GST on commission", "penalties": "Penalties",
    }, frozenset({"sale_date", "channel", "orders", "gross_sales", "net_sales", "total_billed"})),
    TableSpec("fact_catering_invoice", "Catering invoices", "catering_invoice_id", {
        "source_location_label": "Billed by outlet", "invoice_no": "Invoice no", "invoice_date": "Invoice date",
        "event_date": "Event date", "due_date": "Due date", "received_on": "Received on", "pax": "Pax",
        "rate_per_plate": "Rate per plate", "credit_days": "Credit days", "gross": "Gross", "discount": "Discount",
        "net": "Net", "gst": "GST @5%", "invoice_total": "Invoice total", "amount_received": "Amount received",
        "reported_balance": "Balance", "source_status": "Status",
    }, frozenset({"invoice_no", "invoice_date", "invoice_total"})),
    TableSpec("fact_aggregator_payout", "Aggregator payouts", "payout_id", {
        "source_platform": "Aggregator", "source_restaurant_id": "Restaurant ID", "settlement_id": "Settlement ID",
        "period_start": "Period from", "period_end": "Period to", "reported_payout_date": "Payout date",
        "orders": "Orders", "net_order_value": "Net order value", "commission": "Commission",
        "commission_gst": "GST on commission (18%)", "penalties": "Penalties", "ads_promotions": "Ads / promotions",
        "tds": "TDS 194-O", "expected_payout": "Payout expected", "amount_received": "Amount received",
        "utr": "UTR", "reported_difference": "Difference", "source_status": "Status", "remarks": "Remarks",
    }, frozenset({"source_platform", "settlement_id", "period_start", "period_end", "expected_payout"})),
    TableSpec("fact_purchase_invoice", "Purchase invoices", "purchase_invoice_id", {
        "source_vendor_code": "Vendor ID", "source_vendor_name": "Vendor name (as on bill)", "source_gstin": "Vendor GSTIN",
        "source_bill_to": "Bill to", "vendor_invoice_no": "Vendor invoice no", "invoice_date": "Invoice date",
        "due_date": "Due date", "category": "Category", "description": "Description", "taxable_value": "Taxable value",
        "gst_rate": "GST rate", "cgst": "CGST", "sgst": "SGST", "igst": "IGST", "invoice_total": "Invoice total",
        "amount_paid": "Amount paid", "reported_balance_due": "Balance due", "payment_ref": "Payment ref",
        "source_status": "Payment status",
    }, frozenset({"vendor_invoice_no", "invoice_total"})),
    TableSpec("fact_petty_cash", "Petty cash", "petty_cash_id", {
        "source_location_label": "Outlet", "payment_date": "Date", "item": "Item", "payee": "Paid to", "amount": "Amount",
        "bill_available": "Bill available", "cashier_label": "Paid by (cashier)",
    }, frozenset({"payment_date", "amount"})),
    TableSpec("fact_cash_upi_variance", "Cash-UPI variance", "variance_id", {
        "source_location_label": "Outlet", "comparison_date": "Date", "cashier_label": "Cashier", "pos_cash": "Cash as per POS",
        "pos_upi": "UPI as per POS", "counted_cash": "Cash counted at closing", "app_upi": "UPI as per payment app report",
        "reported_cash_difference": "Cash difference", "reported_upi_difference": "UPI difference",
        "reported_net_difference": "Net difference", "remarks": "Cashier remarks",
    }, frozenset({"comparison_date"})),
    TableSpec("fact_bank_transaction", "Bank statement", "bank_transaction_id", {
        "transaction_date": "Txn date", "value_date": "Value date", "narration": "Narration", "bank_reference": "Ref no",
        "withdrawal": "Withdrawal (Dr)", "deposit": "Deposit (Cr)", "reported_balance": "Balance",
    }, frozenset({"transaction_date"})),
)

DATE_FIELDS = frozenset({
    "onboarded_on", "sale_date", "invoice_date", "event_date", "due_date", "received_on", "period_start", "period_end",
    "reported_payout_date", "payment_date", "comparison_date", "transaction_date", "value_date",
})
COUNT_FIELDS = frozenset({"seats", "credit_days", "orders", "pax"})
MONEY_FIELDS = frozenset({
    "gross_sales", "discounts", "loyalty_redeemed", "net_sales", "gst", "total_billed", "cash", "upi", "card",
    "aggregator_or_credit", "aggregator_commission", "commission_gst", "penalties", "rate_per_plate", "gross", "discount",
    "net", "invoice_total", "amount_received", "reported_balance", "net_order_value", "commission", "ads_promotions", "tds",
    "expected_payout", "reported_difference", "taxable_value", "cgst", "sgst", "igst", "amount_paid", "reported_balance_due",
    "amount", "pos_cash", "pos_upi", "counted_cash", "app_upi", "reported_cash_difference", "reported_upi_difference",
    "reported_net_difference", "withdrawal", "deposit",
})

NATURAL_KEYS = {
    "dim_location": ("outlet_code",), "dim_vendor": ("vendor_code",), "dim_account": ("account_label",),
    "dim_platform_outlet": ("platform", "restaurant_id"),
    "fact_daily_sale": ("location_id", "sale_date", "channel"), "fact_catering_invoice": ("invoice_no",),
    "fact_aggregator_payout": ("source_platform", "settlement_id"),
    "fact_purchase_invoice": ("vendor_id", "vendor_invoice_no"),
}
