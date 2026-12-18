"""Verified section boundaries and candidate keys for the assignment export."""

from ledgerflow.ingestion.explore import SectionSpec


RESTAURANT_LAYOUT = {
    "Readme": (),
    "Summary": (
        SectionSpec(4, 13, "net sales by outlet", (("Outlet",),)),
        SectionSpec(16, 22, "net sales by channel", (("Channel",),)),
        SectionSpec(25, 36, "purchases by location", (("Bill to",),)),
        SectionSpec(39, 44, "open balances", (("Item",),)),
    ),
    "Outlets": (SectionSpec(1, keys=(("Outlet code",), ("Swiggy restaurant ID",), ("Zomato restaurant ID",), ("UPI MID",), ("Card MID",))),),
    "Daily sales": (SectionSpec(1, keys=(("Date", "Outlet code", "Channel"),)),),
    "Catering invoices": (SectionSpec(1, keys=(("Invoice no",),)),),
    "Aggregator payouts": (SectionSpec(1, keys=(("Settlement ID",), ("Aggregator", "Restaurant ID", "Period from", "Period to"), ("UTR",))),),
    "Vendors": (SectionSpec(1, keys=(("Vendor ID",), ("GSTIN",))),),
    "Purchase invoices": (SectionSpec(1, keys=(("Vendor invoice no",), ("Vendor ID", "Vendor invoice no"))),),
    "Vendor payables": (SectionSpec(3, keys=(("Vendor ID",),)),),
    "Petty cash": (SectionSpec(1, keys=(("Date", "Outlet", "Item", "Paid to", "Amount"),)),),
    "Cash-UPI variance": (SectionSpec(1, keys=(("Date", "Outlet", "Cashier"),)),),
    "Bank accounts": (SectionSpec(1, keys=(("Account",), ("Account no",))),),
    "Bank statement": (SectionSpec(1, keys=(("Ref no",), ("Txn date", "Ref no")), summary_label_columns=(3,)),),
}
