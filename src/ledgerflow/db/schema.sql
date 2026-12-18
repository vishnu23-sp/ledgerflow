CREATE SCHEMA IF NOT EXISTS ledgerflow;

CREATE TABLE IF NOT EXISTS ledgerflow.raw_workbook (
    workbook_id UUID PRIMARY KEY DEFAULT uuid(),
    file_name VARCHAR NOT NULL CHECK (length(trim(file_name)) > 0),
    sha256 VARCHAR NOT NULL UNIQUE CHECK (regexp_full_match(sha256, '[0-9a-f]{64}')),
    currency_code VARCHAR NOT NULL CHECK (regexp_full_match(currency_code, '[A-Z]{3}')),
    reporting_date DATE,
    imported_at TIMESTAMPTZ NOT NULL DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS ledgerflow.raw_worksheet (
    workbook_id UUID NOT NULL REFERENCES ledgerflow.raw_workbook(workbook_id),
    sheet_name VARCHAR NOT NULL CHECK (length(trim(sheet_name)) > 0),
    sheet_position UINTEGER NOT NULL CHECK (sheet_position > 0),
    PRIMARY KEY (workbook_id, sheet_name),
    UNIQUE (workbook_id, sheet_position)
);

CREATE TABLE IF NOT EXISTS ledgerflow.raw_source_row (
    source_row_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    sheet_name VARCHAR NOT NULL,
    excel_row UINTEGER NOT NULL CHECK (excel_row > 0),
    row_role VARCHAR NOT NULL CHECK (row_role IN ('detail', 'header', 'control', 'metadata', 'blank', 'unclassified')),
    cells JSON NOT NULL,
    UNIQUE (workbook_id, sheet_name, excel_row),
    UNIQUE (workbook_id, source_row_id),
    FOREIGN KEY (workbook_id, sheet_name) REFERENCES ledgerflow.raw_worksheet(workbook_id, sheet_name)
);

CREATE TABLE IF NOT EXISTS ledgerflow.audit_data_issue (
    issue_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL REFERENCES ledgerflow.raw_workbook(workbook_id),
    source_row_id UUID,
    source_column UINTEGER CHECK (source_column > 0),
    issue_key VARCHAR NOT NULL CHECK (length(trim(issue_key)) > 0),
    issue_code VARCHAR NOT NULL CHECK (length(trim(issue_code)) > 0),
    classification VARCHAR NOT NULL,
    severity VARCHAR NOT NULL CHECK (severity IN ('info', 'low', 'medium', 'high')),
    status VARCHAR NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved', 'accepted_exception')),
    observed_at TIMESTAMPTZ NOT NULL DEFAULT current_timestamp,
    explanation VARCHAR NOT NULL,
    resolution_note VARCHAR,
    UNIQUE (workbook_id, issue_key),
    CHECK (source_column IS NULL OR source_row_id IS NOT NULL),
    CHECK (status = 'open' OR coalesce(length(trim(resolution_note)), 0) > 0),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.dim_location (
    location_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    outlet_code VARCHAR CHECK (length(trim(outlet_code)) > 0),
    location_name VARCHAR NOT NULL CHECK (length(trim(location_name)) > 0),
    location_type VARCHAR NOT NULL CHECK (location_type IN ('outlet', 'central_kitchen', 'staff_canteen', 'other')),
    format VARCHAR,
    seats INTEGER CHECK (seats >= 0),
    upi_merchant_id VARCHAR,
    card_merchant_id VARCHAR,
    UNIQUE (workbook_id, location_id),
    UNIQUE (workbook_id, outlet_code),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.dim_location_alias (
    workbook_id UUID NOT NULL,
    location_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    source_scope VARCHAR NOT NULL CHECK (length(trim(source_scope)) > 0),
    alias_key VARCHAR NOT NULL CHECK (length(trim(alias_key)) > 0),
    alias_label VARCHAR NOT NULL,
    review_note VARCHAR NOT NULL CHECK (length(trim(review_note)) > 0),
    PRIMARY KEY (workbook_id, source_scope, alias_key),
    FOREIGN KEY (workbook_id, location_id) REFERENCES ledgerflow.dim_location(workbook_id, location_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.dim_platform_outlet (
    platform_outlet_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    location_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    platform VARCHAR NOT NULL CHECK (length(trim(platform)) > 0),
    restaurant_id VARCHAR NOT NULL CHECK (length(trim(restaurant_id)) > 0),
    UNIQUE (workbook_id, platform_outlet_id),
    UNIQUE (workbook_id, platform, restaurant_id),
    FOREIGN KEY (workbook_id, location_id) REFERENCES ledgerflow.dim_location(workbook_id, location_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.dim_vendor (
    vendor_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    vendor_code VARCHAR NOT NULL CHECK (length(trim(vendor_code)) > 0),
    vendor_name VARCHAR NOT NULL CHECK (length(trim(vendor_name)) > 0),
    category VARCHAR,
    source_status VARCHAR,
    gstin VARCHAR,
    credit_days INTEGER CHECK (credit_days >= 0),
    onboarded_on DATE,
    UNIQUE (workbook_id, vendor_id),
    UNIQUE (workbook_id, vendor_code),
    UNIQUE (workbook_id, source_row_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.dim_account (
    account_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    account_label VARCHAR NOT NULL CHECK (length(trim(account_label)) > 0),
    account_type VARCHAR NOT NULL CHECK (length(trim(account_type)) > 0),
    institution VARCHAR,
    UNIQUE (workbook_id, account_id),
    UNIQUE (workbook_id, account_label),
    UNIQUE (workbook_id, source_row_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.fact_daily_sale (
    sale_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    location_id UUID,
    source_outlet_code VARCHAR,
    source_outlet_name VARCHAR,
    sale_date DATE NOT NULL,
    channel VARCHAR NOT NULL CHECK (length(trim(channel)) > 0),
    orders INTEGER NOT NULL CHECK (orders >= 0),
    gross_sales DECIMAL(20,4) NOT NULL,
    discounts DECIMAL(20,4),
    loyalty_redeemed DECIMAL(20,4),
    net_sales DECIMAL(20,4) NOT NULL,
    gst DECIMAL(20,4),
    total_billed DECIMAL(20,4) NOT NULL,
    cash DECIMAL(20,4),
    upi DECIMAL(20,4),
    card DECIMAL(20,4),
    aggregator_or_credit DECIMAL(20,4),
    aggregator_commission DECIMAL(20,4),
    commission_gst DECIMAL(20,4),
    penalties DECIMAL(20,4),
    UNIQUE (workbook_id, source_row_id),
    UNIQUE (workbook_id, location_id, sale_date, channel),
    FOREIGN KEY (workbook_id, location_id) REFERENCES ledgerflow.dim_location(workbook_id, location_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.fact_catering_invoice (
    catering_invoice_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    location_id UUID,
    source_location_label VARCHAR,
    invoice_no VARCHAR NOT NULL CHECK (length(trim(invoice_no)) > 0),
    invoice_date DATE NOT NULL,
    event_date DATE,
    due_date DATE,
    received_on DATE,
    pax INTEGER CHECK (pax >= 0),
    rate_per_plate DECIMAL(20,4),
    credit_days INTEGER CHECK (credit_days >= 0),
    gross DECIMAL(20,4),
    discount DECIMAL(20,4),
    net DECIMAL(20,4),
    gst DECIMAL(20,4),
    invoice_total DECIMAL(20,4) NOT NULL,
    amount_received DECIMAL(20,4),
    reported_balance DECIMAL(20,4),
    source_status VARCHAR,
    UNIQUE (workbook_id, source_row_id),
    UNIQUE (workbook_id, invoice_no),
    FOREIGN KEY (workbook_id, location_id) REFERENCES ledgerflow.dim_location(workbook_id, location_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.fact_aggregator_payout (
    payout_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    platform_outlet_id UUID,
    source_platform VARCHAR NOT NULL CHECK (length(trim(source_platform)) > 0),
    source_restaurant_id VARCHAR,
    settlement_id VARCHAR NOT NULL CHECK (length(trim(settlement_id)) > 0),
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    reported_payout_date DATE,
    orders INTEGER CHECK (orders >= 0),
    net_order_value DECIMAL(20,4),
    commission DECIMAL(20,4),
    commission_gst DECIMAL(20,4),
    penalties DECIMAL(20,4),
    ads_promotions DECIMAL(20,4),
    tds DECIMAL(20,4),
    expected_payout DECIMAL(20,4) NOT NULL,
    amount_received DECIMAL(20,4),
    utr VARCHAR,
    reported_difference DECIMAL(20,4),
    source_status VARCHAR,
    remarks VARCHAR,
    UNIQUE (workbook_id, payout_id),
    UNIQUE (workbook_id, source_row_id),
    UNIQUE (workbook_id, source_platform, settlement_id),
    CHECK (period_end >= period_start),
    FOREIGN KEY (workbook_id, platform_outlet_id) REFERENCES ledgerflow.dim_platform_outlet(workbook_id, platform_outlet_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.fact_purchase_invoice (
    purchase_invoice_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    vendor_id UUID,
    location_id UUID,
    source_vendor_code VARCHAR,
    source_vendor_name VARCHAR,
    source_gstin VARCHAR,
    source_bill_to VARCHAR,
    vendor_invoice_no VARCHAR NOT NULL CHECK (length(trim(vendor_invoice_no)) > 0),
    invoice_date DATE,
    due_date DATE,
    category VARCHAR,
    description VARCHAR,
    taxable_value DECIMAL(20,4),
    gst_rate DECIMAL(9,6) CHECK (gst_rate BETWEEN 0 AND 1),
    cgst DECIMAL(20,4),
    sgst DECIMAL(20,4),
    igst DECIMAL(20,4),
    invoice_total DECIMAL(20,4) NOT NULL,
    amount_paid DECIMAL(20,4),
    reported_balance_due DECIMAL(20,4),
    payment_ref VARCHAR,
    source_status VARCHAR,
    UNIQUE (workbook_id, purchase_invoice_id),
    UNIQUE (workbook_id, source_row_id),
    UNIQUE (workbook_id, vendor_id, vendor_invoice_no),
    FOREIGN KEY (workbook_id, vendor_id) REFERENCES ledgerflow.dim_vendor(workbook_id, vendor_id),
    FOREIGN KEY (workbook_id, location_id) REFERENCES ledgerflow.dim_location(workbook_id, location_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.fact_petty_cash (
    petty_cash_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    location_id UUID,
    source_location_label VARCHAR,
    payment_date DATE NOT NULL,
    item VARCHAR,
    payee VARCHAR,
    amount DECIMAL(20,4) NOT NULL,
    bill_available BOOLEAN,
    cashier_label VARCHAR,
    UNIQUE (workbook_id, source_row_id),
    FOREIGN KEY (workbook_id, location_id) REFERENCES ledgerflow.dim_location(workbook_id, location_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.fact_cash_upi_variance (
    variance_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    location_id UUID,
    source_location_label VARCHAR,
    comparison_date DATE NOT NULL,
    cashier_label VARCHAR,
    pos_cash DECIMAL(20,4),
    pos_upi DECIMAL(20,4),
    counted_cash DECIMAL(20,4),
    app_upi DECIMAL(20,4),
    reported_cash_difference DECIMAL(20,4),
    reported_upi_difference DECIMAL(20,4),
    reported_net_difference DECIMAL(20,4),
    remarks VARCHAR,
    UNIQUE (workbook_id, source_row_id),
    FOREIGN KEY (workbook_id, location_id) REFERENCES ledgerflow.dim_location(workbook_id, location_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.fact_bank_transaction (
    bank_transaction_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    account_id UUID NOT NULL,
    transaction_date DATE NOT NULL,
    value_date DATE,
    narration VARCHAR,
    bank_reference VARCHAR,
    withdrawal DECIMAL(20,4),
    deposit DECIMAL(20,4),
    reported_balance DECIMAL(20,4),
    UNIQUE (workbook_id, bank_transaction_id),
    UNIQUE (workbook_id, source_row_id),
    CHECK ((withdrawal > 0 AND withdrawal IS NOT NULL AND deposit IS NULL)
           OR (deposit > 0 AND deposit IS NOT NULL AND withdrawal IS NULL)),
    FOREIGN KEY (workbook_id, account_id) REFERENCES ledgerflow.dim_account(workbook_id, account_id),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.recon_bank_allocation (
    allocation_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    bank_transaction_id UUID NOT NULL,
    payout_id UUID,
    purchase_invoice_id UUID,
    allocated_amount DECIMAL(20,4) NOT NULL CHECK (allocated_amount > 0),
    match_method VARCHAR NOT NULL CHECK (length(trim(match_method)) > 0),
    verified_at TIMESTAMPTZ NOT NULL DEFAULT current_timestamp,
    CHECK ((payout_id IS NULL) <> (purchase_invoice_id IS NULL)),
    UNIQUE (workbook_id, bank_transaction_id, payout_id),
    UNIQUE (workbook_id, bank_transaction_id, purchase_invoice_id),
    FOREIGN KEY (workbook_id, bank_transaction_id) REFERENCES ledgerflow.fact_bank_transaction(workbook_id, bank_transaction_id),
    FOREIGN KEY (workbook_id, payout_id) REFERENCES ledgerflow.fact_aggregator_payout(workbook_id, payout_id),
    FOREIGN KEY (workbook_id, purchase_invoice_id) REFERENCES ledgerflow.fact_purchase_invoice(workbook_id, purchase_invoice_id)
);

CREATE TABLE IF NOT EXISTS ledgerflow.control_reported_metric (
    metric_id UUID PRIMARY KEY DEFAULT uuid(),
    workbook_id UUID NOT NULL,
    source_row_id UUID NOT NULL,
    source_column UINTEGER NOT NULL CHECK (source_column > 0),
    metric_name VARCHAR NOT NULL CHECK (length(trim(metric_name)) > 0),
    scope_label VARCHAR,
    period_start DATE,
    period_end DATE,
    as_of_date DATE,
    unit VARCHAR NOT NULL CHECK (unit IN ('currency', 'count')),
    reported_value DECIMAL(20,4) NOT NULL,
    UNIQUE (workbook_id, source_row_id, source_column),
    CHECK ((period_start IS NULL AND period_end IS NULL)
           OR (period_start IS NOT NULL AND period_end IS NOT NULL AND period_end >= period_start)),
    FOREIGN KEY (workbook_id, source_row_id) REFERENCES ledgerflow.raw_source_row(workbook_id, source_row_id)
);
