from datetime import datetime, timezone

from data_preparation.utils import as_text, fix_notes_clock, parse_date, strip_x500_dn


def utc(*args):
	return datetime(*args, tzinfo=timezone.utc)


def test_parse_date_none():
	assert parse_date(None) is None
	assert parse_date("") is None


def test_parse_date_rfc_2822_header_is_converted_to_utc():
	assert parse_date("Mon, 4 Dec 2001 14:22:00 -0800 (PST)") == utc(2001, 12, 4, 22, 22)


def test_parse_date_without_zone_is_houston_time():
	assert parse_date("4 Dec 2001 14:22:00") == utc(2001, 12, 4, 20, 22)
	assert parse_date("4 Jul 2001 14:22:00") == utc(2001, 7, 4, 19, 22)


def test_fix_notes_clock():
	assert fix_notes_clock(utc(2001, 1, 9, 11, 25)) == utc(2001, 1, 9, 17, 25)
	assert fix_notes_clock(utc(2001, 7, 9, 11, 25)) == utc(2001, 7, 9, 16, 25)
	assert fix_notes_clock(None) is None


def test_parse_date_keeps_pm_in_quoted_sent_lines():
	assert parse_date("Friday, December 01, 2000 3:00 PM") == utc(2000, 12, 1, 21, 0)
	assert parse_date("Tuesday, 28 November 2000 2:54 PM") == utc(2000, 11, 28, 20, 54)


def test_parse_date_reads_numeric_dates_month_first():
	assert parse_date("01/09/2001 11:25 AM") == utc(2001, 1, 9, 17, 25)


def test_parse_date_ignores_quoted_printable_codes():
	assert parse_date("=09Friday, December 01, 2000 3:00 PM") == utc(2000, 12, 1, 21, 0)


def test_parse_date_unparseable():
	assert parse_date("garbage") is None


def test_as_text():
	assert as_text("  hi ") == "hi"
	assert as_text(None) == ""
	assert as_text(float("nan")) == ""


def test_strip_x500_dn_typical():
	result = strip_x500_dn("John Doe /O=ENRON/")
	assert result == "John Doe"


def test_strip_x500_dn_html_tag():
	result = strip_x500_dn("John Doe <O=ENRON>")
	assert result == "John Doe"


def test_strip_x500_dn_full_email_tag():
	result = strip_x500_dn("John Doe <john@enron.com>")
	assert result == "John Doe"


def test_strip_x500_dn_none():
	assert strip_x500_dn(None) == ""


def test_strip_x500_dn_clean_already():
	result = strip_x500_dn("john.doe@enron.com")
	assert result == "john.doe@enron.com"


def test_strip_x500_dn_mixed():
	result = strip_x500_dn("/O=ENRON/ John Doe /O=ENRON/")
	assert result == "John Doe"


def test_strip_x500_dn_no_whitespace_before():
	result = strip_x500_dn("/O=ENRON/jdoe@enron.com")
	assert result == "jdoe@enron.com"
