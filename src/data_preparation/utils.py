import email.utils
import re
from datetime import datetime, timezone

import dateparser


def as_text(value):
	"""Return value as a stripped string, or "" for None, NaN and other non-strings."""
	return value.strip() if isinstance(value, str) else ""


def parse_date(text):
	"""Parse an email date into a timezone-aware UTC datetime, or None.

	Dates without a zone (the "Sent:" lines of quoted replies and "Forwarded by ... on" markers)
	are read as UTC. On the Enron corpus that puts 10 of about 2,100 quoted originals after the
	reply that quotes them, against 245 for Houston time and 1,097 for the reply's own zone.
	"""
	if not text:
		return None
	cleaned = re.sub(r"=\d\d", " ", text)  # stray quoted-printable codes such as =09
	cleaned = re.sub(r"\s*\([A-Z]{2,}\)\s*$", "", cleaned.strip())
	cleaned = re.sub(r"\s+", " ", cleaned)
	if not cleaned:
		return None
	parsed = None
	# Only RFC 2822 headers ("Mon, 4 Dec 2000 09:00:00 -0800") go to the stdlib parser: it
	# silently drops AM/PM from the free-form dates in quoted blocks.
	if re.search(r"\d:\d\d(:\d\d)? [+-]\d{4}$", cleaned):
		try:
			parsed = email.utils.parsedate_to_datetime(cleaned)
		except (TypeError, ValueError):
			pass
	if parsed is None:
		parsed = dateparser.parse(cleaned, languages=["en"], settings={"DATE_ORDER": "MDY"})
	if not isinstance(parsed, datetime):
		return None
	if parsed.tzinfo is None:
		parsed = parsed.replace(tzinfo=timezone.utc)
	return parsed.astimezone(timezone.utc)


def strip_x500_dn(value):
	if not value:
		return ""
	cleaned = re.sub(r"\s*/O=[^/]+/", "", value)
	cleaned = re.sub(r"\s*</?O=ENRON[^>]*>", "", cleaned)
	cleaned = re.sub(r"\s*<[^>]*>", "", cleaned)
	return cleaned.strip()
