import hashlib
import quopri
import re

from . import parser
from . import cleaner
from . import utils

def decode_transfer_encoding(email_text):
	"""Decode a quoted-printable body as a whole, so that quoted messages are decoded as well.

	Some files are encoded without saying so, others say so but are not, so the text decides.
	"""
	headers, body = parser.split_headers_body(email_text)
	declared = parser.detect_encoding(headers) == "quoted-printable"
	soft_breaks = len(re.findall(r"=\n", body))
	if not (soft_breaks > 1 or declared and (soft_breaks or "=3D" in body or "=20\n" in body)):
		return email_text
	decoded = quopri.decodestring(body.encode("utf-8"))
	try:
		body = decoded.decode("utf-8")
	except UnicodeDecodeError:
		body = decoded.decode("cp1252", errors="replace")
	headers = re.sub(r"^(Content-Transfer-Encoding:).*$",
		r"\1 8bit",
		headers,
		flags=re.MULTILINE | re.IGNORECASE)
	return f"{headers}\n\n{body}"



def split_all_messages(email_text):
	"""Split a file into the main message and the blocks it quotes.

	Returns (main_text, blocks), where blocks is a list of (kind, text) in file order and kind is
	"forwarded" or "original". Each block is the message that the text above it replied to or
	forwarded, so the list runs from newest to oldest.
	"""
	forward_pattern = re.compile(r"-{2,}\s*Forwarded by\s+.*?-{2,}",
		re.DOTALL | re.MULTILINE | re.IGNORECASE)
	original_pattern = re.compile(r"-{2,}\s*Original Message\s*-{2,}", re.MULTILINE | re.IGNORECASE)

	forward_matches = list(forward_pattern.finditer(email_text))
	original_matches = list(original_pattern.finditer(email_text))
	all_markers = sorted([(m.start(), "forwarded")
		for m in forward_matches] + [(m.start(), "original") for m in original_matches])

	if not all_markers:
		return email_text.strip(), []

	main_text = email_text[:all_markers[0][0]]
	blocks = []
	for i, (start, kind) in enumerate(all_markers):
		end = all_markers[i + 1][0] if i + 1 < len(all_markers) else len(email_text)
		blocks.append((kind, email_text[start:end]))

	return main_text.strip(), blocks


def _clean_field(value):
	"""Tidy a header value from a quoted block, which can carry quoted-printable codes."""
	value = re.sub(r"=(09|20)", " ", value or "")
	return re.sub(r"\s+", " ", value).strip()


def _parse_block(kind, text):
	if kind == "forwarded":
		parsed = parser.parse_forwarded_block(text)
		sender = parsed.get("from")
	else:
		parsed = parser.parse_original_block(re.sub(r"\.{2,}", ".", text))
		sender = parsed.get("original_sender")
	body = cleaner.clean_body(parsed.get("body", ""))
	return {
		"type": kind,
		"parent_message_id": None,
		"date": utils.parse_date(parsed.get("date")),
		"from": _clean_field(sender),
		"to": _clean_field(parsed.get("to")),
		"cc": _clean_field(parsed.get("cc")),
		"X-From": None,
		"X-To": None,
		"X-cc": None,
		"subject": _clean_field(parsed.get("subject")),
		"body": body,
		"has_body": bool(body),
		"is_html": False,
	}


def extract_all_emails(email_text):
	"""Extract the main message and every quoted or forwarded message in one file.

	Quoted blocks get the ID "<main id>_<kind>_<n>", n counting from 1 down the file. Each message
	points at the one it replied to or forwarded through parent_message_id, so the oldest quoted
	block is the root of the chain.
	"""
	main_text, blocks = split_all_messages(decode_transfer_encoding(email_text))

	# --- Main email ---
	header_part, body = parser.split_headers_body(main_text)
	main_data = parser.parse_headers_main(header_part)
	if not main_data["message_id"]:
		digest = hashlib.sha1(email_text.encode("utf-8", errors="replace")).hexdigest()[:20]
		main_data["message_id"] = f"<{digest}@mail-threader.invalid>"
	is_html = bool(re.search(r"Content-Type:\s*text/html", header_part, re.IGNORECASE))
	main_data["body"] = cleaner.clean_body(body, is_html=is_html)
	main_data["type"] = "main"
	if parser.is_notes_mailbox(header_part):
		main_data["date"] = utils.fix_notes_clock(main_data["date"])
	main_data["parent_message_id"] = parser.parse_references(header_part)
	main_data["is_html"] = is_html
	main_data["has_body"] = bool(main_data.get("body"))

	# --- Quoted and forwarded emails, newest first ---
	main_id = main_data["message_id"]
	quoted = []
	for kind, text in blocks:
		block = _parse_block(kind, text)
		if block["from"] or block["to"] or block["subject"]:
			block["message_id"] = f"{main_id}_{kind}_{len(quoted) + 1}"
			block["main_id"] = main_id
			quoted.append(block)

	chain = [main_data] + quoted
	for message, replied_to in zip(chain, chain[1:]):
		message["parent_message_id"] = replied_to["message_id"]
	return chain
