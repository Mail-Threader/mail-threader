import re
import email
import email.utils
import email.header

from . import utils

FIELD_NAMES = ("From", "To", "Cc", "Subject", "Date", "Sent")
FIELD_LINE = re.compile(r"^[ \t]*(" + "|".join(FIELD_NAMES) + r"):", re.IGNORECASE)
NOTES_NAME = re.compile(r"[\w.' -]{2,30}(?:/[\w&]+)+(?:@\w+)?[ \t]*(?:,|$)")
FORWARD_MARKER = re.compile(r"\s*-{2,}\s*Forwarded by\s+(.*?)\s*-{2,}", re.DOTALL | re.IGNORECASE)
NOTES_DATE = re.compile(r"\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?",
	re.IGNORECASE)


def split_headers_body(email_text):
	lines = email_text.splitlines()
	headers = []
	body_lines = []
	found_split = False
	for line in lines:
		if not found_split:
			if re.match(r"^\s*$", line):
				found_split = True
				continue
			headers.append(line)
		else:
			body_lines.append(line)
	return "\n".join(headers), "\n".join(body_lines)


def parse_addresses(raw):
	if not raw:
		return ""
	# "Doe, Jane [mailto:jane@x.com]", as Outlook writes it in quoted messages
	mailto = re.findall(r"mailto:([^\s\[\]<>;,]+@[^\s\[\]<>;,]+)", raw, re.IGNORECASE)
	if mailto and ";" not in raw:
		return "; ".join(dict.fromkeys(mailto))
	parsed = email.utils.getaddresses([raw])
	addrs = [addr[1].strip("'") for addr in parsed if addr[1] and "@" in addr[1]]
	return "; ".join(addrs) if addrs else raw.strip()


def decode_mime_header(value):
	if not value:
		return ""
	try:
		decoded_parts = email.header.decode_header(value)
		result = []
		for part, charset in decoded_parts:
			if isinstance(part, bytes):
				try:
					result.append(part.decode(charset or "utf-8", errors="replace"))
				except (LookupError, UnicodeDecodeError):
					result.append(part.decode("utf-8", errors="replace"))
			else:
				result.append(part)
		return re.sub(r"[\x00-\x1f]+", " ", " ".join(result)).strip()
	except Exception:
		return value


def detect_encoding(header_text):
	m = re.search(
		r"^Content-Transfer-Encoding:\s*(\S+)",
		header_text,
		re.MULTILINE | re.IGNORECASE,
	)
	return m.group(1).strip().lower() if m else ""


def is_notes_mailbox(header_text):
	return bool(re.search(r"^X-FileName:.*\.nsf\s*$", header_text, re.MULTILINE | re.IGNORECASE))


def parse_references(header_text):
	"""Return the Message-ID this message replies to: In-Reply-To, else the last References entry.

	The ID keeps its angle brackets so it matches the message_id column.
	"""
	unfolded = re.sub(r"\n[ \t]+", " ", header_text)
	m = re.search(r"^In-Reply-To:[ \t]*(<[^>]+>)", unfolded, re.MULTILINE | re.IGNORECASE)
	if m:
		return m.group(1)
	m = re.search(r"^References:[ \t]*(.*)$", unfolded, re.MULTILINE | re.IGNORECASE)
	if m:
		ids = re.findall(r"<[^>]+>", m.group(1))
		if ids:
			return ids[-1]
	return ""


def parse_headers_main(header_text):
	fields = {
		"message_id": "",
		"filename": "",
		"date": None,
		"from": "",
		"to": "",
		"cc": "",
		"subject": "",
		"X-From": "",
		"X-To": "",
		"X-cc": "",
	}

	unfolded = re.sub(r"\n[ \t]+", " ", header_text)
	for line in unfolded.split("\n"):
		if line.startswith("Message-ID:"):
			fields["message_id"] = line.split(":", 1)[1].strip()
		elif line.startswith("Date:"):
			fields["date"] = utils.parse_date(line.split(":", 1)[1].strip())
		elif line.startswith("From:"):
			fields["from"] = parse_addresses(line.split(":", 1)[1].strip())
		elif line.startswith("To:"):
			fields["to"] = parse_addresses(line.split(":", 1)[1].strip())
		elif line.startswith("Cc:"):
			fields["cc"] = parse_addresses(line.split(":", 1)[1].strip())
		elif line.startswith("Subject:"):
			fields["subject"] = decode_mime_header(line.split(":", 1)[1].strip())
		elif line.startswith("X-From:"):
			fields["X-From"] = utils.strip_x500_dn(line.split(":", 1)[1].strip())
		elif line.startswith("X-To:"):
			fields["X-To"] = utils.strip_x500_dn(line.split(":", 1)[1].strip())
		elif line.startswith("X-cc:"):
			fields["X-cc"] = utils.strip_x500_dn(line.split(":", 1)[1].strip())

	if not fields["from"] and fields["X-From"]:
		fields["from"] = fields["X-From"]
	if not fields["to"] and fields["X-To"]:
		fields["to"] = fields["X-To"]

	return fields


def _continues_header(value, line, next_lines):
	"""Whether an unindented line below a header field belongs to that field.

	Lotus Notes wraps long recipient lists without indenting them, also in the middle of a name.
	A line belongs to the list if the list so far ends in a comma, if it starts with the rest of
	a name such as "Kean/NA/Enron@Enron", or if another field follows before the next empty line.
	"""
	if value.rstrip().endswith((",", ";")) or NOTES_NAME.match(line):
		return True
	for line in next_lines[:60]:
		if not line.strip():
			return False
		if FIELD_LINE.match(line):
			return True
	return False


def extract_fields_line_by_line(text):
	lines = text.split("\n")
	fields = {}
	current_field = None
	current_value = []
	body_lines = []
	in_headers = True
	found_any_field = False

	for number, line in enumerate(lines):
		stripped = line.strip()
		field_match = re.match(
			r"^[ \t]*(" + "|".join(FIELD_NAMES) + r"):[ \t]*(.*)",
			line,
			re.IGNORECASE,
		)
		if field_match:
			fname = field_match.group(1).capitalize()
			fvalue = field_match.group(2)
			if current_field and current_value:
				fields[current_field] = " ".join(current_value)
			current_field = fname
			current_value = [fvalue] if fvalue else []
			found_any_field = True
			in_headers = True
		elif in_headers and found_any_field:
			if stripped == "":
				in_headers = False
			elif current_field:
				if line[0] in (" ", "\t") or _continues_header(" ".join(current_value), line,
					lines[number + 1:]):
					current_value.append(stripped)
				else:
					if current_field and current_value:
						fields[current_field] = " ".join(current_value)
					current_field = None
					current_value = []
					body_lines.append(line)
					in_headers = False
		elif in_headers and not found_any_field:
			pass
		else:
			body_lines.append(line)

	if current_field and current_value:
		fields[current_field] = " ".join(current_value)

	return fields, "\n".join(body_lines)


def parse_original_block(original_block):
	org_data = {"date": "", "original_sender": "", "to": "", "cc": "", "subject": "", "body": ""}

	content = re.sub(
		r"^-{2,}\s*Original Message\s*-{2,}",
		"",
		original_block,
		count=1,
		flags=re.MULTILINE | re.IGNORECASE,
	).strip()

	fields, body_text = extract_fields_line_by_line(content)

	sender_raw = fields.get("From", "")
	org_data["original_sender"] = parse_addresses(sender_raw)
	org_data["to"] = parse_addresses(fields.get("To", ""))
	org_data["cc"] = parse_addresses(fields.get("Cc", ""))
	org_data["subject"] = decode_mime_header(fields.get("Subject", ""))
	date_val = fields.get("Date", fields.get("Sent", "")).strip()
	org_data["date"] = date_val
	org_data["body"] = body_text.strip()

	encoding = ""
	m = re.search(
		r"^Content-Transfer-Encoding:\s*(\S+)",
		content,
		re.MULTILINE | re.IGNORECASE,
	)
	if m:
		encoding = m.group(1).strip().lower()
	org_data["encoding"] = encoding

	return org_data


def _split_on_date(text):
	"""Split "Jane Doe <jd@x.com> on 01/02/2001 10:00 AM" into the author and the date."""
	m = NOTES_DATE.search(text)
	if not m:
		return text.strip(), ""
	author = re.sub(r"\s+on\s*$", "", text[:m.start()]).strip()
	author = re.sub(r"(?<=\S)\s+Sent by:.*$", "", author)  # the assistant who sent it
	return author, m.group(0)


def _notes_author_lines(content):
	"""The lines before the first header field, where Lotus Notes puts the original author.

	It writes either "Jane Doe <jd@x.com> on 01/02/2001 10:00 AM" or the name with the date on
	the next line. Anything longer than a few lines is message text, not an author.
	"""
	lines = []
	for line in content.split("\n"):
		if FIELD_LINE.match(line):
			return lines
		if line.strip():
			lines.append(line.strip())
		if len(lines) > 3:
			break
	return []


def parse_forwarded_block(forward_block):
	"""Parse a "Forwarded by" block into the forwarded message's author, recipients and body.

	The author and date are the forwarded message's own where the block has them, and fall back
	to the forwarder and the time of the forward.
	"""
	fwd_data = {"date": "", "from": "", "to": "", "cc": "", "subject": "", "body": ""}

	forwarder = forward_date = ""
	content = forward_block
	marker = FORWARD_MARKER.match(forward_block)
	if marker:
		# The marker often wraps onto a second line, splitting the time from the date.
		forwarder, forward_date = _split_on_date(re.sub(r"\s+", " ", marker.group(1)))
		forwarder = re.sub(r"/.*$", "", forwarder)  # Lotus Notes path, e.g. /HOU/ECT
		content = forward_block[marker.end():]
	else:
		content = re.sub(
			r"^-{2,}.*?(?:Forwarded|Original).*(?:\n|$)",
			"",
			forward_block,
			count=1,
			flags=re.MULTILINE | re.IGNORECASE,
		)
	content = content.strip()

	author_lines = _notes_author_lines(content)
	author, author_date = _split_on_date(" ".join(author_lines))
	if not author_date:
		author_lines = []
		author = ""

	fields, body_text = extract_fields_line_by_line(content)
	if not fields:
		body_text = "\n".join(content.split("\n")[len(author_lines):]) if author_lines else content

	if not author and fields.get("From"):
		author, author_date = _split_on_date(fields["From"])

	fwd_data["from"] = parse_addresses(author) or forwarder
	fwd_data["date"] = (author_date or fields.get("Date", "").strip()
		or fields.get("Sent", "").strip() or forward_date)
	fwd_data["to"] = parse_addresses(fields.get("To", ""))
	fwd_data["cc"] = parse_addresses(fields.get("Cc", ""))
	fwd_data["subject"] = decode_mime_header(fields.get("Subject", ""))
	fwd_data["body"] = body_text

	encoding = ""
	m = re.search(
		r"^Content-Transfer-Encoding:\s*(\S+)",
		content,
		re.MULTILINE | re.IGNORECASE,
	)
	if m:
		encoding = m.group(1).strip().lower()
	fwd_data["encoding"] = encoding

	return fwd_data
