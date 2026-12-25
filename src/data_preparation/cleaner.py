import re
import quopri
import html
import warnings
from cleantext import clean
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

# Notices such as "This email is intended solely for ...", which companies put between lines of
# stars. Other text between such lines is part of the message.
LEGAL_NOTICE = re.compile(r"intended (?:solely|only)|intended recipient|sole use of|property of",
	re.IGNORECASE)
MAX_NOTICE_LENGTH = 2000


def decode_qp_body(body, encoding):
	if encoding == "quoted-printable":
		try:
			decoded = quopri.decodestring(body.encode("utf-8", errors="replace"))
			return decoded.decode("utf-8", errors="replace")
		except Exception:
			pass
	return body


def clean_qp_artifacts(body):
	if not re.search(r"=", body):
		return body
	# Not before a digit, which would break links such as "?id=2001"
	body = re.sub(r"=20(?!\d)", " ", body)
	body = re.sub(r"=09(?!\d)", "\t", body)
	body = re.sub(r"=0D=0A", "\n", body)
	body = re.sub(r"=0D", "\r", body)
	body = re.sub(r"=0A", "\n", body)
	return body


def drop_starred_notices(body):
	"""Remove lines of stars, and the text between two of them if it is a legal notice."""
	parts = re.split(r"\*{5,}", body)
	between = [
		part for part in parts[1:-1]
		if len(part) > MAX_NOTICE_LENGTH or not LEGAL_NOTICE.search(part)
	]
	return "\n".join(parts[:1] + between + parts[1:][-1:])


def clean_body(body, is_html=False, encoding=""):
	if not body:
		return ""

	body = decode_qp_body(body, encoding)
	body = clean_qp_artifacts(body)

	if is_html or re.search(r"<style|<script|<html", body, re.IGNORECASE):
		body = re.sub(r"<(style|script)[^>]*>.*?</\1>", "", body, flags=re.DOTALL | re.IGNORECASE)

	body = html.unescape(body)
	body = BeautifulSoup(body, "html.parser").get_text(separator=" ")
	body = drop_starred_notices(body)

	body = re.sub(
		r"^(to:|cc:|subject:|from:|copy:|re:|sent:|bcc:).*\n?",
		"",
		body,
		flags=re.MULTILINE | re.IGNORECASE,
	)

	body = re.sub(r"^>+\s?", "", body, flags=re.MULTILINE)

	# Keep the original case: entity recognition needs it, and the topic and cluster steps
	# lowercase for themselves.
	body = clean(body,
		fix_unicode=True,
		to_ascii=True,
		lower=False,
		keep_two_line_breaks=True,
		lang="en")
	body = re.sub(r"([!?.,;:\-])\1{1,}", r"\1", body)
	body = re.sub(r"[^\x00-\x7F]+", " ", body)
	# Keep line breaks, with at most one empty line in a row
	body = re.sub(r"[^\S\n]+", " ", body)
	body = re.sub(r" ?\n ?", "\n", body)
	body = re.sub(r"\n{3,}", "\n\n", body).strip()

	if not re.search(r"[a-zA-Z]", body):
		body = ""

	return body
