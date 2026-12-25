from data_preparation.parser import (
	split_headers_body,
	parse_addresses,
	decode_mime_header,
	detect_encoding,
	parse_references,
	parse_headers_main,
	extract_fields_line_by_line,
	parse_original_block,
	parse_forwarded_block,
)
from data_preparation.utils import parse_date


class TestSplitHeadersBody:

	def test_basic_split(self):
		headers, body = split_headers_body("From: a@b.com\nTo: c@d.com\n\nHello world")
		assert "From: a@b.com" in headers
		assert "To: c@d.com" in headers
		assert body == "Hello world"

	def test_no_body(self):
		headers, body = split_headers_body("From: a@b.com\n\n")
		assert body == ""

	def test_only_headers(self):
		headers, body = split_headers_body("From: a\nTo: b")
		assert "" in body or body == ""
		assert "From:" in headers

	def test_empty_input(self):
		headers, body = split_headers_body("")
		assert headers == ""
		assert body == ""


class TestParseAddresses:

	def test_simple(self):
		assert parse_addresses("John <john@enron.com>") == "john@enron.com"

	def test_multiple(self):
		result = parse_addresses("A <a@x.com>, B <b@x.com>")
		assert result == "a@x.com; b@x.com"

	def test_no_email(self):
		assert parse_addresses("Just a name") == "Just a name"

	def test_none(self):
		assert parse_addresses("") == ""
		assert parse_addresses(None) == ""

	def test_bare_email(self):
		assert parse_addresses("user@domain.com") == "user@domain.com"


class TestOutlookAndNotesFields:

	def test_mailto_address_is_used(self):
		assert parse_addresses("Doe, Jane [mailto:jane@x.com]") == "jane@x.com"

	def test_quotes_around_an_address_are_dropped(self):
		assert parse_addresses("'jane@x.com'") == "jane@x.com"
		assert parse_addresses("nick.o'day@x.com") == "nick.o'day@x.com"

	def test_wrapped_recipients_stay_out_of_the_body(self):
		fields, body = extract_fields_line_by_line("To: Jeff Doe/NA/Enron@Enron, Mona L\n"
			"Pike/NA/Enron@Enron, Steven J\nKean/NA/Enron@Enron\n\nHello all")
		assert fields["To"].endswith("Kean/NA/Enron@Enron")
		assert body.strip() == "Hello all"


class TestDecodeMimeHeader:

	def test_plain_text(self):
		assert decode_mime_header("Hello") == "Hello"

	def test_encoded(self):
		result = decode_mime_header("=?utf-8?Q?R=C3=A9sum=C3=A9?=")
		assert "R" in result

	def test_none(self):
		assert decode_mime_header("") == ""
		assert decode_mime_header(None) == ""


class TestDetectEncoding:

	def test_qp(self):
		h = "Content-Transfer-Encoding: quoted-printable\n"
		assert detect_encoding(h) == "quoted-printable"

	def test_base64(self):
		h = "Content-Transfer-Encoding: base64\n"
		assert detect_encoding(h) == "base64"

	def test_none(self):
		assert detect_encoding("Subject: hi\n") == ""


class TestParseReferences:

	def test_in_reply_to(self):
		h = "In-Reply-To: <abc123>\nMessage-ID: <def456>"
		assert parse_references(h) == "<abc123>"

	def test_references(self):
		h = "References: <ref1>"
		assert parse_references(h) == "<ref1>"

	def test_references_resolve_to_the_immediate_parent(self):
		h = "References: <root@x> <middle@x>\n <parent@x>"
		assert parse_references(h) == "<parent@x>"

	def test_in_reply_to_wins_over_references(self):
		h = "References: <root@x> <other@x>\nIn-Reply-To: <parent@x>"
		assert parse_references(h) == "<parent@x>"

	def test_none(self):
		assert parse_references("Subject: hi") == ""


class TestParseHeadersMain:

	def test_basic(self):
		h = "Message-ID: <abc>\nFrom: a@b.com\nTo: c@d.com\nSubject: test\nDate: 4 Dec 2001 14:22:00"
		result = parse_headers_main(h)
		assert result["message_id"] == "<abc>"
		assert "a@b.com" in result["from"]
		assert "c@d.com" in result["to"]
		assert result["subject"] == "test"
		assert result["date"] == parse_date("4 Dec 2001 14:22:00")

	def test_x_headers(self):
		h = "X-From: John /O=ENRON/\nX-To: Jane /O=ENRON/"
		result = parse_headers_main(h)
		assert result["X-From"] == "John"
		assert result["X-To"] == "Jane"

	def test_fallback_to_xfrom(self):
		h = "X-From: John <j@e.com>"
		result = parse_headers_main(h)
		assert result["from"] == "John"

	def test_unfolded_headers(self):
		h = "Subject: a very\n long subject"
		result = parse_headers_main(h)
		assert result["subject"] == "a very long subject"

	def test_empty(self):
		result = parse_headers_main("")
		assert result["message_id"] == ""


class TestExtractFieldsLineByLine:

	def test_basic_fields(self):
		text = "From: sender@e.com\nTo: recv@e.com\nSubject: hi\n\nbody here"
		fields, body = extract_fields_line_by_line(text)
		assert fields["From"] == "sender@e.com"
		assert fields["To"] == "recv@e.com"
		assert fields["Subject"] == "hi"
		assert body == "body here"

	def test_no_body(self):
		fields, body = extract_fields_line_by_line("From: a\nTo: b\n")
		assert body == ""

	def test_multiline_value(self):
		text = "Subject: a\n continued subject\n\nbody"
		fields, body = extract_fields_line_by_line(text)
		assert fields["Subject"] == "a continued subject"
		assert body == "body"

	def test_empty(self):
		fields, body = extract_fields_line_by_line("")
		assert fields == {}
		assert body == ""


class TestParseOriginalBlock:

	def test_parse_with_headers(self):
		block = "-----Original Message-----\nFrom: sender@e.com\nTo: recv@e.com\nSubject: test\n\nbody text"
		result = parse_original_block(block)
		assert "sender@e.com" in result["original_sender"]
		assert "recv@e.com" in result["to"]
		assert result["subject"] == "test"
		assert result["body"] == "body text"

	def test_no_body(self):
		block = "-----Original Message-----\nFrom: a@b.com\nTo: c@d.com\nSubject: hi"
		result = parse_original_block(block)
		assert result["body"] == ""

	def test_empty(self):
		result = parse_original_block("")
		assert result["original_sender"] == ""


class TestParseForwardedBlock:

	def test_author_comes_from_the_forwarded_message(self):
		block = "---------------------- Forwarded by John Doe on 12/04/2001 02:22 PM ----------------------\nFrom: sender@e.com\nTo: recv@e.com\nSubject: test\n\nbody text"
		result = parse_forwarded_block(block)
		assert result["from"] == "sender@e.com"
		assert result["to"] == "recv@e.com"
		assert result["subject"] == "test"
		assert result["body"] == "body text"

	def test_falls_back_to_the_forwarder_and_forward_time(self):
		block = "---------------------- Forwarded by John Doe/HOU/ECT on 12/04/2001 02:22 PM ----------------------\nSubject: test\n\nbody text"
		result = parse_forwarded_block(block)
		assert result["from"] == "John Doe"
		assert result["date"] == "12/04/2001 02:22 PM"

	def test_marker_wrapped_onto_two_lines(self):
		block = ("---------------------- Forwarded by Phillip K Allen/HOU/ECT on 01/30/2001 \n"
			"11:21 AM ---------------------------\n\nSubject: test\n\nbody text")
		result = parse_forwarded_block(block)
		assert result["from"] == "Phillip K Allen"
		assert result["date"] == "01/30/2001 11:21 AM"
		assert "AM" not in result["body"]

	def test_notes_author_and_date_on_separate_lines(self):
		block = ("----- Forwarded by Jeff Dasovich/NA/Enron on 12/13/2000 12:47 PM -----\n\n"
			'\t"Katie Kaplan" <kaplan@iepa.com>\n\t12/13/2000 12:50 PM\n\t\t \n'
			"\t\t To: Jeff Dasovich <jdasovic@enron.com>\n\t\t Subject: Meeting\n\n"
			"See you there.")
		result = parse_forwarded_block(block)
		assert result["from"] == "kaplan@iepa.com"
		assert result["date"] == "12/13/2000 12:50 PM"
		assert result["subject"] == "Meeting"
		assert result["body"].strip() == "See you there."

	def test_notes_author_and_date_on_one_line(self):
		block = (
			"---------------------- Forwarded by Phillip K Allen/HOU/ECT on 10/16/2000 01:42 PM ---------------------------\n\n"
			'"Buckner, Buck" <buck.buckner@honeywell.com> on 10/12/2000 01:12:21 PM\n'
			"To: pallen@enron.com\nSubject: FW: terms\n\nbody")
		result = parse_forwarded_block(block)
		assert result["from"] == "buck.buckner@honeywell.com"
		assert result["date"] == "10/12/2000 01:12:21 PM"

	def test_block_without_header_fields_keeps_its_body(self):
		block = "---------------------- Forwarded by John Doe on 12/04/2001 02:22 PM ----------------------\nJust the forwarded text."
		result = parse_forwarded_block(block)
		assert result["body"] == "Just the forwarded text."

	def test_missing_forward_line(self):
		block = "From: a@b.com\nTo: c@d.com\nSubject: hi\n\nbody"
		result = parse_forwarded_block(block)
		assert "a@b.com" in result["from"]
		assert result["body"] == "body"

	def test_empty(self):
		result = parse_forwarded_block("")
		assert result["from"] == ""
