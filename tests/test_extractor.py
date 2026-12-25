from data_preparation.extractor import split_all_messages, extract_all_emails


def kinds(blocks):
	return [kind for kind, _text in blocks]


class TestSplitAllMessages:

	def test_no_markers(self):
		main, blocks = split_all_messages("From: a@b.com\n\nHello")
		assert main == "From: a@b.com\n\nHello"
		assert blocks == []

	def test_with_forwarded(self):
		text = ("From: a@b.com\n\nmain body\n"
			"---------------------- Forwarded by X on date ----------------------\n"
			"From: c@d.com\n\nfwd body")
		main, blocks = split_all_messages(text)
		assert "main body" in main
		assert kinds(blocks) == ["forwarded"]
		assert "fwd body" in blocks[0][1]

	def test_with_original(self):
		text = ("From: a@b.com\n\nmain body\n"
			"-----Original Message-----\n"
			"From: c@d.com\n\noriginal body")
		main, blocks = split_all_messages(text)
		assert "main body" in main
		assert kinds(blocks) == ["original"]
		assert "original body" in blocks[0][1]

	def test_mixed_blocks_keep_file_order(self):
		text = ("From: a@b.com\n\nmain\n"
			"---------------------- Forwarded by X ----------------------\nfwd1\n"
			"-----Original Message-----\norig\n"
			"---------------------- Forwarded by Y ----------------------\nfwd2")
		main, blocks = split_all_messages(text)
		assert kinds(blocks) == ["forwarded", "original", "forwarded"]


class TestExtractAllEmails:

	def test_returns_list_of_dicts(self):
		result = extract_all_emails("From: a@b.com\nTo: c@d.com\nSubject: test\n\nbody")
		assert isinstance(result, list)
		assert len(result) >= 1
		assert all(isinstance(e, dict) for e in result)

	def test_main_email_has_type(self):
		result = extract_all_emails("From: a@b.com\nSubject: test\n\nbody")
		mains = [e for e in result if e.get("type") == "main"]
		assert len(mains) == 1

	def test_original_email_appended(self):
		text = ("From: a@b.com\nSubject: test\n\nmain\n"
			"-----Original Message-----\nFrom: c@d.com\nSubject: orig\n\norig body")
		result = extract_all_emails(text)
		originals = [e for e in result if e.get("type") == "original"]
		assert len(originals) == 1
		assert originals[0]["main_id"] == result[0]["message_id"]

	def test_each_message_points_at_the_one_it_replied_to(self):
		text = ("Message-ID: <m@x>\nFrom: a@b.com\nSubject: Re: Re: plan\n\nthird\n"
			"-----Original Message-----\nFrom: b@b.com\nSubject: Re: plan\n\nsecond\n"
			"-----Original Message-----\nFrom: a@b.com\nSubject: plan\n\nfirst")
		main, newer, oldest = extract_all_emails(text)
		assert newer["message_id"] == "<m@x>_original_1"
		assert oldest["message_id"] == "<m@x>_original_2"
		assert main["parent_message_id"] == newer["message_id"]
		assert newer["parent_message_id"] == oldest["message_id"]
		assert oldest["parent_message_id"] is None

	def test_main_without_quotes_uses_its_reply_headers(self):
		result = extract_all_emails("Message-ID: <m@x>\nIn-Reply-To: <p@x>\nFrom: a@b.com\n\nhi")
		assert result[0]["parent_message_id"] == "<p@x>"

	def test_missing_message_id_gets_a_stable_one(self):
		text = "From: a@b.com\nSubject: test\n\nbody"
		first, second = extract_all_emails(text)[0], extract_all_emails(text)[0]
		assert first["message_id"].startswith("<")
		assert first["message_id"] == second["message_id"]

	def test_quoted_dates_are_utc_datetimes(self):
		text = (
			"Message-ID: <m@x>\nDate: Mon, 4 Dec 2000 09:00:00 -0800 (PST)\nFrom: a@b.com\n\nok\n"
			"-----Original Message-----\nFrom: b@b.com\nSent: Friday, December 01, 2000 3:00 PM\n"
			"Subject: plan\n\nfirst")
		main, original = extract_all_emails(text)
		assert main["date"].isoformat() == "2000-12-04T17:00:00+00:00"
		assert original["date"].isoformat() == "2000-12-01T21:00:00+00:00"

	def test_notes_mailbox_dates_are_houston_time(self):
		text = ("Message-ID: <m@x>\nDate: Mon, 4 Dec 2000 01:00:00 -0800 (PST)\nFrom: a@b.com\n"
			"X-FileName: jdoe.{}\n\nhi")
		notes = extract_all_emails(text.format("nsf"))[0]
		outlook = extract_all_emails(text.format("pst"))[0]
		assert notes["date"].isoformat() == "2000-12-04T15:00:00+00:00"
		assert outlook["date"].isoformat() == "2000-12-04T09:00:00+00:00"

	def test_quoted_printable_is_decoded_in_quoted_messages(self):
		text = ("Message-ID: <m@x>\nFrom: a@b.com\nContent-Transfer-Encoding: quoted-printable\n\n"
			"See below=20\n-----Original Message-----\nFrom: =09Doe, Jane=20\nSubject: plan\n\n"
			"The com=\npany=92s plan")
		main, original = extract_all_emails(text)
		assert main["body"] == "See below"
		assert original["from"] == "Doe, Jane"
		assert original["body"] == "The company's plan"

	def test_text_that_only_claims_to_be_quoted_printable_is_kept(self):
		text = ("Message-ID: <m@x>\nFrom: a@b.com\nContent-Transfer-Encoding: quoted-printable\n\n"
			"See http://x.com/?id=2001 and a=b")
		assert extract_all_emails(text)[0]["body"] == "See http://x.com/?id=2001 and a=b"

	def test_notes_reply_without_marker_is_split_off(self):
		text = ("Message-ID: <m@x>\nFrom: a@b.com\nSubject: Re: Checkout\n\nDeal changed.\n\n\n"
			"   Kate Smith @ ECT                03/22/2001 04:13 PM\n\n"
			"To: Eve Jones/Corp/Enron@ENRON\ncc:  \n\nSubject: Checkout  \n\nI see 367 in this deal"
				)
		main, original = extract_all_emails(text)
		assert main["body"] == "Deal changed."
		assert original["type"] == "original"
		assert original["message_id"] == "<m@x>_original_1"
		assert original["from"] == "Kate Smith@ECT"
		assert original["subject"] == "Checkout"
		assert original["body"] == "I see 367 in this deal"
		assert original["date"].isoformat() == "2001-03-22T22:13:00+00:00"

	def test_author_is_credited_when_an_assistant_sent_it(self):
		text = ("Message-ID: <m@x>\nFrom: a@b.com\n\nok\n\nKate Smith\nSent by: Bob Hill\n"
			"03/22/2001 04:13 PM\nTo: a@b.com\ncc: \nSubject: Plan\n\nThe plan")
		original = extract_all_emails(text)[1]
		assert (original["from"], original["body"]) == ("Kate Smith", "The plan")

	def test_from_and_sent_lines_without_marker_are_split_off(self):
		text = ("Message-ID: <m@x>\nFrom: a@b.com\n\nFYI\n\n> From: Jane Doe\n"
			"> Sent: Friday, May 19, 2000 10:33 AM\n> To: c@d.com\n> Subject: Plan\n>\n> The plan")
		main, original = extract_all_emails(text)
		assert main["body"] == "FYI"
		assert (original["from"], original["body"]) == ("Jane Doe", "The plan")

	def test_header_below_a_marker_is_not_split_twice(self):
		text = ("Message-ID: <m@x>\nFrom: a@b.com\n\nFYI\n"
			"---------------------- Forwarded by A B/HOU/ECT on 03/23/2001 08:00 AM ------------\n\n"
			"Kate Smith on 03/22/2001 04:13 PM\nTo: a@b.com\ncc: \nSubject: Plan\n\nThe plan")
		result = extract_all_emails(text)
		assert [e["type"] for e in result] == ["main", "forwarded"]
		assert result[1]["from"] == "Kate Smith"

	def test_forwarded_email_appended(self):
		text = ("From: a@b.com\nSubject: test\n\nmain\n"
			"---------------------- Forwarded by X ----------------------\n"
			"From: c@d.com\nSubject: fwd\n\nfwd body")
		result = extract_all_emails(text)
		forwards = [e for e in result if e.get("type") == "forwarded"]
		assert len(forwards) >= 1

	def test_empty_input(self):
		result = extract_all_emails("")
		assert len(result) >= 1

	def test_minimal_email(self):
		result = extract_all_emails("From: a@b.com\n\nhello")
		assert result[0]["from"] != ""
