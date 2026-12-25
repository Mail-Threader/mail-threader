import pandas as pd
import pytest

from data_preparation.classifier import classify_all, classify_content_type

MARKET_UPDATE = "Natural gas prices moved higher on colder forecasts. " * 12
UNSUBSCRIBE = "To unsubscribe, reply remove."
ARCHIVE_LOG = "(created by the archiving system)"

CASES = [
	# subject, body, filename, sender, expected
	("Re: Budget", "The budget file is attached.", "", "", "conversation"),
	("FW: Budget", "", "", "", "conversation"),
	("Budget", "The budget file is attached.", "", "", "attachment_notice"),
	("Mailbox archive", "Old messages are attached.", "", "", "conversation"),
	("Daily briefing", MARKET_UPDATE + UNSUBSCRIBE, "", "", "newsletter"),
	("Daily briefing", MARKET_UPDATE, "", "", "conversation"),
	("", ARCHIVE_LOG, "1. 10", "archiving@enron.com", "log"),
	("Lunch", "Are you free at noon?", "", "", "conversation"),
]


@pytest.mark.parametrize("subject, body, filename, sender, expected", CASES)
def test_classify_content_type(subject, body, filename, sender, expected):
	row = {"subject": subject, "body": body, "filename": filename, "from": sender}
	assert classify_content_type(row) == expected


def test_classify_all_adds_a_content_type_column():
	df = pd.DataFrame([{"subject": "Re: hi", "body": "", "filename": "", "from": ""}])
	assert classify_all(df)["content_type"].tolist() == ["conversation"]


def test_long_email_that_mentions_an_attachment_is_a_conversation():
	row = {"subject": "Budget", "body": "The file is attached. " + "We should discuss it. " * 30}
	assert classify_content_type(row) == "conversation"
