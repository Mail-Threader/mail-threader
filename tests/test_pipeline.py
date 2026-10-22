import pandas as pd
import pytest

from data_preparation.pipeline import DataPreparation

EXPECTED_COLUMNS = [
	"message_id", "parent_message_id", "main_id", "filename", "type", "date", "from", "to", "cc",
	"X-From", "X-To", "X-cc", "subject", "body", "has_body", "is_html", "duplicate_of", "thread_id",
	"thread_depth", "content_type"
]


def parse_dates(df):
	return pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M:%S")


def test_output_has_expected_columns(processed_fixture_df):
	assert list(processed_fixture_df.columns) == EXPECTED_COLUMNS


def test_extracts_main_original_and_forwarded_messages(processed_fixture_df):
	counts = processed_fixture_df["type"].value_counts().to_dict()
	assert counts == {"main": 5, "original": 2, "forwarded": 1}


def test_exact_duplicate_file_is_dropped(processed_fixture_df):
	# standalone_copy.txt is byte-identical to standalone.txt.
	assert processed_fixture_df["subject"].tolist().count("Q1 Budget") == 1


def test_classifies_fixture_content_types(processed_fixture_df):
	mains = processed_fixture_df[processed_fixture_df["type"] == "main"]
	content_type = mains.set_index("filename")["content_type"]
	assert content_type["newsletter.txt"] == "newsletter"
	assert content_type["attachment.txt"] == "attachment_notice"
	assert content_type["reply_chain.txt"] == "conversation"


def test_quoted_messages_share_the_main_thread(processed_fixture_df):
	chain = processed_fixture_df[processed_fixture_df["filename"] == "reply_chain.txt"]
	assert len(chain) == 3
	assert chain["thread_id"].nunique() == 1


def test_limit_caps_the_number_of_files(fixture_emails_dir, tmp_path):
	dp = DataPreparation(input_dir=fixture_emails_dir, output_dir=str(tmp_path), workers=1)
	df = dp.process_all_emails(limit=1)
	assert df["filename"].nunique() == 1


# Known data-prep bugs, scheduled for Phase 1. strict=True makes the suite fail as soon as a
# fix lands, so the marker has to be removed along with the bug.


@pytest.mark.xfail(raises=ValueError,
	strict=True,
	reason="range() step is 0 for an empty input dir")
def test_empty_input_dir_returns_empty_frame(tmp_path):
	empty_dir = tmp_path / "empty"
	empty_dir.mkdir()
	dp = DataPreparation(input_dir=str(empty_dir), output_dir=str(tmp_path / "out"), workers=1)
	assert dp.process_all_emails().empty


@pytest.mark.xfail(raises=AssertionError,
	strict=True,
	reason="every quoted block in a file gets the same <id>_original message_id")
def test_message_ids_are_unique(processed_fixture_df):
	assert processed_fixture_df["message_id"].is_unique


@pytest.mark.xfail(raises=AssertionError,
	strict=True,
	reason="dates are DD/MM/YYYY strings, so the sort is alphabetical")
def test_output_is_sorted_chronologically(processed_fixture_df):
	assert parse_dates(processed_fixture_df).is_monotonic_increasing


@pytest.mark.xfail(raises=AssertionError,
	strict=True,
	reason="quoted earlier messages are attached as children of the later reply")
def test_earliest_message_is_the_thread_root(processed_fixture_df):
	chain = processed_fixture_df[processed_fixture_df["filename"] == "reply_chain.txt"]
	earliest = chain.loc[parse_dates(chain).idxmin()]
	assert earliest["thread_depth"] == 0
