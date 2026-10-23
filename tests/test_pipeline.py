from data_preparation.pipeline import OUTPUT_COLUMNS, DataPreparation

EXPECTED_COLUMNS = [
	"message_id", "parent_message_id", "main_id", "filename", "type", "date", "from", "to", "cc",
	"X-From", "X-To", "X-cc", "subject", "body", "has_body", "is_html", "duplicate_of", "thread_id",
	"thread_depth", "content_type"
]


def test_output_has_expected_columns(processed_fixture_df):
	assert list(processed_fixture_df.columns) == EXPECTED_COLUMNS
	assert OUTPUT_COLUMNS == EXPECTED_COLUMNS


def test_dates_are_utc_datetimes(processed_fixture_df):
	# pandas 2 stores nanoseconds and pandas 3 microseconds, so only check the zone.
	assert str(processed_fixture_df["date"].dt.tz) == "UTC"
	assert processed_fixture_df["date"].notna().all()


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


def test_empty_input_dir_returns_empty_frame(tmp_path):
	empty_dir = tmp_path / "empty"
	empty_dir.mkdir()
	dp = DataPreparation(input_dir=str(empty_dir), output_dir=str(tmp_path / "out"), workers=1)
	df = dp.process_all_emails()
	assert df.empty
	assert list(df.columns) == EXPECTED_COLUMNS


def test_message_ids_are_unique(processed_fixture_df):
	assert processed_fixture_df["message_id"].is_unique


def test_output_is_sorted_chronologically(processed_fixture_df):
	assert processed_fixture_df["date"].is_monotonic_increasing


def test_earliest_message_is_the_thread_root(processed_fixture_df):
	chain = processed_fixture_df[processed_fixture_df["filename"] == "reply_chain.txt"]
	assert chain.sort_values("date")["thread_depth"].tolist() == [0, 1, 2]


def test_forwarded_message_is_credited_to_its_author(processed_fixture_df):
	forwarded = processed_fixture_df[processed_fixture_df["type"] == "forwarded"].iloc[0]
	assert forwarded["from"] == "Facilities Team"
	assert forwarded["subject"] == "Houston Office Move"


def test_bodies_keep_their_case(processed_fixture_df):
	bodies = processed_fixture_df.set_index("filename")["body"]
	assert "Q1 budget numbers to the Houston team" in bodies["standalone.txt"]


def test_unrelated_emails_are_standalone(processed_fixture_df):
	standalone = processed_fixture_df[processed_fixture_df["filename"] == "standalone.txt"]
	assert standalone["thread_id"].isna().all()


def test_saved_json_has_iso_dates(processed_fixture_df, tmp_path):
	dp = DataPreparation(output_dir=str(tmp_path), workers=1)
	dp.save_to_json(processed_fixture_df)
	saved = next(tmp_path.glob("processed_data_*.json")).read_text()
	assert '"date":"2000-11-30T10:00:00.000Z"' in saved.replace(" ", "")
