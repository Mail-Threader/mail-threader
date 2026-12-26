import json
import os
import re

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import inspect, text

from database import DatabaseManager
from story_development import StoryDevelopment, story_dev
from utils import number_conversations, tidy_emails


def make_emails(count=3):
	return pd.DataFrame({
		"message_id": [f"<{i}@test>" for i in range(count)],
		"duplicate_of": None,
		"date": pd.date_range("2001-05-01", periods=count, freq="D"),
		"from": "ann@enron.com",
		"to": "bob@enron.com",
		"subject": "Contract",
		"body": "The contract needs a signature before Friday.",
		"topic_label": "contract_signature_friday",
		"thread_id": pd.array([0, 0] + [None] * (count - 2), dtype="Int64"),
	})


def test_tidy_emails_makes_ids_unique_and_dates_real():
	raw = pd.DataFrame({
		"message_id": ["a", "b", "a", "a"],
		"date": ["13/05/2001 09:30:00", None, "01/06/2001 00:00:00", "not a date"],
	})
	tidy = tidy_emails(raw)
	assert tidy["message_id"].tolist() == ["a", "b", "a#2", "a#3"]
	assert tidy["date"][0] == pd.Timestamp("2001-05-13 09:30")
	assert tidy["date"].isna().tolist() == [False, True, False, True]
	pd.testing.assert_frame_equal(tidy_emails(tidy), tidy)


def test_tidy_emails_keeps_utc_without_a_zone():
	houston = pd.Series(pd.to_datetime(["2001-05-13 09:30"])).dt.tz_localize("America/Chicago")
	tidy = tidy_emails(pd.DataFrame({"message_id": ["a"], "date": houston}))
	assert tidy["date"].tolist() == [pd.Timestamp("2001-05-13 14:30")]


def test_conversations_are_numbered_without_duplicates_and_single_emails():
	emails = pd.DataFrame({
		"thread_id": ["x", "y", "y", "z", "z", None, "x"],
		"duplicate_of": [None, None, None, None, "<other@test>", None, None],
	})
	assert number_conversations(emails).tolist() == [0, 1, 1, pd.NA, pd.NA, pd.NA, 0]
	numbered = emails.assign(thread_id=pd.array([7, 3, 3, 5, 5, None, 7], dtype="Int64"))
	assert number_conversations(numbered).tolist() == [0, 1, 1, pd.NA, pd.NA, pd.NA, 0]


def test_thread_stories_survive_bad_answers(monkeypatch, tmp_path):
	answers = iter(["", '{"title": "Only a title"}', '{"title": "Contract", "story": "Signed."}'])
	monkeypatch.setattr(story_dev.ollama, "generate", lambda **_: {"response": next(answers)})
	emails = pd.concat([make_emails().assign(thread_id=i) for i in range(3)])
	stories = StoryDevelopment(str(tmp_path)).generate_stories_from_threads(emails)
	assert [story["story"] for story in stories] == ["Signed."]
	assert stories[0]["email_count"] == 3


def test_missing_model_stops_the_run(monkeypatch, tmp_path):

	def not_found(**_):
		raise story_dev.ollama.ResponseError("model not found", 404)

	monkeypatch.setattr(story_dev.ollama, "generate", not_found)
	with pytest.raises(SystemExit, match="ollama pull"):
		StoryDevelopment(str(tmp_path)).generate_stories_from_threads(make_emails())


def test_busy_day_is_found():
	days = pd.date_range("2001-01-01", periods=30, freq="D")
	counts = np.where(np.arange(30) == 25, 40, 2 + np.arange(30) % 3)
	emails = pd.DataFrame({"date": np.repeat(days, counts)})
	events = StoryDevelopment.detect_significant_events(emails)
	assert [event["date"] for event in events] == ["2001-01-26"]
	assert events[0]["email_count"] == 40


def test_topic_peak_counts_empty_months():
	dates = pd.to_datetime(["2001-01-05", "2001-04-01", "2001-04-02"])
	topics = StoryDevelopment.track_topics_over_time(
		pd.DataFrame({
		"date": dates,
		"topic_label": "gas_price_pipeline"
		}))
	assert topics[0]["peak_period"] == "2001-04"
	assert topics[0]["email_count"] == 3


def test_all_kinds_are_written(monkeypatch, tmp_path):

	def generate(format, **_):
		return {"response": json.dumps({key: "Text" for key in format["required"]})}

	monkeypatch.setattr(story_dev.ollama, "generate", generate)
	saved = StoryDevelopment(str(tmp_path)).develop_story(make_emails(4), limit=1)
	assert {story["style"] for story in saved["threaded_stories"]} == {"factual", "creative"}
	assert len(saved["non_threaded_stories"]) == 2
	assert {row["summary_type"] for row in saved["summaries"]} == {"key_actor", "topic_evolution"}
	assert len(list(tmp_path.iterdir())) == 5


@pytest.fixture
def db():
	"""An empty schema in the database from TEST_DATABASE_URL, removed afterwards."""
	url = os.getenv("TEST_DATABASE_URL")
	if not url:
		pytest.skip("TEST_DATABASE_URL isn't set")
	admin = DatabaseManager(url).engine
	with admin.begin() as connection:
		connection.execute(text("DROP SCHEMA IF EXISTS pipeline_test CASCADE"))
		connection.execute(text("CREATE SCHEMA pipeline_test"))
	manager = DatabaseManager(
		admin.url.update_query_dict({"options": "-csearch_path=pipeline_test"}))
	manager.create_tables()
	yield manager
	manager.engine.dispose()
	with admin.begin() as connection:
		connection.execute(text("DROP SCHEMA pipeline_test CASCADE"))


def test_saved_dates_do_not_shift(db):
	houston = make_emails(2).assign(date=pd.Timestamp("2001-05-13 09:30", tz="America/Chicago"))
	db.replace_table("processed_emails", tidy_emails(houston))
	saved = pd.read_sql("SELECT date FROM processed_emails", db.engine)["date"]
	assert saved.tolist() == [pd.Timestamp("2001-05-13 14:30")] * 2


def test_saving_replaces_rows_and_can_run_again(db):
	db.create_tables()
	db.replace_table("processed_emails", make_emails(3))
	db.replace_table("processed_emails", make_emails(2))
	assert len(pd.read_sql("SELECT * FROM processed_emails", db.engine)) == 2


def test_failed_save_keeps_the_old_rows(db):
	db.replace_table("processed_emails", make_emails(3))
	with pytest.raises(Exception, match="duplicate key"):
		db.replace_table("processed_emails", make_emails(3).assign(message_id="same"))
	assert len(pd.read_sql("SELECT * FROM processed_emails", db.engine)) == 3


def test_analysis_results_are_stored_with_their_types(db):
	results = make_emails(2).assign(entities=[{
		"person": ["Ann"]
	}, None],
		sentiment=[{
		"label": "NEUTRAL",
		"score": 0.1
		}, None],
		cluster=[0, -1])
	db.replace_table("analysis_results", results)
	with db.engine.connect() as connection:
		row = connection.execute(
			text("SELECT entities->'person'->>0, sentiment->>'label', cluster, thread_id "
			"FROM analysis_results ORDER BY message_id")).first()
		empty = connection.scalar(
			text("SELECT count(*) FROM analysis_results WHERE entities IS NULL"))
	assert tuple(row) == ("Ann", "NEUTRAL", 0, 0)
	assert empty == 1


def test_website_schema_matches_the_tables(db):
	"""Every column the website reads has to exist."""
	source = open("frontend/db/schema.ts", encoding="utf-8").read()
	website = set(
		re.findall(r"(?:varchar|text|jsonb|integer|timestamp|doublePrecision)\('(\w+)'", source))
	inspector = inspect(db.engine)
	stored = {
		column["name"]
		for table in inspector.get_table_names(schema="pipeline_test")
		for column in inspector.get_columns(table, schema="pipeline_test")
	}
	assert website == stored


def test_public_api_roles_cannot_touch_the_tables(db):
	with db.engine.connect() as connection:
		unprotected = connection.scalars(
			text("SELECT relname FROM pg_class WHERE relkind = 'r' AND NOT relrowsecurity "
			"AND relnamespace = 'pipeline_test'::regnamespace")).all()
		policies = connection.scalar(
			text("SELECT count(*) FROM pg_policies WHERE schemaname = 'pipeline_test'"))
	assert unprotected == []
	assert policies == 0
