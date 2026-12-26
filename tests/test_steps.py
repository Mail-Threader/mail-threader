import os
import re
from json import dumps
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import inspect, text

from database import DatabaseManager
from story_development import StoryDevelopment, story_dev
from story_development.people import full_name, known_names, person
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
		"content_type": "conversation",
		"topic_label": "contract_signature_friday",
		"topic_strength": 0.5,
		"thread_id": pd.array([0, 0] + [None] * (count - 2), dtype="Int64"),
	})


class ServerAnswer:
	"""What llama.cpp's server sends back."""

	def __init__(self, content, status_code=200):
		self.text = content
		self.status_code = status_code
		self.ok = status_code < 400

	def json(self):
		return {"choices": [{"message": {"content": self.text}}]}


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
	answers = iter([
		ServerAnswer(""),
		ServerAnswer('{"title": "Only a title"}'),
		ServerAnswer("the request exceeds the available context size", 400),
		ServerAnswer('{"title": "Contract", "story": "Signed."}'),
	])
	monkeypatch.setattr(story_dev.requests, "post", lambda *_, **__: next(answers))
	emails = pd.concat([make_emails().assign(thread_id=i) for i in range(4)])
	stories = StoryDevelopment(str(tmp_path)).generate_stories_from_threads(emails)
	assert [story["story"] for story in stories] == ["Signed."]
	assert stories[0]["email_count"] == 3


def test_model_is_told_who_wrote_what_and_when(monkeypatch, tmp_path):
	prompts = []

	def answer(_, json, **__):
		prompts.append(json["messages"][0]["content"])
		return ServerAnswer('{"title": "Contract", "story": "Signed."}')

	monkeypatch.setattr(story_dev.requests, "post", answer)
	emails = make_emails(2).assign(to="a@x.com; b@x.com; c@x.com; d@x.com; e@x.com",
		**{"X-From": ["Smith, Ann", None]},
		date=[pd.Timestamp("2001-04-19 03:14"), pd.NaT])
	StoryDevelopment(str(tmp_path)).generate_stories_from_threads(emails)
	assert "EMAIL 1 of 2\nWritten by: Ann Smith" in prompts[0]
	assert "EMAIL 2 of 2\nWritten by: Ann Smith" in prompts[0]
	assert "a@x.com; b@x.com; c@x.com and 2 others" in prompts[0]
	assert "Sent: Wednesday, 18 April 2001, 22:14" in prompts[0]  # Houston, not UTC
	assert "Sent: unknown" in prompts[0]


@pytest.mark.parametrize("header, name", [
	("Shively, Hunter S.", "Hunter S. Shively"),
	("Russell Diamond/ENRON@enronXgate", "Russell Diamond"),
	('"Immer, Ingrid" <Ingrid.Immer@Williams.com>@ENRON', "Ingrid Immer"),
	("Blackwell, Juanita On Behalf Of Leslie, John", "Juanita Blackwell"),
	("Reid, Mary - TP5MAD", "Mary Reid"),
	("Brad Fagan (E-mail)", "Brad Fagan"),
	("'O'Neill, Edward'", "Edward O'Neill"),
	("jmpa@dynegy.com", None),
	("MBD", None),
	(None, None),
])
def test_names_are_read_but_never_guessed(header, name):
	assert full_name(header) == name


def test_addresses_get_the_name_they_are_used_with():
	emails = pd.DataFrame(
		[
		("s..shively@enron.com", "Shively, Hunter S.", "kay.mann@enron.com", "Kay Mann"),
		("S..Shively@enron.com", "Hunter Shively", "jmpa@dynegy.com", "Someone Else"),
		("no.address@enron.com", "John Ale", "a@x.com; b@x.com", "Only One"),
		("no.address@enron.com", "Don Miller", None, None),
		("Hunter.Shively@ENRON.com", "Hunter.Shively@ENRON.com", "pat.unknown@x.com", None),
		],
		columns=["from", "X-From", "to", "X-To"],
	)
	names = known_names(emails)
	assert names == {
		"s..shively@enron.com": "Hunter S. Shively",
		"hunter.shively@enron.com": "Hunter S. Shively",
		"kay.mann@enron.com": "Kay Mann",
	}
	assert person("S..Shively@enron.com", names) == "Hunter S. Shively"
	assert person("jmpa@dynegy.com", names) == "jmpa@dynegy.com"
	assert person(None, names) == "unknown"


def test_interesting_emails_get_their_stories_first():
	good = "I think we should talk about your contract before Friday. " * 20
	emails = pd.DataFrame(
		[
		("wrong clock", "1980-01-01", good, "conversation", "gas", 0.9),
		("short", "2001-01-01", "Thanks, I got it.", "conversation", "gas", 0.9),
		("newsletter", "2001-01-02", good, "newsletter", "gas", 0.9),
		("no person", "2001-01-03", "Prices rose again today. " * 50, "conversation", "gas", 0.9),
		("too long", "2001-01-04", good * 5, "conversation", "gas", 0.9),
		("less typical", "2001-01-05", good, "conversation", "gas", 0.5),
		("most typical", "2001-01-06", good, "conversation", "gas", 0.8),
		("smaller topic", "2001-01-07", good, "conversation", "power", 0.9),
		],
		columns=["message_id", "date", "body", "content_type", "topic_label", "topic_strength"],
	).astype({"date": "datetime64[ns]"})
	order = story_dev.interesting_first(emails)["message_id"].tolist()
	assert order[:3] == ["most typical", "smaller topic", "less typical"]
	assert order[3:] == ["wrong clock", "short", "newsletter", "no person", "too long"]


def test_missing_server_stops_the_run(monkeypatch, tmp_path):

	def refuse(*_, **__):
		raise story_dev.requests.ConnectionError

	monkeypatch.setattr(story_dev.requests, "post", refuse)
	with pytest.raises(SystemExit, match="No llama.cpp server"):
		StoryDevelopment(str(tmp_path)).generate_stories_from_threads(make_emails())
	monkeypatch.setattr(story_dev.requests, "post", lambda *_, **__: ServerAnswer("Loading", 503))
	with pytest.raises(SystemExit, match="still loading"):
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

	def answer(_, json, **__):
		schema = json["response_format"]["json_schema"]["schema"]
		return ServerAnswer(dumps({key: "Text" for key in schema["required"]}))

	monkeypatch.setattr(story_dev.requests, "post", answer)
	saved = StoryDevelopment(str(tmp_path)).develop_story(make_emails(4), limit=1)
	assert {story["style"] for story in saved["threaded_stories"]} == {"factual", "creative"}
	assert len(saved["non_threaded_stories"]) == 2
	assert {row["summary_type"] for row in saved["summaries"]} == {"key_actor", "topic_evolution"}
	assert len(list(tmp_path.iterdir())) == 5


@pytest.fixture
def analyzer(tmp_path):
	"""The analysis without its language models."""
	from summarization_classification import Summarization

	return Summarization(str(tmp_path),
		str(tmp_path / "results"),
		str(tmp_path / "errors"),
		skip=True)


def test_groups_survive_a_lot_of_text(analyzer):
	emails = make_emails(40)
	emails["body"] = ["gas pipeline " * 20000 + "." * 50000, "contract signature " * 20000] * 20
	texts = ["gas pipeline storage", "contract signature friday"] * 20
	groups = analyzer.cluster_emails(emails, (texts, list(range(40))), n_clusters=2)
	assert groups["cluster_labels"].nunique() == 2
	assert "gas" in str(groups["cluster_analysis"])


def test_moods_stay_with_their_emails(analyzer):
	"""Texts are read in order of length, which must not mix up the results."""

	def read(texts, **_):
		return [{
			"label": "NEGATIVE" if "bad" in text else "POSITIVE",
			"score": 0.9
		} for text in texts]

	read.device = SimpleNamespace(type="cpu")
	analyzer.sentiment_analyzer = read
	emails = make_emails(200)
	emails["body"] = [("bad " if i % 3 == 0 else "good ") * (200 - i) for i in range(200)]
	moods = analyzer.analyze_sentiment(emails)["sentiment"]
	assert [mood["label"] == "NEGATIVE" for mood in moods] == [i % 3 == 0 for i in range(200)]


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
