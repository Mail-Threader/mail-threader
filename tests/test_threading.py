from datetime import datetime, timedelta, timezone

import pandas as pd

from data_preparation.threading import build_threads, normalize_subject

START = datetime(2001, 1, 1, tzinfo=timezone.utc)


def build(pairs):
	df = pd.DataFrame(pairs, columns=["message_id", "parent_message_id"])
	return build_threads(df).set_index("message_id")


def build_messages(rows):
	"""rows: (message_id, subject, from, to, days after START)."""
	df = pd.DataFrame(
		[(mid, None, subject, sender, to, START + timedelta(days=days))
		for mid, subject, sender, to, days in rows],
		columns=["message_id", "parent_message_id", "subject", "from", "to", "date"],
	)
	return build_threads(df).set_index("message_id")


def test_assigns_one_thread_and_depth_along_a_chain():
	threads = build([("root", None), ("child", "root"), ("sibling", "root"),
		("grandchild", "child")])
	assert threads["thread_id"].tolist() == [0, 0, 0, 0]
	assert threads["thread_depth"].to_dict() == {
		"root": 0,
		"child": 1,
		"sibling": 1,
		"grandchild": 2,
	}


def test_standalone_messages_have_no_thread():
	threads = build([("a", "not-in-dataset"), ("b", None)])
	assert threads["thread_id"].isna().all()
	assert (threads["thread_depth"] == 0).all()


def test_cycle_is_one_thread_and_terminates():
	threads = build([("a", "b"), ("b", "a")])
	assert threads["thread_id"].nunique() == 1
	assert sorted(threads["thread_depth"]) == [0, 1]


def test_threads_are_numbered_from_the_earliest():
	threads = build_messages([
		("late", "Budget", "erin@x.com", "frank@x.com", 30),
		("late-reply", "Re: Budget", "frank@x.com", "erin@x.com", 31),
		("early", "Party", "gina@x.com", "henry@x.com", 1),
		("early-reply", "RE: Party", "henry@x.com", "gina@x.com", 2),
	])
	assert threads["thread_id"].to_dict() == {
		"late": 1,
		"late-reply": 1,
		"early": 0,
		"early-reply": 0,
	}


def test_same_subject_and_people_close_together_merge():
	threads = build_messages([
		("a", "Gas Contract Review", "alice.jones@enron.com", "bob.smith@enron.com", 0),
		("b", "RE: Gas Contract Review", "Bob Smith", "Alice Jones", 3),
	])
	assert threads["thread_id"].nunique() == 1
	assert threads["thread_id"].notna().all()


def test_reply_without_shared_people_stays_apart():
	threads = build_messages([
		("a", "Meeting", "alice@x.com", "bob@x.com", 0),
		("b", "Re: Meeting", "carol@x.com", "dave@x.com", 1),
	])
	assert threads["thread_id"].isna().all()


def test_reply_long_after_stays_apart():
	threads = build_messages([
		("a", "Meeting", "alice@x.com", "bob@x.com", 0),
		("b", "Re: Meeting", "bob@x.com", "alice@x.com", 60),
	])
	assert threads["thread_id"].isna().all()


def test_repeated_subject_without_replies_stays_apart():
	# Daily newsletter issues share a subject and recipients but are not a conversation.
	threads = build_messages([(f"issue-{day}", "Enron Mentions", "news@x.com", "staff@x.com", day)
		for day in range(5)])
	assert threads["thread_id"].isna().all()


def test_reply_joins_only_the_latest_earlier_message():
	threads = build_messages([
		("monday", "Enron Mentions", "news@x.com", "staff@x.com", 0),
		("tuesday", "Enron Mentions", "news@x.com", "staff@x.com", 1),
		("forward", "FW: Enron Mentions", "staff@x.com", "boss@x.com", 1.5),
	])
	assert pd.isna(threads.loc["monday", "thread_id"])
	assert threads.loc["tuesday", "thread_id"] == threads.loc["forward", "thread_id"]


def test_normalize_subject():
	assert normalize_subject("RE: Fw: FWD:  Gas   Review ") == "gas review"
	assert normalize_subject(None) == ""
