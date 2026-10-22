import pandas as pd

from data_preparation.threading import build_threads


def build(pairs):
	df = pd.DataFrame(pairs, columns=["message_id", "parent_message_id"])
	return build_threads(df).set_index("message_id")


def test_assigns_root_and_depth_along_a_chain():
	threads = build([("root", None), ("child", "root"), ("sibling", "root"),
		("grandchild", "child")])
	assert set(threads["thread_id"]) == {"root"}
	assert threads["thread_depth"].to_dict() == {
		"root": 0,
		"child": 1,
		"sibling": 1,
		"grandchild": 2,
	}


def test_parent_outside_the_dataset_starts_a_new_thread():
	threads = build([("a", "not-in-dataset"), ("b", None)])
	assert threads["thread_id"].to_dict() == {"a": "a", "b": "b"}
	assert (threads["thread_depth"] == 0).all()


def test_cycle_falls_back_to_one_thread_per_message():
	threads = build([("a", "b"), ("b", "a")])
	assert threads["thread_id"].to_dict() == {"a": "a", "b": "b"}
	assert (threads["thread_depth"] == 0).all()
