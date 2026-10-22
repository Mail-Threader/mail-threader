import numpy as np
import pandas as pd
import pytest

from data_preparation.dedup import fuzzy_dedup

TRADING = ("The quarterly gas trading review covers pipeline capacity in the Houston region, "
	"storage withdrawals during the cold snap, and the revised hedging limits that the "
	"risk committee approved for the west desk.")
PARTY = ("Please remember that the holiday party has moved to the downtown hotel ballroom. "
	"Dinner starts at seven, and the shuttle leaves the Enron building every fifteen minutes "
	"from the Smith Street entrance.")


def make_df(rows):
	return pd.DataFrame(rows, columns=["message_id", "subject", "body"])


def test_marks_the_shorter_near_duplicate():
	df = make_df([
		("a", "Trading review", TRADING),
		("b", "Trading review", TRADING + " Thanks, Bob."),
		("c", "Holiday party", PARTY),
	])
	duplicate_of = fuzzy_dedup(df).set_index("message_id")["duplicate_of"]
	assert duplicate_of["a"] == "b"
	assert pd.isna(duplicate_of["b"])
	assert pd.isna(duplicate_of["c"])


def test_distinct_texts_are_not_marked():
	df = make_df([("a", "Trading review", TRADING), ("c", "Holiday party", PARTY)])
	assert fuzzy_dedup(df)["duplicate_of"].isna().all()


def test_texts_under_200_chars_are_not_compared():
	df = make_df([("a", "Lunch", "Noon works."), ("b", "Lunch", "Noon works.")])
	assert fuzzy_dedup(df)["duplicate_of"].isna().all()


@pytest.mark.xfail(raises=AttributeError,
	strict=True,
	reason="NaN subjects (pandas 3, or data loaded from JSON) crash on .strip()")
def test_handles_nan_subjects():
	df = make_df([("a", np.nan, TRADING), ("b", np.nan, TRADING + " Thanks, Bob.")])
	fuzzy_dedup(df)
