import pandas as pd
import pytest

from data_preparation.contacts import add_addresses, name_key


@pytest.mark.parametrize("name", [
	"Dasovich, Jeff", "Jeff Dasovich", "Jeff P Dasovich/NA/Enron", "Jeff Dasovich@EES",
	"Dasovich, Jeff (Legal)", "Dasovich Jr., Jeff", "Jeff Dasovich Sent by: Ann Hill"
])
def test_name_key_ignores_how_a_name_is_written(name):
	assert name_key(name) == ("jeff", "dasovich")


@pytest.mark.parametrize("name", ["Jeff", "", None])
def test_name_key_needs_a_full_name(name):
	assert name_key(name) is None


def emails(mains, quoted):
	columns = ["type", "from", "X-From", "to", "X-To", "cc", "X-cc"]
	rows = [["main", *main, None, None] for main in mains]
	rows += [["original", name, None, to, None, None, None] for name, to in quoted]
	return pd.DataFrame(rows, columns=columns)


def test_quoted_names_get_the_address_from_the_main_emails():
	df = add_addresses(
		emails([("jeff.dasovich@enron.com", "Dasovich, Jeff", "kay.mann@enron.com", "Mann, Kay")],
		[("Jeff Dasovich", "Mann, Kay; Unknown, Ann")]))
	quoted = df.iloc[-1]
	assert quoted["from"] == "jeff.dasovich@enron.com"
	assert quoted["X-From"] == "Jeff Dasovich"
	assert quoted["to"] == "kay.mann@enron.com; Unknown, Ann"


def test_most_used_address_wins_within_a_company():
	mains = [("j..doe@enron.com", "Doe, Jane", None, None)] * 2
	mains += [("jane.doe@enron.com", "Doe, Jane", None, None)]
	assert add_addresses(emails(mains, [("Jane Doe", None)])).iloc[-1]["from"] == "j..doe@enron.com"


def test_name_used_at_two_companies_stays_a_name():
	mains = [("jane.doe@enron.com", "Doe, Jane", None, None),
		("jdoe@x.com", "Jane Doe", None, None)]
	assert add_addresses(emails(mains, [("Jane Doe", None)])).iloc[-1]["from"] == "Jane Doe"


def test_main_emails_are_left_alone():
	mains = [("Jeff Dasovich", "Dasovich, Jeff", None, None),
		("jeff.dasovich@enron.com", "Dasovich, Jeff", None, None)]
	assert add_addresses(emails(mains, []))["from"].tolist() == [main[0] for main in mains]
