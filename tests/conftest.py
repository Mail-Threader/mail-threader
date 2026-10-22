import sys

sys.path.insert(0, "src")

from pathlib import Path

import pytest

from data_preparation.pipeline import DataPreparation  # noqa: E402

FIXTURE_EMAILS_DIR = Path(__file__).parent / "fixtures" / "emails"


@pytest.fixture(scope="session")
def fixture_emails_dir():
	return str(FIXTURE_EMAILS_DIR)


@pytest.fixture(scope="session")
def processed_fixture_df(tmp_path_factory):
	"""The data-prep output for the synthetic corpus in tests/fixtures/emails."""
	output_dir = tmp_path_factory.mktemp("processed_data")
	dp = DataPreparation(input_dir=str(FIXTURE_EMAILS_DIR), output_dir=str(output_dir), workers=2)
	return dp.process_all_emails()
