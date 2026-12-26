import argparse
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from sqlalchemy.exc import OperationalError

from database import DatabaseManager
from utils import initialize_nltk, load_processed_df, tidy_emails

STEPS = ["data-prep", "analysis", "vis", "story"]


def parse_arguments():
	parser = argparse.ArgumentParser(description="Enron Email Analysis Pipeline")
	parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Raw email files")
	parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Where results go")
	parser.add_argument(
		"--limit",
		type=int,
		help="Try a step on a part of the data: files for data-prep, emails for analysis, "
		"stories of each kind for story",
	)
	steps = parser.add_mutually_exclusive_group()
	steps.add_argument("--run", choices=STEPS, nargs="+", help="Run only these steps")
	steps.add_argument("--skip", choices=STEPS, nargs="+", help="Run all steps except these")
	return parser.parse_args()


def connect_database():
	"""Connect and create the tables, or return None if there's no database to connect to."""
	db = DatabaseManager()
	try:
		db.create_tables()
	except OperationalError as error:
		logger.warning(f"No database, so results are only saved as files: {error.orig}")
		return None
	return db


def load_latest(directory: Path, prefix: str, step: str) -> pd.DataFrame:
	df = load_processed_df(str(directory), prefix) if directory.exists() else None
	if df is None or df.empty:
		raise SystemExit(f"Nothing found in {directory}. Run the {step} step first.")
	return df


# Each step imports its own code, so that data-prep doesn't have to load the language models.


def run_data_preparation(args, db):
	from data_preparation import DataPreparation

	data_prep = DataPreparation(str(args.data_dir), str(args.output_dir / "processed_data"))
	emails = tidy_emails(data_prep.process_all_emails(limit=args.limit))
	data_prep.save_to_pickle(emails)
	if db:
		db.replace_table("processed_emails", emails)
	return emails


def run_analysis(emails, args, db):
	from summarization_classification import Summarization

	if emails is None:
		emails = tidy_emails(
			load_latest(args.output_dir / "processed_data", "processed_data_", "data-prep"))
	analyzer = Summarization(str(args.output_dir / "processed_data"),
		str(args.output_dir / "analysis_results"))
	results = analyzer.analyze_emails(emails, limit=args.limit)
	if results is None or results.empty:
		raise SystemExit("The analysis found no emails with enough text.")
	analyzer.save_to_pkl(results)
	if db:
		db.replace_table("analysis_results", results)
	return results


def run_visualization(results, args):
	from visualization import Visualization

	Visualization(output_dir=str(args.output_dir / "visualizations")).visualize_all(results)


def run_story_development(results, args, db):
	from story_development import StoryDevelopment

	StoryDevelopment(output_dir=str(args.output_dir / "stories")).develop_story(results,
		limit=args.limit,
		db=db)


def main():
	load_dotenv()
	args = parse_arguments()
	steps = args.run or [step for step in STEPS if step not in (args.skip or [])]
	logger.info(f"Running: {', '.join(step for step in STEPS if step in steps)}")

	db = connect_database()
	emails = results = None

	if "data-prep" in steps:
		emails = run_data_preparation(args, db)
	if "analysis" in steps:
		initialize_nltk()
		results = run_analysis(emails, args, db)
	if results is None and ("vis" in steps or "story" in steps):
		results = load_latest(args.output_dir / "analysis_results", "analysis_results_", "analysis")
	if "vis" in steps:
		run_visualization(results, args)
	if "story" in steps:
		run_story_development(results, args, db)


if __name__ == "__main__":
	main()
