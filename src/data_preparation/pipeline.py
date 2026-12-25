import os
import time
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import Optional
from tqdm import tqdm
import pandas as pd
from loguru import logger

from . import extractor
from . import threading
from . import classifier
from . import contacts
from . import dedup
from utils import load_processed_df

COLUMNS = [
	"message_id",
	"parent_message_id",
	"main_id",
	"filename",
	"type",
	"date",
	"from",
	"to",
	"cc",
	"X-From",
	"X-To",
	"X-cc",
	"subject",
	"body",
	"has_body",
	"is_html",
]
OUTPUT_COLUMNS = COLUMNS + ["duplicate_of", "thread_id", "thread_depth", "content_type"]


def _worker(files_batch):
	results = []
	for file_path in files_batch:
		filename = os.path.basename(file_path)
		try:
			with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
				raw_text = f.read()
		except Exception:
			continue
		emails = extractor.extract_all_emails(raw_text)
		for email_item in emails:
			if email_item.get("from") or email_item.get("to") or email_item.get("subject"):
				email_item["filename"] = filename
				results.append(email_item)
	return results


class DataPreparation:

	def __init__(self, input_dir="./data/", output_dir="./processed_data/", workers=None):
		self.input_dir = input_dir
		self.output_dir = output_dir
		self.workers = workers or os.cpu_count()
		if not os.path.exists(output_dir):
			os.makedirs(output_dir)

	def process_all_emails(self, limit: Optional[int] = None):
		all_files = []
		for root, _dirs, files in os.walk(self.input_dir):
			for fname in files:
				if not fname.startswith("."):  # .DS_Store and the like
					all_files.append(os.path.join(root, fname))
		all_files.sort()

		if limit:
			all_files = all_files[:limit]

		total_files = len(all_files)
		logger.info(f"Looking for files in: {os.path.join(self.input_dir)}")
		logger.info(f"Found {total_files} files, processing with {self.workers} workers")
		if not total_files:
			logger.warning("No email files found; returning an empty DataFrame.")
			return pd.DataFrame(columns=OUTPUT_COLUMNS)

		n_workers = min(self.workers, total_files)
		chunk_size = math.ceil(total_files / n_workers)
		chunks = [all_files[i:i + chunk_size] for i in range(0, total_files, chunk_size)]

		chunk_results_by_index = {}
		start_time = time.time()
		main_count = 0
		original_count = 0
		forwarded_count = 0
		total_emails = 0

		with ProcessPoolExecutor(max_workers=n_workers) as executor:
			futures = {executor.submit(_worker, chunk): i for i, chunk in enumerate(chunks)}
			with tqdm(total=total_files, desc="Processing emails") as pbar:
				for future in as_completed(futures):
					chunk_results = future.result()
					chunk_results_by_index[futures[future]] = chunk_results
					for email_item in chunk_results:
						total_emails += 1
						t = email_item.get("type")
						if t == "original":
							original_count += 1
						elif t == "forwarded":
							forwarded_count += 1
						elif t == "main":
							main_count += 1
					pbar.set_postfix({
						"Total": total_emails,
						"Orig": original_count,
						"Fwd": forwarded_count,
						"Main": main_count
					})
					pbar.update(len(chunks[futures[future]]))

		end_time = time.time()
		elapsed = end_time - start_time
		logger.info(f"\nDone! Total emails: {total_emails}")
		logger.info(
			f"  Original: {original_count}, Forwarded: {forwarded_count}, Main: {main_count}")
		logger.info(f"Time elapsed: {elapsed:.2f} seconds")

		# Keep file order whatever order the workers finish in, so runs are reproducible.
		all_results = [
			email_item for i in range(len(chunks)) for email_item in chunk_results_by_index[i]
		]
		data = {key: [] for key in COLUMNS}
		for email_item in all_results:
			for key in data:
				value = email_item.get(key)
				data[key].append(value if value not in (None, "") else None)

		df = pd.DataFrame(data)
		df["date"] = pd.to_datetime(df["date"], utc=True)
		# Copies of an email can have different line breaks
		compared = df.assign(body=df["body"].str.split().str.join(" "))
		df = df[~compared.duplicated(
			subset=["date", "from", "X-From", "X-To", "to", "subject", "cc", "X-cc", "body"],
			keep="first",
		)]
		df = df.sort_values(by="date", kind="stable", na_position="last").reset_index(drop=True)
		df = contacts.add_addresses(df)
		df = dedup.fuzzy_dedup(df, threshold=0.90)
		df = threading.build_threads(df)
		df = classifier.classify_all(df)
		return df

	def save_to_json(self, df):
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		output_path = os.path.join(self.output_dir, f"processed_data_{timestamp}.json")
		df.to_json(output_path, orient="records", indent=2, force_ascii=False, date_format="iso")
		logger.info(f"\nSaved {len(df)} rows to {output_path}")

	def save_to_pickle(self, df: pd.DataFrame):
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		output_path = os.path.join(self.output_dir, f"processed_data_{timestamp}.pkl")
		df.to_pickle(output_path)
		logger.info(f"\nSaved {len(df)} cleaned emails to {output_path}")

	def save_to_csv(self, df: pd.DataFrame):
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		output_path = os.path.join(self.output_dir, f"processed_data_{timestamp}.csv")
		df.to_csv(output_path, index=False)
		logger.info(f"\nSaved {len(df)} rows to {output_path}")

	def save_to_database(self, df: pd.DataFrame, db):
		if df is None or df.empty:
			logger.warning("DataFrame is empty. Skipping database save.")
			return
		if db is None:
			logger.error("Database connection is not provided. Skipping database save.")
			return
		try:
			table_name = "processed_emails"
			columns = [
				"message_id", "main_id", "filename", "type", "date", "from", "to", "subject", "body"
			]
			db.insert_from_dataframe(df, table_name, columns=columns)
			logger.info(f"Successfully saved {len(df)} rows to database table '{table_name}'")
		except Exception as e:
			logger.error(f"Error saving DataFrame to database: {e}")

	def load_data(self):
		return load_processed_df(self.output_dir, "processed_data_")
