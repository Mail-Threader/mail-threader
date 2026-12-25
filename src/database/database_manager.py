import os
from pathlib import Path

import pandas as pd
from loguru import logger
from sqlalchemy import URL, create_engine, inspect, make_url, text
from sqlalchemy.dialects.postgresql import JSONB

SCHEMA_PATH = Path(__file__).with_name("database_schema_config.sql")


def database_url() -> str | URL:
	"""The database from DATABASE_URL, or from the separate DB_* settings."""
	return os.getenv("DATABASE_URL") or URL.create(
		"postgresql",
		username=os.getenv("DB_USER", "postgres"),
		password=os.getenv("DB_PASSWORD", "password"),
		host=os.getenv("DB_HOST", "localhost"),
		port=int(os.getenv("DB_PORT", "5432")),
		database=os.getenv("DB_NAME", "mail_threader"),
	)


class DatabaseManager:
	"""Creates the pipeline's tables and saves each step's results into them."""

	def __init__(self, url: URL | str | None = None):
		# Name the driver, because addresses are usually written as postgresql:// or postgres://
		address = make_url(url or database_url()).set(drivername="postgresql+psycopg2")
		self.engine = create_engine(address)

	def create_tables(self):
		"""Create any table that doesn't exist yet."""
		with self.engine.begin() as connection:
			connection.exec_driver_sql(SCHEMA_PATH.read_text())

	def replace_table(self, table: str, df: pd.DataFrame):
		"""
		Replace a table's rows with a DataFrame, using the columns the table has.

		Both happen in one transaction: if saving fails, the old rows stay.
		"""
		columns = {column["name"]: column for column in inspect(self.engine).get_columns(table)}
		missing = [
			name for name, column in columns.items()
			if name not in df.columns and not column["nullable"]
		]
		if missing:
			raise ValueError(f"No {', '.join(missing)} to save in {table}")

		rows = df[[name for name in columns if name in df.columns]]
		json_columns = {
			name: JSONB(none_as_null=True)
			for name in rows.columns if isinstance(columns[name]["type"], JSONB)
		}
		with self.engine.begin() as connection:
			connection.execute(text(f'DELETE FROM "{table}"'))
			rows.to_sql(table,
				connection,
				if_exists="append",
				index=False,
				dtype=json_columns,
				chunksize=1000)
		logger.info(f"Saved {len(rows)} rows to {table}")

	def insert_from_dataframe(self, df: pd.DataFrame, table_name: str, columns: list[str]):
		"""Save only the given columns. Used by data_preparation."""
		self.replace_table(table_name, df[columns])
