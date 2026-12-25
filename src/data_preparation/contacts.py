"""Find the address behind names such as "Dasovich, Jeff" or "Jeff Dasovich/NA/Enron"."""
import re
from collections import Counter

import pandas as pd
from loguru import logger

from .utils import as_text

ADDRESS = re.compile(r"[^\s;,<>\[\]\"']+@[\w-]+(?:\.[\w-]+)+")
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def name_key(name):
	"""The first and last name in lowercase, or None if the text isn't a full name."""
	name = re.sub(r"\([^)]*\)|\[[^\]]*\]|<[^>]*>|[\"']", " ", as_text(name))
	name = re.split(r"[/@]|\bsent by:|\bon behalf of\b", name, flags=re.IGNORECASE)[0]
	if "," in name:
		last, first = name.split(",", 1)
		name = f"{first} {last}"
	words = [w for w in re.findall(r"[a-z-]{2,}", name.lower()) if w not in NAME_SUFFIXES]
	return (words[0], words[-1]) if len(words) > 1 else None


def _split_names(names):
	"""Split "Murray, Julia, Hodge, Jeffrey T." or "Kay Mann, Fred Mitro" into names."""
	parts = [part.strip() for part in names.split(",") if part.strip()]
	if len(parts) % 2 == 0 and all(" " not in part for part in parts[::2]):
		return [f"{last}, {first}" for last, first in zip(parts[::2], parts[1::2])]
	return parts


def build_directory(df: pd.DataFrame) -> dict:
	"""
	Map names to addresses, using the main emails, whose headers hold both.

	A name with several addresses gets the most used one, as long as they are at the same
	company. Otherwise it could be two people, so the name is left out.
	"""
	seen = {}
	for row in df[df["type"] == "main"].to_dict("records"):
		pairs = [(row.get("X-From"), row.get("from"))]
		names, addresses = _split_names(as_text(row.get("X-To"))), as_text(
			row.get("to")).split("; ")
		if len(names) == len(addresses):
			pairs += zip(names, addresses)
		for name, address in pairs:
			key, address = name_key(name), as_text(address).lower()
			if key and ADDRESS.fullmatch(address) and key[1] in address.split("@")[0]:
				seen.setdefault(key, Counter())[address] += 1
	directory = {}
	for key, addresses in seen.items():
		companies = {address.split("@")[1] for address in addresses}
		if len(companies) == 1:
			directory[key] = addresses.most_common(1)[0][0]
	return directory


def _resolve(value, directory):
	entries = [entry.strip() for entry in as_text(value).split(";") if entry.strip()]
	return "; ".join(entry if ADDRESS.search(entry) else directory.get(name_key(entry), entry)
		for entry in entries)


def add_addresses(df: pd.DataFrame) -> pd.DataFrame:
	"""
	Replace names in quoted messages with addresses, where the main emails show who it is.

	The original text moves to X-From, X-To and X-cc, as in the headers of main emails.
	"""
	directory = build_directory(df)
	quoted = df["type"] != "main"
	found = 0
	for column, original in (("from", "X-From"), ("to", "X-To"), ("cc", "X-cc")):
		names = df.loc[quoted, column]
		resolved = names.map(lambda value: _resolve(value, directory) or None)
		df.loc[quoted, original] = names
		df.loc[quoted, column] = resolved
		if column == "from":
			found = int((resolved.fillna("") != names.fillna("")).sum())
	logger.info(f"Contacts: {len(directory)} known names, {found} quoted senders got an address")
	return df
