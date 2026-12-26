"""Real names for the people in the emails, instead of addresses such as "s..shively@enron.com"."""
import re
from collections import Counter
from typing import Optional

import pandas as pd

EMAIL_ADDRESS = r"[\w\.-]+@[\w\.-]+"


def full_name(text) -> Optional[str]:
	"""
	"Hunter S. Shively" from "Shively, Hunter S.", "Kay Mann" from "Kay Mann/HOU/ECT@ECT".

	None if the text doesn't hold a first and a last name. A name is never guessed from an address.
	"""
	if not isinstance(text, str):
		return None
	text = re.sub(r"<[^>]*>|\([^)]*\)|\[[^\]]*\]|\"|\s-\s.*", " ", text)
	text = re.split(r"[/@;]|\bon behalf of\b|\bsent by\b|\breply-to\b", text,
		flags=re.IGNORECASE)[0]
	if "," in text:
		last, first = text.split(",", 1)
		text = f"{first} {last}"
	words = [word.strip("'") for word in text.split() if re.search(r"[A-Za-z]", word)]
	return " ".join(words) if len(words) > 1 and re.search(r"[A-Za-z]{2}", words[-1]) else None


def _first_and_last(name: str) -> tuple[str, str]:
	words = name.lower().split()
	return words[0], words[-1]


def _recipient_names(row: dict):
	"""Pairs of address and name from an email's recipients, where both lists match up."""
	addresses, headers = str(row.get("to")).split(";"), str(row.get("X-To")).split(";")
	if len(addresses) != len(headers):
		return
	for address, header in zip(addresses, headers):
		name = full_name(header)
		# The lists can be in a different order, so the last name has to be in the address.
		if name and name.split()[-1].lower() in address.split("@")[0].lower():
			yield address, name


def known_names(df: pd.DataFrame) -> dict[str, str]:
	"""
	Map addresses to the name they are used with most.

	Some addresses were shared by many people. They have no such name and are left out.
	"""
	seen: dict[str, Counter] = {}
	for row in df.to_dict("records"):
		for value, name in [(row["from"], full_name(row.get("X-From"))), *_recipient_names(row)]:
			address = re.search(EMAIL_ADDRESS, str(value))
			if address and name:
				seen.setdefault(address[0].lower(), Counter())[name] += 1
	names = {}
	for address, counts in seen.items():
		name, count = counts.most_common(1)[0]
		# "Kim Ward" and "Kim S. Ward" are one person.
		same = sum(times for variant, times in counts.items()
			if _first_and_last(variant) == _first_and_last(name))
		if same > counts.total() / 2:
			names[address] = name

	# "kim.ward@enron.com" spells out a name. It counts if another address confirms it.
	spelled = {_first_and_last(name): name for name in names.values()}
	for value in pd.concat([df["from"], df["to"]]).dropna().unique():
		for address in re.findall(EMAIL_ADDRESS, value.lower()):
			name = spelled.get(tuple(address.split("@")[0].split(".")))
			if name and address not in seen:
				names[address] = name
	return names


def person(value, names: dict[str, str]) -> str:
	"""The name behind a sender or recipient, or the text as it is if nobody knows it."""
	if not isinstance(value, str) or not value.strip():
		return "unknown"
	address = re.search(EMAIL_ADDRESS, value)
	return (address and names.get(address[0].lower())) or full_name(value) or value.strip()
