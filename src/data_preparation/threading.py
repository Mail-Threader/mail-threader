import re
from datetime import timedelta

import pandas as pd
from loguru import logger

from .utils import as_text

SUBJECT_PREFIX = re.compile(r"^\s*((re|fw|fwd|aw|wg|sv|vs|tr)(\[\d+\])?\s*:\s*)+", re.IGNORECASE)
# Words in nearly every name or address field, which say nothing about who took part.
PARTICIPANT_STOP_WORDS = {"enron", "the", "and"}
PARTICIPANT_FIELDS = ("from", "to", "cc", "X-From", "X-To", "X-cc")
MERGE_WINDOW = timedelta(days=14)


def normalize_subject(subject):
	"""Lowercase a subject and strip reply and forward prefixes such as "RE: Fw:"."""
	subject = re.sub(r"=(09|20)", " ", as_text(subject))  # stray quoted-printable codes
	return re.sub(r"\s+", " ", SUBJECT_PREFIX.sub("", subject)).strip().lower()


def is_reply_subject(subject):
	return bool(SUBJECT_PREFIX.match(re.sub(r"=(09|20)", " ", as_text(subject))))


def participant_words(row):
	"""Name words for everyone in a message's address fields, from both addresses and names."""
	words = set()
	for field in PARTICIPANT_FIELDS:
		text = as_text(row.get(field)).lower()
		text = re.sub(r"@[\w.-]+", " ", text)  # keep the local part of addresses only
		text = re.sub(r"/[^\s,;]*", " ", text)  # Lotus Notes paths such as /HOU/ECT
		words.update(w for w in re.findall(r"[a-z]{3,}", text) if w not in PARTICIPANT_STOP_WORDS)
	return words


def _find(groups, i):
	while groups[i] != i:
		groups[i] = groups[groups[i]]
		i = groups[i]
	return i


def _union(groups, a, b):
	groups[_find(groups, a)] = _find(groups, b)


def _reply_depths(parents):
	"""Depth of each message below the root of its reply chain; cycles are cut where found."""
	depths = [None] * len(parents)
	for start in range(len(parents)):
		path, seen, node = [], set(), start
		while node is not None and depths[node] is None and node not in seen:
			seen.add(node)
			path.append(node)
			node = parents[node]
		depth = depths[node] if node is not None and node not in seen else -1
		for node in reversed(path):
			depth += 1
			depths[node] = depth
	return depths


def build_threads(df: pd.DataFrame, merge_window: timedelta = MERGE_WINDOW) -> pd.DataFrame:
	"""Group messages into conversations.

	Messages are first joined along their reply chains (parent_message_id). A chain that is a
	reply or forward (it quotes other messages or has a Re:/Fw: subject) is then joined to the
	latest earlier chain with the same subject, a participant in common, and no more than
	merge_window between them. Chains that are neither, such as each issue of a newsletter, only
	ever receive replies, so repeated subjects do not merge on their own.

	Adds thread_id, numbered from the earliest conversation and left empty for messages that are
	not part of one, and thread_depth, the number of replies or forwards above the chain's root.
	"""
	df = df.reset_index(drop=True)
	position = {mid: i for i, mid in enumerate(df["message_id"]) if isinstance(mid, str)}
	parents = [
		position.get(pid) if isinstance(pid, str) else None for pid in df["parent_message_id"]
	]
	dates = pd.to_datetime(df["date"], utc=True) if "date" in df else pd.Series(pd.NaT, df.index)

	groups = list(range(len(df)))
	for i, parent in enumerate(parents):
		if parent is not None:
			_union(groups, i, parent)
	chain_of = [_find(groups, i) for i in range(len(df))]

	chains = {}
	for i, row in enumerate(df.to_dict("records")):
		chain = chains.setdefault(chain_of[i], {
			"subjects": set(),
			"words": set(),
			"dates": [],
			"size": 0,
			"reply": False
		})
		subject = normalize_subject(row.get("subject"))
		if subject:
			chain["subjects"].add(subject)
		chain["size"] += 1
		chain["reply"] |= is_reply_subject(row.get("subject"))
		chain["words"] |= participant_words(row)
		if not pd.isna(dates[i]):
			chain["dates"].append(dates[i])

	by_subject = {}
	for root, chain in chains.items():
		if chain["dates"]:
			chain["start"], chain["end"] = min(chain["dates"]), max(chain["dates"])
			for subject in chain["subjects"]:
				by_subject.setdefault(subject, []).append(root)

	merges = 0
	for roots in by_subject.values():
		roots.sort(key=lambda root: chains[root]["start"])
		for n, b in enumerate(roots):
			cb = chains[b]
			if not (cb["reply"] or cb["size"] > 1):
				continue
			for a in reversed(roots[:n]):
				ca = chains[a]
				if cb["start"] - ca["end"] > merge_window:
					continue
				if ca["words"] & cb["words"]:
					if _find(groups, a) != _find(groups, b):
						_union(groups, a, b)
						merges += 1
					break

	members = {}
	for i in range(len(df)):
		members.setdefault(_find(groups, i), []).append(i)
	threads = [rows for rows in members.values() if len(rows) > 1]
	threads.sort(key=lambda rows: (min((dates[i] for i in rows if not pd.isna(dates[i])),
		default=pd.Timestamp.max.tz_localize("UTC")), rows[0]))

	thread_id = pd.Series(pd.NA, index=df.index, dtype="Int64")
	for number, rows in enumerate(threads):
		thread_id[rows] = number
	df["thread_id"] = thread_id
	df["thread_depth"] = _reply_depths(parents)

	logger.info(f"Threads: {len(threads)} conversations covering {thread_id.notna().sum()} emails "
		f"({merges} merged by subject), {thread_id.isna().sum()} standalone emails")
	return df
