import json
import os
import re
from collections import Counter
from datetime import datetime
from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd
import requests
from loguru import logger
from tqdm import tqdm

from utils import custom_stop_words

from .people import EMAIL_ADDRESS, full_name, known_names, person

DEFAULT_SERVER = "http://127.0.0.1:8080"

# What fits in the 8,192 tokens the server has per request: long emails and threads are cut.
MAX_EMAIL_LENGTH = 3000
MAX_EMAILS_PER_STORY = 8
MAX_ANSWER_TOKENS = 1024

# Emails that are worth a story of their own: long enough to say something, short enough to be
# read completely, and written by a person to a person.
MIN_STORY_LENGTH = 800
PERSONAL_WORDS = r"(?i)\b(?:i|we|you|my|our|your)\b"
MIN_PERSONAL_SHARE = 0.05
EARLIEST_REAL_DATE = "1985-01-01"  # Some computers' clocks were wrong and say 1980

STYLES = {
	"factual": {
	"temperature":
	0.2,
	"instructions":
	("Write a concise, factual account of these emails. Use only what they say: the "
	"events, decisions and people. Don't add details or guess.")
	},
	"creative": {
	"temperature":
	0.5,
	"instructions":
	("Write a compelling, creative story based on these emails. You can add creative "
	"details, but stay true to what happened.")
	},
}


def first_recipients(recipients, names: dict[str, str], count=3) -> str:
	"""The first few recipients, so that a long list doesn't end up in the story."""
	if not isinstance(recipients, str):
		return "unknown"
	people = [person(entry, names) for entry in recipients.split(";") if entry.strip()]
	others = len(people) - count
	return "; ".join(people[:count]) + (f" and {others} others" if others > 0 else "")


def houston_time(date) -> str:
	"""A date as people at Enron saw it. Evening emails already have the next day's date in UTC."""
	if pd.isna(date):
		return "unknown"
	return f"{date.tz_localize('UTC').tz_convert('America/Chicago'):%A, %d %B %Y, %H:%M}"


def interesting_first(singles: pd.DataFrame) -> pd.DataFrame:
	"""
	Put the emails that are worth a story first, the most typical one of each topic before the
	second of any. Larger topics come first. The other emails follow by date.
	"""
	body = singles["body"]
	personal = body.str.count(PERSONAL_WORDS) / body.str.split().str.len().clip(lower=1)
	worth_it = (body.str.len().between(MIN_STORY_LENGTH, MAX_EMAIL_LENGTH)
		& (personal >= MIN_PERSONAL_SHARE) & (singles["date"] >= EARLIEST_REAL_DATE)
		& (singles["content_type"] == "conversation") & singles["topic_label"].notna())
	topics = singles["topic_label"].map(singles["topic_label"].value_counts())
	good = singles[worth_it].assign(topic_size=topics[worth_it])
	good = good.sort_values(["topic_strength", "date"], ascending=[False, True])
	good = good.assign(place=good.groupby("topic_label").cumcount())
	good = good.sort_values(["place", "topic_size", "topic_label"], ascending=[True, False, True])
	return pd.concat([good.drop(columns=["topic_size", "place"]), singles[~worth_it]])


class StoryDevelopment:
	"""
	Author - Siddhant Dalvi
	Writes stories about conversations and single emails, and summaries of the most active people,
	the busiest days and the largest topics, with a local model served by llama.cpp.
	"""

	def __init__(self, output_dir="./stories/", server: Optional[str] = None):
		self.output_dir = output_dir
		self.server = (server or os.getenv("LLAMA_SERVER_URL") or DEFAULT_SERVER).rstrip("/")
		os.makedirs(output_dir, exist_ok=True)

	def _ask(self, prompt: str, keys: list[str], temperature: float) -> Optional[dict]:
		"""Ask the model for a JSON object with these text keys. None if the answer is unusable."""
		schema = {
			"type": "object",
			"properties": {
			key: {
			"type": "string"
			}
			for key in keys
			},
			"required": keys,
			"additionalProperties": False,
		}
		try:
			response = requests.post(
				f"{self.server}/v1/chat/completions",
				json={
				"messages": [{
				"role": "user",
				"content": prompt
				}],
				"temperature": temperature,
				"max_tokens": MAX_ANSWER_TOKENS,
				"response_format": {
				"type": "json_schema",
				"json_schema": {
				"name": "answer",
				"schema": schema
				}
				},
				# Models that think first would use up the tokens before they answer
				"chat_template_kwargs": {
				"enable_thinking": False
				},
				},
				timeout=600,
			)
		except requests.ConnectionError:
			raise SystemExit(
				f"No llama.cpp server at {self.server}. The README shows how to start it.")
		if response.status_code == 503:
			raise SystemExit(
				"The llama.cpp server is still loading its model. Try again in a minute.")
		if not response.ok:
			logger.warning(f"Skipping an email the model couldn't handle: {response.text[:200]}")
			return None
		try:
			answer = json.loads(response.json()["choices"][0]["message"]["content"])
		except (KeyError, TypeError, ValueError) as error:
			logger.warning(f"Skipping an unusable answer: {error}")
			return None
		if not isinstance(answer, dict) or not all(
			isinstance(answer.get(key), str) and answer[key].strip() for key in keys):
			logger.warning("Skipping an incomplete answer")
			return None
		return {key: answer[key].strip() for key in keys}

	def _write_story(self, emails: pd.DataFrame, names: dict[str, str],
		style: str) -> Optional[dict]:
		emails_read = emails.head(MAX_EMAILS_PER_STORY)
		texts = [
			f"EMAIL {number} of {len(emails_read)}\n"
			f"Written by: {full_name(email.get('X-From')) or person(email['from'], names)}\n"
			f"Sent to: {first_recipients(email['to'], names)}\nSent: {houston_time(email['date'])}\n"
			f"Subject: {email['subject']}\n\n{str(email['body'])[:MAX_EMAIL_LENGTH]}"
			for number, (_, email) in enumerate(emails_read.iterrows(), 1)
		]
		# The instructions come last, because small models forget them over long emails.
		prompt = ("\n\n---\n\n".join(texts) + f"\n\n---\n\n{STYLES[style]['instructions']} "
			"Name the person in 'Written by' as the one who wrote an email, and nobody else. People "
			"who only receive an email or are mentioned in it didn't write it. If a full name isn't "
			"given, use the name as it's written. Answer with a JSON object that has a short 'title' "
			"and the 'story'.")
		answer = self._ask(prompt, ["title", "story"], STYLES[style]["temperature"])
		if answer is None:
			return None
		return {
			**answer,
			"related_emails": emails["message_id"].tolist(),
			"email_count": len(emails),
			"style": style,
		}

	def generate_stories_from_threads(self, df: pd.DataFrame, limit=None, style="factual"):
		"""Write one story per conversation, longest conversations first."""
		threads = df.dropna(subset=["thread_id"])
		thread_ids = threads["thread_id"].value_counts(sort=True).head(limit or len(threads)).index
		names = known_names(df)
		stories = []
		for thread_id in tqdm(thread_ids, desc=f"Writing {style} conversation stories"):
			story = self._write_story(threads[threads["thread_id"] == thread_id], names, style)
			if story:
				stories.append({"thread_id": int(thread_id), **story})
		return stories

	def generate_non_threaded_stories(self, df: pd.DataFrame, limit=None, style="factual"):
		"""Write one story per email that isn't part of a conversation, interesting ones first."""
		names = known_names(df)
		singles = interesting_first(df[df["thread_id"].isna()])
		singles = singles.head(limit or len(singles))
		stories = []
		for position in tqdm(range(len(singles)), desc=f"Writing {style} single-email stories"):
			email = singles.iloc[[position]]
			story = self._write_story(email, names, style)
			if story:
				stories.append({"message_id": email["message_id"].iloc[0], **story})
		return stories

	@staticmethod
	def identify_key_actors(df: pd.DataFrame, top_n=5) -> dict[str, dict]:
		"""Find the people with the most emails, and their place in the email network."""
		sent, received, edges = Counter(), Counter(), Counter()
		for sender, recipients in zip(df["from"].fillna(""), df["to"].fillna("")):
			for address in re.findall(EMAIL_ADDRESS, sender):
				sent[address] += 1
				for recipient in re.findall(EMAIL_ADDRESS, recipients):
					received[recipient] += 1
					edges[(address, recipient)] += 1

		graph = nx.DiGraph()
		graph.add_nodes_from(sent)
		graph.add_weighted_edges_from((a, b, weight) for (a, b), weight in edges.items())
		if not graph:
			return {}
		pagerank = nx.pagerank(graph)
		return {
			address: {
			"sent": sent[address],
			"received": received[address],
			"total": total,
			"contacts": len(set(graph.predecessors(address)) | set(graph.successors(address))),
			"pagerank": round(pagerank[address], 4),
			}
			for address, total in (sent + received).most_common(top_n)
		}

	@staticmethod
	def detect_significant_events(df: pd.DataFrame, top_n=5) -> list[dict]:
		"""Find days with far more emails than the 28 days with emails before them."""
		daily = df.dropna(subset=["date"]).groupby(df["date"].dt.normalize()).size()
		before = daily.shift(1).rolling(28, min_periods=7)
		deviation = (daily - before.mean()) / before.std().replace(0, np.nan)
		return [{
			"date": day.strftime("%Y-%m-%d"),
			"email_count": int(daily[day]),
			"usual_count": round(float(before.mean()[day]), 1),
			"deviation": round(float(deviation[day]), 1),
		} for day in deviation[deviation > 2].nlargest(top_n).index]

	@staticmethod
	def track_topics_over_time(df: pd.DataFrame, top_n=5) -> list[dict]:
		"""Follow the largest topics month by month."""
		dated = df.dropna(subset=["topic_label", "date"])
		topics = []
		for label in dated["topic_label"].value_counts().head(top_n).index:
			months = dated.loc[dated["topic_label"] == label, "date"].dt.to_period("M")
			counts = months.value_counts().sort_index()
			counts = counts.reindex(pd.period_range(counts.index[0], counts.index[-1], freq="M"),
				fill_value=0)
			slope = np.polyfit(range(len(counts)), counts, 1)[0] if len(counts) > 1 else 0
			topics.append({
				"label":
				label,
				"keywords":
				label.split("_"),
				"trend":
				"increasing" if slope > 0.1 else "decreasing" if slope < -0.1 else "stable",
				"peak_period":
				str(counts.idxmax()),
				"peak_count":
				int(counts.max()),
				"email_count":
				int(counts.sum()),
			})
		return topics

	@staticmethod
	def _common_words(emails: pd.DataFrame, count=15) -> list[str]:
		words = re.findall(r"[a-z]{4,}", " ".join(emails["body"].fillna("")).lower())
		return [
			word for word, _ in Counter(word for word in words
			if word not in custom_stop_words).most_common(count)
		]

	def generate_summaries(self, df: pd.DataFrame) -> list[dict]:
		"""Summarize the most active people, the busiest days and the largest topics."""
		names = known_names(df)
		subjects = []
		for actor, metrics in self.identify_key_actors(df).items():
			emails = df[df["from"].fillna("").str.contains(actor, regex=False)]
			name = person(actor, names)
			facts = {"person": name, **metrics}
			subjects.append(("key_actor", actor, f"The Story of {name}", facts, emails))
		for event in self.detect_significant_events(df):
			emails = df[df["date"].dt.strftime("%Y-%m-%d") == event["date"]]
			subjects.append(
				("significant_event", event["date"], f"A Busy Day: {event['date']}", event, emails))
		for topic in self.track_topics_over_time(df):
			emails = df[df["topic_label"] == topic["label"]]
			title = f"Topic: {', '.join(topic['keywords'])}"
			subjects.append(("topic_evolution", topic["label"], title, topic, emails))

		summaries = []
		for kind, original_id, title, facts, emails in tqdm(subjects, desc="Writing summaries"):
			examples = emails["subject"].dropna().drop_duplicates().head(8).tolist()
			prompt = ("Summarize what these figures from an email archive show, in one short "
				"paragraph. Use only the figures, words and subjects given, and don't guess. Answer "
				"with a JSON object that has a 'summary'.\n\n"
				f"Figures: {json.dumps(facts)}\n"
				f"Common words: {', '.join(self._common_words(emails))}\n"
				f"Some subjects: {json.dumps(examples)}")
			answer = self._ask(prompt, ["summary"], 0.2)
			if answer:
				summaries.append({
					"summary_id": f"{kind}:{original_id}",
					"original_id": original_id,
					"summary_title": title,
					"summary_content": answer["summary"],
					"summary_type": kind,
					"summary_metadata": {
					**facts, "related_emails": emails["message_id"].tolist()
					},
				})
		return summaries

	def _save(self, name: str, rows: list[dict]):
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		path = os.path.join(self.output_dir, f"{name}_{timestamp}.json")
		with open(path, "w", encoding="utf-8") as file:
			json.dump(rows, file, ensure_ascii=False, indent=2)
		logger.info(f"Saved {len(rows)} rows to {path}")

	def develop_story(self, analysis_results: pd.DataFrame, limit: Optional[int] = None, db=None):
		"""
		Write all summaries and stories from the analysis results. Each kind is saved as soon as
		it's done.

		Args:
			analysis_results (pd.DataFrame): The analysis step's results
			limit (int, optional): Write at most this many stories of each kind
			db (DatabaseManager, optional): Where to save them, besides the output folder
		"""
		# Near-duplicates and empty emails would only repeat a story or give the model nothing.
		df = analysis_results[analysis_results["duplicate_of"].isna()
			& analysis_results["body"].notna()]
		df = df.sort_values("date")
		logger.info(f"Writing from {len(df)} emails, with the model at {self.server}")

		jobs = [("summaries", self.generate_summaries, {})]
		for style in STYLES:
			jobs += [
				("threaded_stories", self.generate_stories_from_threads, {
				"limit": limit,
				"style": style
				}),
				("non_threaded_stories", self.generate_non_threaded_stories, {
				"limit": limit,
				"style": style
				}),
			]
		saved: dict[str, list[dict]] = {}
		for table, write, options in jobs:
			rows = write(df, **options)
			if not rows:
				continue
			self._save("_".join([table, *([options["style"]] if options else [])]), rows)
			saved[table] = saved.get(table, []) + rows
			if db:
				db.replace_table(table, pd.DataFrame(saved[table]))
		return saved
