# Enron Email Analysis Pipeline

A comprehensive pipeline for analyzing the Enron email dataset — from raw text extraction to story development and visualization. Includes a modular Python backend and a Next.js interactive dashboard.

## Project Structure

```
src/
  data_preparation/        Email extraction, cleaning, threading, dedup
    pipeline.py            Orchestrator (parallel processing)
    parser.py              Header parsing, MIME decode, address extraction
    cleaner.py             Body cleaning (QP, HTML, quoting)
    extractor.py           Message split (main/forwarded/original)
    contacts.py            Email addresses for the names in quoted messages
    utils.py               Date parsing (to UTC), X500 DN stripping
    dedup.py               TF-IDF fuzzy duplicate detection
    threading.py           Conversation threading (reply chains, then subject merge)
    classifier.py          Heuristic content-type tagging
  summarization_classification/  Topics, clusters, names, sentiment, threads
  visualization/           Charts, saved as images
  story_development/       Stories and summaries, written by a local model
  database/                PostgreSQL tables and saving
  utils/
  main.py                  CLI entry point

frontend/                  Next.js web application
  app/                     Pages and layouts
  components/              React components (shadcn/ui)
  db/                      The tables the website reads

tests/                     Test suite
  test_parser.py
  test_cleaner.py
  test_extractor.py
  test_pipeline.py
  test_steps.py            Database, stories and events
  test_utils.py

data/                      Raw Enron .txt files (gitignored)
output/                    Generated results (gitignored)
```

## Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- PostgreSQL (for the website)
- Node.js 20+ and [pnpm](https://pnpm.io) (for the website)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (only for stories and summaries)

## Quick Start

```bash
# Clone and enter
git clone https://github.com/Mail-Threader/mail-threader.git
cd mail-threader

# Create virtual environment
uv venv --python 3.12
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -r requirements.txt

# Point the pipeline at an existing, empty PostgreSQL database
createdb mail_threader
cp .env.example .env       # then edit DATABASE_URL

# Put the Enron .txt files in data/, then try the first three steps on 200 emails
python src/main.py --run data-prep
python src/main.py --run analysis vis --limit 200
```

The first analysis downloads two language models, about 5 GB.

> **Note**: `uv` is the recommended package manager. If using pip, replace `uv pip` with `pip` and `uv run` with `python`.

## Data Preparation Pipeline

The data preparation module turns the 7,528 raw Enron `.txt` files in `data/` into a structured 20-column DataFrame in about 18 seconds (11 worker processes on an M3 Pro).

### Pipeline steps

| Step | Module | Description |
|---|---|---|
| File discovery | `pipeline.py` | Walks `./data/`, collects 7,528 files |
| Parallel extraction | `extractor.py` | Splits files into main/forwarded/original blocks, parses headers, cleans bodies → 13,493 messages |
| Exact dedup | `pipeline.py` | `drop_duplicates` on [date, from, to, subject, body] → 6,908 |
| Contacts | `contacts.py` | Looks up the address behind names in quoted messages → 1,206 senders |
| Fuzzy dedup | `dedup.py` | TF-IDF + NearestNeighbors (0.90 threshold) → 881 more dups marked in `duplicate_of` |
| Threading | `threading.py` | Reply chains, then replies joined to earlier messages with the same subject and people → 1,388 conversations covering 4,913 emails; 1,995 standalone |
| Classification | `classifier.py` | Heuristic → conversation / attachment_notice / newsletter / log |

### Output columns (20)

`message_id`, `parent_message_id`, `main_id`, `filename`, `type`, `date`, `from`, `to`, `cc`, `X-From`, `X-To`, `X-cc`, `subject`, `body`, `has_body`, `is_html`, `duplicate_of`, `thread_id`, `thread_depth`, `content_type`

- `message_id`: the `Message-ID` header for main messages. A quoted or forwarded block gets `<main id>_original_<n>` or `<main id>_forwarded_<n>`, with n counting down the file from 1.
- `parent_message_id`: the message this one replied to or forwarded. A main message points at the first block it quotes, each block at the one below it, and the oldest block has none. A main message that quotes nothing uses its `In-Reply-To` or last `References` header.
- `date`: a timezone-aware UTC datetime, and rows are sorted by it. Times in quoted messages carry no zone and are read as Houston time. Emails from Lotus Notes mailboxes (`X-FileName` ending in `.nsf`) have a `Date:` header that holds Houston time marked as UTC, which is corrected.
- `thread_id`: an integer per conversation, numbered from the earliest. It is empty for messages that are not part of a conversation.
- `thread_depth`: how many replies or forwards sit between the message and the oldest message in its reply chain.
- `body`: cleaned text with its original case and line breaks kept.
- `from`, `to`, `cc`: addresses. In quoted messages, a name stays where the address is not known, and `X-From`, `X-To` and `X-cc` hold the original text.

### Key improvements (data-prep-v2)

- **5-module refactor**: Monolithic `data_preparation.py` → `parser.py`, `cleaner.py`, `extractor.py`, `utils.py`, `pipeline.py`
- **Thread reconstruction**: reply chains via `parent_message_id`, merged across files by subject, participants and date
- **Content-type classifier**: Heuristic tagging (93% conversation, 5% attachment, 2% newsletter)
- **Fuzzy dedup**: TF-IDF cosine similarity at 0.90 threshold
- **Multiprocessing**: ~88s → ~33s (2.7x speedup)
- **Validation suite**: pytest tests for every data-prep module, run on synthetic fixtures; a known bug that isn't fixed yet goes in as a strict `xfail` test

## CLI Usage

```bash
python src/main.py                          # Run every step
python src/main.py --run vis story          # Run specific steps
python src/main.py --skip data-prep         # Run all steps except these
python src/main.py --run analysis --limit 200
python src/main.py --data-dir /path/to/emails
```

| Step | What it does | Saved to |
|---|---|---|
| `data-prep` | Splits, cleans and deduplicates the raw files | `processed_emails` |
| `analysis` | Topics, clusters, names, sentiment and threads | `analysis_results` |
| `vis` | Networks, word clouds, clusters and other charts | `output/visualizations/` |
| `story` | Stories about emails, summaries of people, busy days and topics | `threaded_stories`, `non_threaded_stories`, `summaries` |

Each step also saves its results in `output/`, and later steps read them from there. Running a step again replaces its rows in the database. Without a database, everything except the website still works.

The `story` step needs a running llama.cpp server. Start it in a second terminal. The first start downloads the model, about 7 GB:

```bash
llama-server -hf google/gemma-4-12B-it-qat-q4_0-gguf --no-mmproj --reasoning off -np 1 -c 8192
```

The model needs about 8 GB of free memory. On a smaller computer, `-hf unsloth/Qwen3.5-4B-GGUF:Q4_0` needs about 3 GB and is faster, but makes a few more mistakes. If the server runs somewhere else, set `LLAMA_SERVER_URL` in `.env`. The step asks the model once per story, so try it with `--limit 5` first. The longest conversations come first, and for single emails a typical, personally written one from each of the largest topics.

### Limitations

- The sentiment model only knows positive and negative. Emails whose parts disagree are called neutral, and only about the first 6,000 characters are read.
- A few emails carry a date from 1980, because the sender's clock was wrong. The website shows those dates as unknown.
- Stories and summaries are written by a small language model and can contain mistakes, which the website points out. People appear with their names where the emails give one, and otherwise with their addresses. The creative stories are made up on purpose, so the website doesn't show them.

## Frontend

```bash
cd frontend
cp .env.example .env.local   # the same DATABASE_URL as the pipeline
pnpm install
pnpm dev
# → http://localhost:3000
```

The website has no accounts. Anyone who can open it can read the emails, and nobody can change anything through it. The tables have row-level security on without any policies, so Supabase's public API can't reach them either.

## Development

### Commands

```bash
pytest                   # Run tests
pytest tests/ -v         # Verbose

# Include the database tests. They use a separate schema and remove it afterwards.
TEST_DATABASE_URL=postgresql://postgres:password@localhost:5432/mail_threader pytest

cd frontend
pnpm lint && pnpm typecheck && pnpm build
```

### Code style

- Backend: yapf (tab indentation)
- Frontend: ESLint + Prettier + TypeScript

### Documentation

```bash
cd docs && make html     # Build Sphinx docs → docs/build/html/
```

## Project status

[data-prep-v2](https://github.com/Mail-Threader/mail-threader/tree/data-prep-v2) contains reworked extraction with threading, classification, dedup, multiprocessing. See branch for full commit history.
