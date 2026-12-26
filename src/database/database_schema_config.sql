-- The pipeline creates these tables and fills them. The website only reads them, through
-- frontend/db/schema.ts, so any change here must be made there too.

CREATE TABLE IF NOT EXISTS processed_emails (
	"message_id" varchar(255) PRIMARY KEY,
	"main_id" varchar(255),
	"filename" varchar(255),
	"type" varchar(50),
	"date" timestamp,
	"from" text,
	"to" text,
	"cc" text,
	"subject" text,
	"body" text,
	"duplicate_of" varchar(255)
);

CREATE TABLE IF NOT EXISTS analysis_results (
	"message_id" varchar(255) PRIMARY KEY,
	"main_id" varchar(255),
	"filename" varchar(255),
	"type" varchar(50),
	"date" timestamp,
	"from" text,
	"to" text,
	"cc" text,
	"subject" text,
	"body" text,
	"duplicate_of" varchar(255),
	"entities" jsonb,
	"sentiment" jsonb,
	"dominant_topic" integer,
	"topic_strength" double precision,
	"topic_label" text,
	"cluster" integer,
	"thread_id" integer
);

CREATE TABLE IF NOT EXISTS threaded_stories (
	"thread_id" integer NOT NULL,
	"style" varchar(50) NOT NULL,
	"title" text,
	"story" text,
	"related_emails" jsonb,
	"email_count" integer,
	PRIMARY KEY ("thread_id", "style")
);

CREATE TABLE IF NOT EXISTS non_threaded_stories (
	"message_id" varchar(255) NOT NULL,
	"style" varchar(50) NOT NULL,
	"title" text,
	"story" text,
	"related_emails" jsonb,
	"email_count" integer,
	PRIMARY KEY ("message_id", "style")
);

CREATE TABLE IF NOT EXISTS summaries (
	"summary_id" varchar(255) PRIMARY KEY,
	"original_id" text,
	"summary_title" text,
	"summary_content" text,
	"summary_type" varchar(50),
	"summary_metadata" jsonb
);

-- With row-level security on and no policies, Supabase's public API can't read or change
-- anything. The pipeline and the website connect as the owner, who isn't affected.
ALTER TABLE processed_emails ENABLE ROW LEVEL SECURITY;
ALTER TABLE analysis_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE threaded_stories ENABLE ROW LEVEL SECURITY;
ALTER TABLE non_threaded_stories ENABLE ROW LEVEL SECURITY;
ALTER TABLE summaries ENABLE ROW LEVEL SECURITY;
