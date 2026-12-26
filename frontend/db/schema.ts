import {
	doublePrecision,
	integer,
	jsonb,
	pgTable,
	text,
	timestamp,
	varchar,
} from 'drizzle-orm/pg-core';

// The website only reads. The pipeline creates and fills these tables, so any change here must
// match src/database/database_schema_config.sql.

const emailColumns = {
	messageId: varchar('message_id', { length: 255 }).primaryKey(),
	mainId: varchar('main_id', { length: 255 }),
	filename: varchar('filename', { length: 255 }),
	type: varchar('type', { length: 50 }),
	date: timestamp('date'),
	from: text('from'),
	to: text('to'),
	cc: text('cc'),
	subject: text('subject'),
	body: text('body'),
	duplicateOf: varchar('duplicate_of', { length: 255 }),
};

export const processedEmails = pgTable('processed_emails', emailColumns);

export type ProcessedEmail = typeof processedEmails.$inferSelect;

export const analysisResults = pgTable('analysis_results', {
	...emailColumns,
	entities: jsonb('entities').$type<
		Partial<Record<'person' | 'organization' | 'date' | 'location', string[]>>
	>(),
	sentiment: jsonb('sentiment').$type<{ label: string; score: number }>(),
	dominantTopic: integer('dominant_topic'),
	topicStrength: doublePrecision('topic_strength'),
	topicLabel: text('topic_label'),
	cluster: integer('cluster'),
	threadId: integer('thread_id'),
});

export type AnalysisResult = typeof analysisResults.$inferSelect;

const storyColumns = {
	style: varchar('style', { length: 50 }).notNull(),
	title: text('title'),
	story: text('story'),
	relatedEmails: jsonb('related_emails').$type<string[]>(),
	emailCount: integer('email_count'),
};

export const threadedStories = pgTable('threaded_stories', {
	threadId: integer('thread_id').notNull(),
	...storyColumns,
});

export const nonThreadedStories = pgTable('non_threaded_stories', {
	messageId: varchar('message_id', { length: 255 }).notNull(),
	...storyColumns,
});

export const summaries = pgTable('summaries', {
	summaryId: varchar('summary_id', { length: 255 }).primaryKey(),
	originalId: text('original_id'),
	summaryTitle: text('summary_title'),
	summaryContent: text('summary_content'),
	summaryType: varchar('summary_type', { length: 50 }),
	summaryMetadata: jsonb('summary_metadata').$type<{ related_emails?: string[] }>(),
});
