import { asc, eq, inArray } from 'drizzle-orm';
import { db } from '@/db';
import { nonThreadedStories, processedEmails, summaries, threadedStories } from '@/db/schema';

export interface StoryEmail {
	id: string;
	from: string | null;
	to: string | null;
	subject: string | null;
	date: Date | null;
	body: string | null;
}

export interface Story {
	id: string;
	title: string | null;
	text: string | null;
	emails: StoryEmail[];
	/** How many emails belong to it, which can be more than the ones listed. */
	emailCount: number;
}

const PREVIEW_LENGTH = 500;
const EMAILS_PER_STORY = 10;

/** Swap each story's message IDs for the emails themselves, loaded in one query. */
async function withEmails(stories: (Omit<Story, 'emails' | 'emailCount'> & { ids: string[] })[]) {
	const shown = [...new Set(stories.flatMap(({ ids }) => ids.slice(0, EMAILS_PER_STORY)))];
	const { messageId, from, to, subject, date, body } = processedEmails;
	const emails: StoryEmail[] = shown.length
		? await db
				.select({ id: messageId, from, to, subject, date, body })
				.from(processedEmails)
				.where(inArray(messageId, shown))
		: [];
	const byId = new Map(
		emails.map((email) => [
			email.id,
			{ ...email, body: email.body?.slice(0, PREVIEW_LENGTH) ?? null },
		]),
	);
	return stories.map(({ ids, ...story }) => ({
		...story,
		emails: ids.slice(0, EMAILS_PER_STORY).flatMap((id) => byId.get(id) ?? []),
		emailCount: ids.length,
	}));
}

// Only the factual stories are shown. The creative ones invent details about real people.

export async function getThreadedStories(): Promise<Story[]> {
	const rows = await db
		.select()
		.from(threadedStories)
		.where(eq(threadedStories.style, 'factual'))
		.orderBy(asc(threadedStories.threadId));
	return withEmails(
		rows.map((row) => ({
			id: `thread-${row.threadId}`,
			title: row.title,
			text: row.story,
			ids: row.relatedEmails ?? [],
		})),
	);
}

export async function getSingleEmailStories(): Promise<Story[]> {
	const rows = await db
		.select()
		.from(nonThreadedStories)
		.where(eq(nonThreadedStories.style, 'factual'))
		.orderBy(asc(nonThreadedStories.messageId));
	return withEmails(
		rows.map((row) => ({
			id: row.messageId,
			title: row.title,
			text: row.story,
			ids: [row.messageId],
		})),
	);
}

export async function getSummaries(): Promise<Story[]> {
	const rows = await db
		.select()
		.from(summaries)
		.orderBy(asc(summaries.summaryType), asc(summaries.summaryTitle));
	return withEmails(
		rows.map((row) => ({
			id: row.summaryId,
			title: row.summaryTitle,
			text: row.summaryContent,
			ids: row.summaryMetadata?.related_emails ?? [],
		})),
	);
}
