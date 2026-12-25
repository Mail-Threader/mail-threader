import { and, asc, count, desc, gte, isNotNull, isNull, ne, sql } from 'drizzle-orm';
import { db } from '@/db';
import {
	analysisResults,
	processedEmails,
	summaries,
	type AnalysisResult,
	type ProcessedEmail,
} from '@/db/schema';
import { parseEmailQuery, type SearchParams } from '@/lib/email-filters';
import { EARLIEST_REAL_DATE } from '@/lib/format';

export async function getEmails(params: SearchParams) {
	return getEmailPage<ProcessedEmail>(params, processedEmails);
}

export async function getAnalyzedEmails(params: SearchParams) {
	return getEmailPage<AnalysisResult>(params, analysisResults);
}

async function getEmailPage<T>(
	params: SearchParams,
	table: typeof processedEmails | typeof analysisResults,
) {
	const { where, orderBy, limit, offset } = parseEmailQuery(params, table);
	const [data, [{ total }]] = await Promise.all([
		db.select().from(table).where(where).orderBy(...orderBy).limit(limit).offset(offset),
		db.select({ total: count() }).from(table).where(where),
	]);
	return { data: data as T[], pageCount: Math.ceil(total / limit) };
}

export async function getSummaryTexts() {
	return db
		.select({
			id: summaries.summaryId,
			type: summaries.summaryType,
			title: summaries.summaryTitle,
			content: summaries.summaryContent,
		})
		.from(summaries)
		.orderBy(asc(summaries.summaryType), asc(summaries.summaryTitle));
}

// The charts leave out near-duplicates (duplicate_of set), so a message copied into several
// mailboxes counts once.

export async function getMonthlyVolume() {
	const month = sql<string>`to_char(${processedEmails.date}, 'YYYY-MM')`;
	const rows = await db
		.select({ month, count: count() })
		.from(processedEmails)
		.where(
			and(isNull(processedEmails.duplicateOf), gte(processedEmails.date, EARLIEST_REAL_DATE)),
		)
		.groupBy(month)
		.orderBy(month);
	if (rows.length === 0) return [];

	// Months without emails belong on the time axis too, as zeros.
	const counts = new Map(rows.map((row) => [row.month, row.count]));
	const months: { month: string; count: number }[] = [];
	const current = new Date(`${rows[0].month}-01T00:00:00Z`);
	const last = rows[rows.length - 1].month;
	for (;;) {
		const key = current.toISOString().slice(0, 7);
		months.push({ month: key, count: counts.get(key) ?? 0 });
		if (key >= last) return months;
		current.setUTCMonth(current.getUTCMonth() + 1);
	}
}

export async function getTopEmailSenders() {
	const { from, duplicateOf } = processedEmails;
	return db
		.select({ sender: sql<string>`${from}`, count: count() })
		.from(processedEmails)
		.where(and(isNotNull(from), ne(from, ''), isNull(duplicateOf)))
		.groupBy(from)
		.orderBy(desc(count()), asc(from))
		.limit(5);
}

export async function getSentimentCounts() {
	const label = sql<string>`lower(${analysisResults.sentiment}->>'label')`;
	const rows = await db
		.select({ sentiment: label, count: count() })
		.from(analysisResults)
		.where(isNotNull(label))
		.groupBy(label);
	const counts = new Map(rows.map((row) => [row.sentiment, row.count]));
	return ['positive', 'neutral', 'negative'].map((sentiment) => ({
		sentiment,
		count: counts.get(sentiment) ?? 0,
	}));
}
