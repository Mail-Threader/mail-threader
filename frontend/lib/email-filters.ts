import { and, asc, desc, eq, gte, ilike, inArray, lt, sql, type SQL } from 'drizzle-orm';
import type { PgColumn } from 'drizzle-orm/pg-core';
import { analysisResults, processedEmails } from '@/db/schema';
import { getSortingStateParser } from '@/lib/parsers';

/** The URL's query string, as Next.js passes it to a page. */
export type SearchParams = Record<string, string | string[] | undefined>;

const DAY_MS = 24 * 60 * 60 * 1000;
const MAX_PER_PAGE = 50;

type EmailTable = typeof processedEmails | typeof analysisResults;

const sentimentLabel = sql<string>`lower(${analysisResults.sentiment}->>'label')`;

/** The columns a visitor can sort and filter by, under the names used in the URL. */
function queryColumns(table: EmailTable): Record<string, PgColumn | SQL> {
	const { subject, from, to, type, date } = table;
	const columns = { subject, from, to, type, date };
	return table === analysisResults
		? { ...columns, sentiment: sentimentLabel, cluster: analysisResults.cluster }
		: columns;
}

function contains(column: PgColumn, text: string) {
	return ilike(column, `%${text.replace(/[\\%_]/g, '\\$&')}%`);
}

function filterCondition(table: EmailTable, field: string, value: string): SQL | undefined {
	switch (field) {
		case 'subject':
		case 'from':
		case 'to':
			return contains(table[field], value);
		case 'type':
			return inArray(table.type, value.split(','));
		case 'sentiment':
			return inArray(sentimentLabel, value.toLowerCase().split(','));
		case 'cluster':
			return /^\d{1,6}$/.test(value.trim())
				? eq(analysisResults.cluster, Number(value))
				: sql`false`;
		case 'date': {
			// The date picker sends the start of the chosen day in milliseconds, in the
			// visitor's time zone. Dates are shown in UTC, so match that calendar day in UTC.
			const picked = Number(value);
			if (!Number.isFinite(picked) || Math.abs(picked) > 8e15) return sql`false`;
			const start = Math.round(picked / DAY_MS) * DAY_MS;
			return and(
				gte(table.date, new Date(start)),
				lt(table.date, new Date(start + DAY_MS)),
			);
		}
	}
}

function positiveInt(value: string | string[] | undefined, fallback: number, max: number) {
	const parsed = Number(value);
	return Number.isInteger(parsed) && parsed > 0 ? Math.min(parsed, max) : fallback;
}

/** Turn an email table's URL state into query parts. Anything unknown in the URL is ignored. */
export function parseEmailQuery(params: SearchParams, table: EmailTable) {
	const columns = queryColumns(table);
	const fields = Object.keys(columns);
	const page = positiveInt(params.page, 1, 1_000_000);
	const perPage = positiveInt(params.perPage, 10, MAX_PER_PAGE);

	const conditions = fields.flatMap((field) => {
		const value = params[field];
		return typeof value === 'string' && value ? [filterCondition(table, field, value)] : [];
	});

	const sort =
		typeof params.sort === 'string'
			? getSortingStateParser(fields).parse(params.sort)
			: null;
	const orderBy = (sort?.length ? sort : [{ id: 'date', desc: true }]).map(
		({ id, desc: descending }) =>
			sql`${descending ? desc(columns[id]) : asc(columns[id])} nulls last`,
	);

	return {
		where: and(...conditions),
		// The ID makes the order unique, so no email shows up on two pages.
		orderBy: [...orderBy, asc(table.messageId)],
		limit: perPage,
		offset: (page - 1) * perPage,
	};
}
