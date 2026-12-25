export function formatDate(
	date: Date | string | number | undefined,
	opts: Intl.DateTimeFormatOptions = {},
) {
	if (!date) return '';

	try {
		return new Intl.DateTimeFormat('en-US', {
			month: opts.month ?? 'long',
			day: opts.day ?? 'numeric',
			year: opts.year ?? 'numeric',
			...opts,
		}).format(new Date(date));
	} catch {
		return '';
	}
}

/** Emails sent with a broken clock carry a 1980 date, years before any real email in the data. */
export const EARLIEST_REAL_DATE = new Date('1990-01-01T00:00:00Z');

/** An email's date in UTC, the same on the server and in every browser. */
export function formatEmailDate(date: Date | string | null | undefined, withTime = false) {
	if (!date) return 'Unknown';
	const parsed = new Date(date);
	if (Number.isNaN(parsed.getTime()) || parsed < EARLIEST_REAL_DATE) return 'Unknown';
	return parsed.toLocaleString('en-US', {
		dateStyle: 'medium',
		...(withTime && { timeStyle: 'short' }),
		timeZone: 'UTC',
	});
}
