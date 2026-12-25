import { getAnalyzedEmails, getSummaryTexts } from '@/actions/data';
import type { SearchParams } from '@/lib/email-filters';
import SummarizationClient from './SummarizationClient';

export default async function SummarizationPage({
	searchParams,
}: {
	searchParams: Promise<SearchParams>;
}) {
	const [{ data, pageCount }, summaries] = await Promise.all([
		getAnalyzedEmails(await searchParams),
		getSummaryTexts(),
	]);

	return <SummarizationClient data={data} pageCount={pageCount} summaries={summaries} />;
}
