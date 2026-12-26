import { getEmails } from '@/actions/data';
import { ProcessedEmailsTable } from '@/components/ui/data-table/processed-emails-table';
import type { SearchParams } from '@/lib/email-filters';

export default async function DataViewPage({
	searchParams,
}: {
	searchParams: Promise<SearchParams>;
}) {
	const { data, pageCount } = await getEmails(await searchParams);

	return (
		<main className="px-4 py-4 sm:px-8">
			<h1 className="text-3xl">Emails</h1>
			<p className="text-muted-foreground mb-4 text-lg">
				Every message found in the Enron files, including quoted and forwarded ones.
			</p>
			<ProcessedEmailsTable data={data} pageCount={pageCount} />
		</main>
	);
}
