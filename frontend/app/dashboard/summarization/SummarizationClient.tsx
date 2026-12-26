'use client';

import { useMemo, useState } from 'react';
import { FileTextIcon } from 'lucide-react';
import type { getSummaryTexts } from '@/actions/data';
import {
	Accordion,
	AccordionContent,
	AccordionItem,
	AccordionTrigger,
} from '@/components/ui/accordion';
import { Badge } from '@/components/ui/badge';
import {
	Card,
	CardContent,
	CardDescription,
	CardHeader,
	CardTitle,
} from '@/components/ui/card';
import { DataTable } from '@/components/ui/data-table/data-table';
import { DataTableSortList } from '@/components/ui/data-table/data-table-sort-list';
import { DataTableToolbar } from '@/components/ui/data-table/data-table-toolbar';
import { EmailDetailsDialog } from '@/components/ui/data-table/email-details-dialog';
import { getAnalysisTableColumns } from '@/components/ui/data-table/email-table-columns';
import type { AnalysisResult } from '@/db/schema';
import { useDataTable } from '@/hooks/use-data-table';

interface SummarizationClientProps {
	data: AnalysisResult[];
	pageCount: number;
	summaries: Awaited<ReturnType<typeof getSummaryTexts>>;
}

export default function SummarizationClient({
	data,
	pageCount,
	summaries,
}: SummarizationClientProps) {
	const [selectedEmail, setSelectedEmail] = useState<AnalysisResult | null>(null);
	const columns = useMemo(() => getAnalysisTableColumns(setSelectedEmail), []);

	const { table } = useDataTable({
		data,
		columns,
		pageCount,
		initialState: {
			sorting: [{ id: 'date', desc: true }],
			columnPinning: { right: ['actions'] },
		},
		getRowId: (email) => email.messageId,
		shallow: false,
		clearOnDefault: true,
	});

	return (
		<main className="space-y-6 px-4 py-4 sm:px-8">
			<Card>
				<CardHeader>
					<CardTitle>Summaries</CardTitle>
					<CardDescription>
						The most active people, the busiest days and the largest topics. A language model
						wrote these texts, so they can contain mistakes.
					</CardDescription>
				</CardHeader>
				<CardContent>
					{summaries.length > 0 ? (
						<Accordion type="single" collapsible className="w-full">
							{summaries.map((summary) => (
								<AccordionItem value={summary.id} key={summary.id}>
									<AccordionTrigger>
										<div className="flex items-center gap-3">
											<FileTextIcon className="text-primary h-5 w-5" />
											<span className="font-medium">{summary.title}</span>
											<Badge variant="secondary">
												{(summary.type ?? '').replace(/_/g, ' ')}
											</Badge>
										</div>
									</AccordionTrigger>
									<AccordionContent className="text-muted-foreground pl-8">
										{summary.content}
									</AccordionContent>
								</AccordionItem>
							))}
						</Accordion>
					) : (
						<p className="text-muted-foreground py-8 text-center">
							No summaries yet. The pipeline&apos;s story step writes them.
						</p>
					)}
				</CardContent>
			</Card>

			<Card>
				<CardHeader>
					<CardTitle>Analyzed Emails</CardTitle>
					<CardDescription>
						Sentiment, cluster, topic and the names found in each email.
					</CardDescription>
				</CardHeader>
				<CardContent>
					<DataTable table={table}>
						<DataTableToolbar table={table}>
							<DataTableSortList table={table} align="end" />
						</DataTableToolbar>
					</DataTable>
				</CardContent>
			</Card>

			<EmailDetailsDialog email={selectedEmail} onClose={() => setSelectedEmail(null)} />
		</main>
	);
}
