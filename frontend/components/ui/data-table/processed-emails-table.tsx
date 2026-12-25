'use client';

import { useMemo, useState } from 'react';
import type { ProcessedEmail } from '@/db/schema';
import { DataTable } from './data-table';
import { DataTableToolbar } from './data-table-toolbar';
import { DataTableSortList } from './data-table-sort-list';
import { EmailDetailsDialog } from './email-details-dialog';
import { getEmailTableColumns } from './email-table-columns';
import { useDataTable } from '@/hooks/use-data-table';

interface ProcessedEmailsTableProps {
	data: ProcessedEmail[];
	pageCount: number;
}

/** Paging, sorting and filters live in the URL; the page reads them and queries the database. */
export function ProcessedEmailsTable({ data, pageCount }: ProcessedEmailsTableProps) {
	const [selectedEmail, setSelectedEmail] = useState<ProcessedEmail | null>(null);
	const columns = useMemo(() => getEmailTableColumns<ProcessedEmail>(setSelectedEmail), []);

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
		<>
			<DataTable table={table}>
				<DataTableToolbar table={table}>
					<DataTableSortList table={table} align="end" />
				</DataTableToolbar>
			</DataTable>
			<EmailDetailsDialog email={selectedEmail} onClose={() => setSelectedEmail(null)} />
		</>
	);
}
