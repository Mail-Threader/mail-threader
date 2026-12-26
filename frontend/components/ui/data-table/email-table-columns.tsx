import type { ColumnDef } from '@tanstack/react-table';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import type { AnalysisResult, ProcessedEmail } from '@/db/schema';
import { formatEmailDate } from '@/lib/format';

const typeColors: Record<string, string> = {
	main: 'bg-blue-100 text-blue-800',
	forwarded: 'bg-purple-100 text-purple-800',
	original: 'bg-green-100 text-green-800',
};

export const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1).toLowerCase();

export function SentimentBadge({ label }: { label?: string }) {
	const name = label?.toLowerCase();
	return (
		<Badge
			variant={
				name === 'positive' ? 'default' : name === 'negative' ? 'destructive' : 'secondary'
			}
		>
			{name ? capitalize(name) : 'Unknown'}
		</Badge>
	);
}

function textColumn<T extends ProcessedEmail>(
	field: 'subject' | 'from' | 'to',
	label: string,
	empty: string,
): ColumnDef<T> {
	return {
		id: field,
		accessorKey: field,
		header: label,
		enableColumnFilter: true,
		meta: { variant: 'text', label, placeholder: `Filter by ${label.toLowerCase()}...` },
		cell: ({ row }) => (
			<span className="block max-w-[280px] truncate">{row.original[field] || empty}</span>
		),
	};
}

function dateColumn<T extends ProcessedEmail>(): ColumnDef<T> {
	return {
		id: 'date',
		accessorKey: 'date',
		header: 'Date',
		enableColumnFilter: true,
		meta: { variant: 'date', label: 'Date' },
		cell: ({ row }) => (
			<span className="whitespace-nowrap">{formatEmailDate(row.original.date)}</span>
		),
	};
}

function detailsColumn<T>(onViewDetails: (email: T) => void): ColumnDef<T> {
	return {
		id: 'actions',
		cell: ({ row }) => (
			<Button variant="ghost" size="sm" onClick={() => onViewDetails(row.original)}>
				View
				<span className="sr-only">email details</span>
			</Button>
		),
	};
}

export function getEmailTableColumns<T extends ProcessedEmail>(
	onViewDetails: (email: T) => void,
): ColumnDef<T>[] {
	return [
		textColumn('subject', 'Subject', 'No Subject'),
		textColumn('from', 'From', 'Unknown'),
		textColumn('to', 'To', 'Unknown'),
		{
			id: 'type',
			accessorKey: 'type',
			header: 'Type',
			enableColumnFilter: true,
			meta: {
				variant: 'multiSelect',
				label: 'Type',
				options: [
					{ label: 'Main', value: 'main' },
					{ label: 'Forwarded', value: 'forwarded' },
					{ label: 'Original', value: 'original' },
				],
			},
			cell: ({ row }) => (
				<Badge variant="secondary" className={typeColors[row.original.type ?? '']}>
					{capitalize(row.original.type ?? 'unknown')}
				</Badge>
			),
		},
		dateColumn(),
		detailsColumn(onViewDetails),
	];
}

export function getAnalysisTableColumns(
	onViewDetails: (email: AnalysisResult) => void,
): ColumnDef<AnalysisResult>[] {
	return [
		textColumn('subject', 'Subject', 'No Subject'),
		textColumn('from', 'From', 'Unknown'),
		dateColumn(),
		{
			id: 'sentiment',
			accessorFn: (email) => email.sentiment?.label,
			header: 'Sentiment',
			enableColumnFilter: true,
			meta: {
				variant: 'multiSelect',
				label: 'Sentiment',
				options: ['positive', 'neutral', 'negative'].map((value) => ({
					label: capitalize(value),
					value,
				})),
			},
			cell: ({ row }) => <SentimentBadge label={row.original.sentiment?.label} />,
		},
		{
			id: 'cluster',
			accessorKey: 'cluster',
			header: 'Cluster',
			enableColumnFilter: true,
			meta: { variant: 'text', label: 'Cluster', placeholder: 'Filter by cluster...' },
			cell: ({ row }) => <Badge variant="outline">{row.original.cluster ?? 'None'}</Badge>,
		},
		detailsColumn(onViewDetails),
	];
}
