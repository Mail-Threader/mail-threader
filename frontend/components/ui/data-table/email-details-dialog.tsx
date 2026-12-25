'use client';

import type { ReactNode } from 'react';
import { Badge } from '@/components/ui/badge';
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import type { AnalysisResult, ProcessedEmail } from '@/db/schema';
import { formatEmailDate } from '@/lib/format';
import { SentimentBadge } from './email-table-columns';

function Field({ label, children }: { label: string; children: ReactNode }) {
	return (
		<div className="grid gap-1">
			<h3 className="font-semibold">{label}</h3>
			<div className="text-muted-foreground text-sm break-words">{children}</div>
		</div>
	);
}

function Names({ label, names }: { label: string; names?: string[] }) {
	if (!names?.length) return null;
	return (
		<Field label={label}>
			<div className="flex flex-wrap gap-2">
				{names.map((name) => (
					<Badge key={name} variant="secondary">
						{name}
					</Badge>
				))}
			</div>
		</Field>
	);
}

interface EmailDetailsDialogProps {
	email: ProcessedEmail | AnalysisResult | null;
	onClose: () => void;
}

export function EmailDetailsDialog({ email, onClose }: EmailDetailsDialogProps) {
	if (!email) return null;

	return (
		<Dialog open onOpenChange={(open) => !open && onClose()}>
			<DialogContent
				className="max-h-[85vh] overflow-y-auto sm:max-w-3xl"
				aria-describedby={undefined}
			>
				<DialogHeader>
					<DialogTitle>{email.subject || 'No Subject'}</DialogTitle>
				</DialogHeader>
				<Field label="From">{email.from || 'Unknown'}</Field>
				<Field label="To">{email.to || 'Unknown'}</Field>
				{email.cc && <Field label="CC">{email.cc}</Field>}
				<Field label="Date">{formatEmailDate(email.date, true)}</Field>
				{'sentiment' in email && (
					<>
						<Field label="Sentiment">
							<SentimentBadge label={email.sentiment?.label} />
						</Field>
						{email.topicLabel && (
							<Field label="Topic">{email.topicLabel.replace(/_/g, ', ')}</Field>
						)}
						<Names label="People" names={email.entities?.person} />
						<Names label="Organizations" names={email.entities?.organization} />
						<Names label="Locations" names={email.entities?.location} />
					</>
				)}
				<Field label="Body">
					<p className="bg-muted/50 rounded-md border p-4 whitespace-pre-wrap">
						{email.body || 'No text'}
					</p>
				</Field>
				<Field label="Message ID">{email.messageId}</Field>
			</DialogContent>
		</Dialog>
	);
}
