import {
	getMonthlyVolume,
	getSentimentCounts,
	getTopEmailSenders,
} from '@/actions/data';
import {
	Card,
	CardContent,
	CardDescription,
	CardHeader,
	CardTitle,
} from '@/components/ui/card';
import { SenderChart, SentimentChart, VolumeChart } from './charts';

function NoData({ step }: { step: string }) {
	return (
		<p className="text-muted-foreground text-center py-8">
			No data yet. It comes from the pipeline&apos;s {step} step.
		</p>
	);
}

export default async function VisualizationsPage() {
	const [volume, senders, sentiment] = await Promise.all([
		getMonthlyVolume(),
		getTopEmailSenders(),
		getSentimentCounts(),
	]);
	const analyzed = sentiment.reduce((sum, row) => sum + row.count, 0);

	return (
		<main className="grid grid-cols-1 gap-6 px-4 py-4 sm:px-8 lg:grid-cols-2 *:min-w-0">
			<Card className="lg:col-span-2">
				<CardHeader>
					<CardTitle>Emails per Month</CardTitle>
					<CardDescription>
						Without near-duplicates or emails with an unknown date.
					</CardDescription>
				</CardHeader>
				<CardContent>
					{volume.length > 0 ? <VolumeChart data={volume} /> : <NoData step="data-prep" />}
				</CardContent>
			</Card>

			<Card>
				<CardHeader>
					<CardTitle>Top Senders</CardTitle>
					<CardDescription>Emails sent, without near-duplicates.</CardDescription>
				</CardHeader>
				<CardContent>
					{senders.length > 0 ? <SenderChart data={senders} /> : <NoData step="data-prep" />}
				</CardContent>
			</Card>

			<Card>
				<CardHeader>
					<CardTitle>Sentiment</CardTitle>
					<CardDescription>
						{analyzed.toLocaleString('en-US')} analyzed emails.
					</CardDescription>
				</CardHeader>
				<CardContent>
					{analyzed > 0 ? <SentimentChart data={sentiment} /> : <NoData step="analysis" />}
				</CardContent>
			</Card>
		</main>
	);
}
