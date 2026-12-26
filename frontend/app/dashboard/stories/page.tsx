import {
	getSingleEmailStories,
	getSummaries,
	getThreadedStories,
	type Story,
} from '@/actions/stories';
import {
	Accordion,
	AccordionContent,
	AccordionItem,
	AccordionTrigger,
} from '@/components/ui/accordion';
import { Badge } from '@/components/ui/badge';
import { formatEmailDate } from '@/lib/format';

function StorySection({ title, stories }: { title: string; stories: Story[] }) {
	return (
		<section>
			<h2 className="mb-2 text-2xl font-semibold">{title}</h2>
			{stories.length === 0 && (
				<p className="text-muted-foreground">
					Nothing here yet. The pipeline&apos;s story step writes these.
				</p>
			)}
			<Accordion type="multiple">
				{stories.map((story) => (
					<AccordionItem value={story.id} key={story.id}>
						<AccordionTrigger>
							<span className="flex w-full items-center justify-between gap-4 pr-4">
								<span className="text-lg font-medium">{story.title}</span>
								<Badge variant="secondary">
									{story.emailCount} {story.emailCount === 1 ? 'email' : 'emails'}
								</Badge>
							</span>
						</AccordionTrigger>
						<AccordionContent className="space-y-4">
							<p className="whitespace-pre-wrap text-base">{story.text}</p>
							{story.emailCount > story.emails.length && (
								<p className="text-muted-foreground">
									Showing {story.emails.length} of {story.emailCount} emails.
								</p>
							)}
							{story.emails.map((email) => (
								<div key={email.id} className="bg-muted/50 rounded-md border p-3">
									<p className="font-medium">{email.subject || 'No Subject'}</p>
									<p className="text-muted-foreground line-clamp-2 break-words">
										{email.from} to {email.to || 'unknown'},{' '}
										{formatEmailDate(email.date, true)}
									</p>
									<p className="mt-2 break-words whitespace-pre-wrap">{email.body}</p>
								</div>
							))}
						</AccordionContent>
					</AccordionItem>
				))}
			</Accordion>
		</section>
	);
}

export default async function StoriesPage() {
	const [threads, singles, summaries] = await Promise.all([
		getThreadedStories(),
		getSingleEmailStories(),
		getSummaries(),
	]);

	return (
		<main className="space-y-8 px-4 py-4 sm:px-8">
			<header className="space-y-2">
				<h1 className="text-3xl">Stories</h1>
				<p className="text-muted-foreground">
					A language model wrote these texts, so they can contain mistakes. The original
					emails are below each one.
				</p>
			</header>
			<StorySection title="Conversations" stories={threads} />
			<StorySection title="Single Emails" stories={singles} />
			<StorySection title="Summaries" stories={summaries} />
		</main>
	);
}
