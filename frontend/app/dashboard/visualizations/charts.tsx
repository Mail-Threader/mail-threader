'use client';

import {
	Bar,
	BarChart,
	CartesianGrid,
	Cell,
	LabelList,
	Line,
	LineChart,
	XAxis,
	YAxis,
} from 'recharts';
import {
	ChartContainer,
	ChartTooltip,
	ChartTooltipContent,
	type ChartConfig,
} from '@/components/ui/chart';

const config: ChartConfig = {
	count: { label: 'Emails', theme: { light: '#257de0', dark: '#338ced' } },
	positive: { label: 'Positive', theme: { light: '#257de0', dark: '#338ced' } },
	neutral: { label: 'Neutral', theme: { light: '#9a9a9a', dark: '#7d7d7d' } },
	negative: { label: 'Negative', theme: { light: '#ec4647', dark: '#eb6263' } },
};

const monthLabel = (month: string) =>
	new Date(`${month}-01T00:00:00Z`).toLocaleDateString('en-US', {
		month: 'short',
		year: 'numeric',
		timeZone: 'UTC',
	});

export function VolumeChart({ data }: { data: { month: string; count: number }[] }) {
	return (
		<ChartContainer config={config} className="h-[300px] w-full">
			<LineChart accessibilityLayer data={data} margin={{ left: 0, right: 24, top: 8 }}>
				<CartesianGrid vertical={false} />
				<XAxis
					dataKey="month"
					tickFormatter={monthLabel}
					tickLine={false}
					axisLine={false}
					tickMargin={8}
					minTickGap={48}
				/>
				<YAxis tickLine={false} axisLine={false} width={44} />
				<ChartTooltip
					content={<ChartTooltipContent labelFormatter={(month) => monthLabel(String(month))} />}
				/>
				<Line
					dataKey="count"
					type="linear"
					stroke="var(--color-count)"
					strokeWidth={2}
					dot={false}
					activeDot={{ r: 5 }}
				/>
			</LineChart>
		</ChartContainer>
	);
}

export function SenderChart({ data }: { data: { sender: string; count: number }[] }) {
	return (
		<ChartContainer config={config} className="h-[260px] w-full">
			<BarChart accessibilityLayer data={data} layout="vertical" margin={{ right: 40 }}>
				<YAxis
					dataKey="sender"
					type="category"
					width={180}
					tickLine={false}
					axisLine={false}
				/>
				<XAxis dataKey="count" type="number" hide />
				<ChartTooltip cursor={false} content={<ChartTooltipContent />} />
				<Bar dataKey="count" fill="var(--color-count)" radius={[0, 4, 4, 0]} barSize={22}>
					<LabelList dataKey="count" position="right" className="fill-foreground" />
				</Bar>
			</BarChart>
		</ChartContainer>
	);
}

export function SentimentChart({ data }: { data: { sentiment: string; count: number }[] }) {
	return (
		<ChartContainer config={config} className="h-[260px] w-full">
			<BarChart accessibilityLayer data={data} layout="vertical" margin={{ right: 48 }}>
				<YAxis
					dataKey="sentiment"
					type="category"
					width={72}
					tickLine={false}
					axisLine={false}
					tickFormatter={(name: string) => name[0].toUpperCase() + name.slice(1)}
				/>
				<XAxis dataKey="count" type="number" hide />
				<ChartTooltip cursor={false} content={<ChartTooltipContent />} />
				<Bar dataKey="count" radius={[0, 4, 4, 0]} barSize={32}>
					{data.map(({ sentiment }) => (
						<Cell key={sentiment} fill={`var(--color-${sentiment})`} />
					))}
					<LabelList dataKey="count" position="right" className="fill-foreground" />
				</Bar>
			</BarChart>
		</ChartContainer>
	);
}
