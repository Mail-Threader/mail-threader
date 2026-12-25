'use client';

import Link from 'next/link';
import { useEffect, useState } from 'react';
import { MailThreaderLogo } from '../icons/mail-threader-logo';
import { Button } from '../ui/button';
import { BarChartBigIcon, BookOpenTextIcon, FileTextIcon, SunMoonIcon, TableIcon } from 'lucide-react';
import {
	DropdownMenu,
	DropdownMenuContent,
	DropdownMenuItem,
	DropdownMenuTrigger,
} from '../ui/dropdown-menu';
import { usePreferencesStore } from '@/store/preferences-store';

const navItems = [
	{ href: '/dashboard/data-view', label: 'Emails', icon: TableIcon },
	{ href: '/dashboard/summarization', label: 'Summaries', icon: FileTextIcon },
	{ href: '/dashboard/visualizations', label: 'Charts', icon: BarChartBigIcon },
	{ href: '/dashboard/stories', label: 'Stories', icon: BookOpenTextIcon },
];

const themes = [
	{ value: 'theme-light', label: 'Light' },
	{ value: 'dark', label: 'Dark' },
	{ value: 'system', label: 'System' },
] as const;

const Nav = () => {
	const currentTheme = usePreferencesStore((state) => state.theme);
	const setThemeInStore = usePreferencesStore((state) => state.setTheme);
	const [mounted, setMounted] = useState(false);

	useEffect(() => {
		setMounted(true);
	}, []);

	useEffect(() => {
		if (!mounted) return; // Wait for store to be hydrated

		const root = window.document.documentElement;
		root.classList.remove('theme-light', 'dark');

		if (currentTheme === 'system') {
			const systemTheme = window.matchMedia(
				'(prefers-color-scheme: dark)',
			).matches
				? 'dark'
				: 'theme-light';
			root.classList.add(systemTheme);
		} else {
			root.classList.add(currentTheme);
		}
	}, [currentTheme, mounted]);

	useEffect(() => {
		if (!mounted || currentTheme !== 'system') {
			return;
		}

		const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
		const handleChange = () => {
			// This ensures the DOM updates if the system theme changes while 'system' is selected in the app
			const root = window.document.documentElement;
			root.classList.remove('theme-light', 'dark');
			const systemTheme = mediaQuery.matches ? 'dark' : 'theme-light';
			root.classList.add(systemTheme);
		};

		mediaQuery.addEventListener('change', handleChange);
		return () => mediaQuery.removeEventListener('change', handleChange);
	}, [currentTheme, mounted]);

	return (
		<header className="w-full border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
			<div className="flex h-16 items-center max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
				<Link href="/" className="flex items-center gap-2 mr-4">
					<MailThreaderLogo className="h-7 w-7 text-primary" />
					<span className="hidden text-xl font-semibold sm:inline">Mail-Threader</span>
				</Link>
				<nav className="flex items-center gap-1 ml-auto">
					{navItems.map((item) => (
						<Button key={item.href} variant="ghost" size="sm" asChild>
							<Link href={item.href} aria-label={item.label}>
								<item.icon className="h-4 w-4" />
								<span className="hidden md:inline">{item.label}</span>
							</Link>
						</Button>
					))}
					<DropdownMenu>
						<DropdownMenuTrigger asChild>
							<Button variant="ghost" size="icon" aria-label="Change theme">
								<SunMoonIcon className="h-4 w-4" />
							</Button>
						</DropdownMenuTrigger>
						<DropdownMenuContent align="end">
							{themes.map(({ value, label }) => (
								<DropdownMenuItem key={value} onClick={() => setThemeInStore(value)}>
									{label}
								</DropdownMenuItem>
							))}
						</DropdownMenuContent>
					</DropdownMenu>
				</nav>
			</div>
		</header>
	);
};

export default Nav;
