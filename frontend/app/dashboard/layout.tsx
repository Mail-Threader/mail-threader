import type { ReactNode } from 'react';

// These pages show whatever the pipeline last saved, so they're rendered on each request.
export const dynamic = 'force-dynamic';

export default function DashboardLayout({ children }: { children: ReactNode }) {
	return <>{children}</>;
}
