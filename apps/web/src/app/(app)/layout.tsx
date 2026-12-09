import { AppShell } from "@/components/AppShell";

/** One shell for every signed-in page, so the sidebar, open chat and live uploads
 * survive navigation between Chat, Projects and Documents. */
export default function AppLayout({ children }: { children: React.ReactNode }) {
  return <AppShell>{children}</AppShell>;
}
