"use client";

import { useEffect, useState } from "react";

import { useAuth } from "@/lib/auth";
import { UploadsProvider } from "@/lib/uploads";
import { useMe } from "@/lib/useMe";
import { WorkspaceProvider } from "@/lib/workspace";

import { Icon } from "./Icon";
import { SearchDialog } from "./SearchDialog";
import { Sidebar } from "./Sidebar";

/** Left sidebar + main area. The chat page adds its own right panel inside the main area. */
export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, loading, login } = useAuth();
  const me = useMe();
  const [collapsed, setCollapsed] = useState(false);

  // Signed out: go to the DocMind sign-in page (/login), coming back here afterwards.
  useEffect(() => {
    if (!loading && !user) login();
  }, [loading, user, login]);

  if (loading || !user) return <div className="center muted">Loading…</div>;

  return (
    <WorkspaceProvider>
      <UploadsProvider>
      <div className={`frame ${collapsed ? "collapsed" : ""}`}>
        <Sidebar me={me} onCollapse={() => setCollapsed(true)} />
        <main className="main">
          {collapsed && (
            <button
              className="icon-btn"
              title="Show sidebar"
              style={{ position: "fixed", top: 11, left: 10, zIndex: 5 }}
              onClick={() => setCollapsed(false)}
            >
              <Icon name="sidebar" />
            </button>
          )}
          {children}
        </main>
      </div>
      <SearchDialog />
      </UploadsProvider>
    </WorkspaceProvider>
  );
}
