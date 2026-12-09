"use client";

import { useEffect, useState } from "react";

import { api, INGEST } from "./api";
import { useAuth } from "./auth";
import type { Me } from "./types";

export function useMe(): Me | null {
  const { user } = useAuth();
  const [me, setMe] = useState<Me | null>(null);
  useEffect(() => {
    if (!user) return;
    api<Me>(`${INGEST}/me`).then(setMe).catch(() => setMe(null));
  }, [user]);
  return me;
}
