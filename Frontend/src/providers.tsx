/** App-wide providers: auth service, API client and TanStack Query. */
import { QueryClientProvider, type QueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, type ReactNode } from "react";
import { createApiClient, type ApiClient } from "@/api/client";
import type { AuthService } from "@/lib/auth";
import { makeQueryClient } from "@/lib/query";
import { ServicesContext, type Services } from "@/services";
import { useAuthStore } from "@/store/auth";

interface Props {
  auth: AuthService;
  apiBaseUrl: string;
  queryClient?: QueryClient;
  api?: ApiClient;
  children: ReactNode;
}

export function AppProviders({ auth, apiBaseUrl, queryClient, api, children }: Props) {
  const client = useMemo(() => queryClient ?? makeQueryClient(), [queryClient]);
  const services = useMemo<Services>(
    () => ({ auth, api: api ?? createApiClient(apiBaseUrl, () => auth.getIdToken()) }),
    [auth, api, apiBaseUrl],
  );
  const setUser = useAuthStore((s) => s.setUser);
  useEffect(() => auth.onChange(setUser), [auth, setUser]);
  return (
    <ServicesContext.Provider value={services}>
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    </ServicesContext.Provider>
  );
}
