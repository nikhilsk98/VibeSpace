import { createContext, useContext } from "react";
import type { ApiClient } from "@/api/client";
import type { AuthService } from "@/lib/auth";

export interface Services {
  auth: AuthService;
  api: ApiClient;
}

export const ServicesContext = createContext<Services | null>(null);

export function useServices(): Services {
  const services = useContext(ServicesContext);
  if (!services) throw new Error("useServices must be used inside <AppProviders>");
  return services;
}
