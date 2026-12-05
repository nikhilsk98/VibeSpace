import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { readConfig } from "./config";
import { createFirebaseAuth } from "./lib/auth";
import { AppProviders } from "./providers";
import { applyTheme, useThemeStore } from "./store/theme";
import "./styles.css";

const config = readConfig();
applyTheme(useThemeStore.getState().theme);

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <AppProviders auth={createFirebaseAuth(config)} apiBaseUrl={config.apiBaseUrl}>
      <App />
    </AppProviders>
  </StrictMode>,
);
