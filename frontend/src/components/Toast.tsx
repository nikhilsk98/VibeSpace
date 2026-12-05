import { useUi } from "@/store/ui";

export function Toast() {
  const toast = useUi((s) => s.toast);
  return (
    <div aria-live="polite" role="status">
      {toast ? <div className="toast">{toast}</div> : null}
    </div>
  );
}
