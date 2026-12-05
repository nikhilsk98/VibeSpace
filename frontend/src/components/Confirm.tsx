/** A small yes / no sheet for actions that cannot be undone. */
import { Sheet } from "@/components/Sheet";

export function Confirm({
  title,
  text,
  yes,
  onYes,
  onClose,
}: {
  title: string;
  text: string;
  yes: string;
  onYes: () => void;
  onClose: () => void;
}) {
  return (
    <Sheet label={title} onClose={onClose} initialFocus=".s5later">
      <h2>{title}</h2>
      <p style={{ fontSize: 13.5 }}>{text}</p>
      <button type="button" className="cta danger-cta" onClick={onYes}>
        {yes}
      </button>
      <button type="button" className="s5later" onClick={onClose}>
        Cancel
      </button>
    </Sheet>
  );
}
