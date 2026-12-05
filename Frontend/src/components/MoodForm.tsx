/** Mood picker shared by solo sessions and group rooms: 10 target moods, optional current mood and filters. */
import { useState, type FormEvent } from "react";
import type { Filters, MoodsResponse } from "@/api/types";

export interface MoodChoice {
  mood: string;
  current_mood: string | null;
  filters: Filters;
}

const LANGUAGES = [
  ["en", "English"],
  ["hi", "Hindi"],
  ["fr", "French"],
  ["es", "Spanish"],
  ["ja", "Japanese"],
  ["ko", "Korean"],
] as const;

export function MoodForm({
  moods,
  submitLabel,
  pending,
  onSubmit,
}: {
  moods: MoodsResponse;
  submitLabel: string;
  pending: boolean;
  onSubmit(choice: MoodChoice): void;
}) {
  const [mood, setMood] = useState<string>(moods.moods[0]?.id ?? "");
  const [current, setCurrent] = useState<string>("");
  const [languages, setLanguages] = useState<string[]>([]);
  const [maxRuntime, setMaxRuntime] = useState<string>("");

  function submit(e: FormEvent) {
    e.preventDefault();
    onSubmit({
      mood,
      current_mood: current || null,
      filters: { languages, max_runtime: maxRuntime ? Number(maxRuntime) : null, exclude_genres: [] },
    });
  }

  return (
    <form onSubmit={submit} className="space-y-6">
      <fieldset>
        <legend className="mb-2 text-sm font-semibold">What do you want to feel?</legend>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {moods.moods.map((m) => (
            <label
              key={m.id}
              className={`flex cursor-pointer flex-col rounded-2xl border p-3 text-left focus-within:ring-2 focus-within:ring-violet-500 ${mood === m.id ? "border-violet-600 bg-violet-50 dark:bg-violet-950" : "border-slate-200 dark:border-slate-800"}`}
            >
              <input
                type="radio"
                name="mood"
                value={m.id}
                checked={mood === m.id}
                onChange={() => setMood(m.id)}
                className="sr-only"
              />
              <span className="text-2xl" aria-hidden="true">
                {m.emoji}
              </span>
              <span className="font-semibold">{m.name}</span>
              <span className="text-xs text-slate-600 dark:text-slate-300">{m.description}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <div className="grid gap-4 sm:grid-cols-2">
        <label className="block text-sm font-semibold">
          How do you feel right now? <span className="font-normal text-slate-500">(optional)</span>
          <select value={current} onChange={(e) => setCurrent(e.target.value)} className="input mt-1">
            <option value="">No preference</option>
            {moods.current_moods.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
        <label className="block text-sm font-semibold">
          Max runtime <span className="font-normal text-slate-500">(minutes, optional)</span>
          <input
            type="number"
            inputMode="numeric"
            min={30}
            max={400}
            step={5}
            value={maxRuntime}
            onChange={(e) => setMaxRuntime(e.target.value)}
            className="input mt-1"
          />
        </label>
      </div>
      <fieldset>
        <legend className="mb-2 text-sm font-semibold">
          Languages <span className="font-normal text-slate-500">(any if none selected)</span>
        </legend>
        <div className="flex flex-wrap gap-2">
          {LANGUAGES.map(([code, name]) => (
            <label
              key={code}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 px-3 py-1 text-sm dark:border-slate-800"
            >
              <input
                type="checkbox"
                checked={languages.includes(code)}
                onChange={(e) =>
                  setLanguages((ls) => (e.target.checked ? [...ls, code] : ls.filter((l) => l !== code)))
                }
              />
              {name}
            </label>
          ))}
        </div>
      </fieldset>
      <button type="submit" className="btn-primary w-full py-3 text-base" disabled={pending || !mood}>
        {pending ? "Finding movies…" : submitLabel}
      </button>
    </form>
  );
}
