/** Share a link: the native share sheet on phones (Web Share API), otherwise copy "text + link" to the clipboard. */
export type ShareOutcome = "shared" | "copied" | "cancelled" | "failed";

export async function shareLink(
  { title, text, url }: { title: string; text: string; url: string },
  preferNative: boolean,
): Promise<ShareOutcome> {
  if (preferNative && typeof navigator.share === "function") {
    try {
      await navigator.share({ title, text, url });
      return "shared";
    } catch (e) {
      if ((e as { name?: string } | null)?.name === "AbortError") return "cancelled";
    }
  }
  try {
    await navigator.clipboard.writeText(`${text} ${url}`);
    return "copied";
  } catch {
    return "failed";
  }
}

export function shareToast(outcome: ShareOutcome): string | null {
  if (outcome === "copied") return "Link copied";
  if (outcome === "failed") return "Couldn't share. Try again.";
  return null;
}
