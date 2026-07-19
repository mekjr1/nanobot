import { useEffect, useRef, useState, type RefObject } from "react";
import { createPortal } from "react-dom";
import { MessageCircleMore } from "lucide-react";
import { useTranslation } from "react-i18next";

const MAX_QUOTED_CONTEXT_CHARS = 4_000;

interface SelectionActionState {
  text: string;
  left: number;
  top: number;
  above: boolean;
}

interface AssistantSelectionActionProps {
  containerRef: RefObject<HTMLElement | null>;
  onQuoteSelection?: (text: string) => void;
}

function selectableAncestor(node: Node | null, container: HTMLElement): HTMLElement | null {
  const element = node instanceof Element ? node : node?.parentElement;
  const selectable = element?.closest<HTMLElement>("[data-assistant-selectable='true']") ?? null;
  return selectable && container.contains(selectable) ? selectable : null;
}

function selectedRangeRect(range: Range): DOMRect | null {
  const rect = range.getBoundingClientRect();
  if (rect.width > 0 || rect.height > 0) return rect;
  return range.getClientRects()[0] ?? null;
}

function normalizedSelectionText(selection: Selection): string {
  return selection
    .toString()
    .replace(/\u00a0/g, " ")
    .replace(/\r\n?/g, "\n")
    .trim()
    .slice(0, MAX_QUOTED_CONTEXT_CHARS);
}

export function AssistantSelectionAction({
  containerRef,
  onQuoteSelection,
}: AssistantSelectionActionProps) {
  const { t } = useTranslation();
  const [action, setAction] = useState<SelectionActionState | null>(null);
  const frameRef = useRef<number | null>(null);

  useEffect(() => {
    if (!onQuoteSelection) return;

    const updateFromSelection = () => {
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
      frameRef.current = requestAnimationFrame(() => {
        frameRef.current = null;
        const container = containerRef.current;
        const selection = window.getSelection();
        if (!container || !selection || selection.isCollapsed || selection.rangeCount === 0) {
          setAction(null);
          return;
        }
        const range = selection.getRangeAt(0);
        const start = selectableAncestor(range.startContainer, container);
        const end = selectableAncestor(range.endContainer, container);
        const text = normalizedSelectionText(selection);
        const rect = selectedRangeRect(range);
        if (!start || start !== end || !text || !rect) {
          setAction(null);
          return;
        }

        const viewportPadding = 12;
        const left = Math.min(
          Math.max(rect.left + rect.width / 2, viewportPadding + 56),
          window.innerWidth - viewportPadding - 56,
        );
        const above = rect.bottom + 52 > window.innerHeight;
        setAction({
          text,
          left,
          top: above ? rect.top - 8 : rect.bottom + 8,
          above,
        });
      });
    };

    const dismiss = () => setAction(null);
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (target instanceof Element && target.closest("[data-selection-follow-up='true']")) return;
      dismiss();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") dismiss();
    };

    document.addEventListener("selectionchange", updateFromSelection);
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("scroll", dismiss, true);
    document.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", dismiss);
    return () => {
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
      document.removeEventListener("selectionchange", updateFromSelection);
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("scroll", dismiss, true);
      document.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", dismiss);
    };
  }, [containerRef, onQuoteSelection]);

  if (!action || typeof document === "undefined") return null;

  return createPortal(
    <button
      type="button"
      data-selection-follow-up="true"
      className="fixed z-[80] inline-flex h-9 items-center gap-1.5 rounded-full border border-border/80 bg-popover px-3 text-[13px] font-medium text-popover-foreground shadow-lg shadow-black/10 transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:shadow-black/35"
      style={{
        left: action.left,
        top: action.top,
        transform: action.above ? "translate(-50%, -100%)" : "translateX(-50%)",
      }}
      onPointerDown={(event) => event.preventDefault()}
      onClick={() => {
        onQuoteSelection?.(action.text);
        window.getSelection()?.removeAllRanges();
        setAction(null);
      }}
    >
      <MessageCircleMore className="h-3.5 w-3.5" aria-hidden />
      {t("message.askAboutSelection")}
    </button>,
    document.body,
  );
}
