import {
  AlertCircle,
  FileSearch,
  FolderOpen,
  ListTree,
  MemoryStick,
  Play,
  type LucideIcon,
} from "lucide-react";
import { useMemo } from "react";

import { ActivityEvidencePreview } from "@/components/thread/activity/ActivityEvidencePreview";
import { ActivityStep } from "@/components/thread/activity/ActivityStep";
import { redactActivityText } from "@/components/thread/activity/activity-text";
import {
  describeGenericToolRun,
  type GenericToolRunItem,
  type GenericToolStatus,
  type ToolFamily,
} from "@/components/thread/activity/generic-tool-model";
import type { ActivityEvidence } from "@/lib/activity-timeline";

interface GenericToolRunModel {
  status: GenericToolStatus;
  label: string;
  detail: string;
  aside: string;
  icon: LucideIcon;
}

export function GenericToolRun({ items }: { items: GenericToolRunItem[] }) {
  const model = useMemo(() => buildModel(items), [items]);
  const evidence = uniqueEvidence(items.flatMap((item) => item.evidence ?? []));
  const label = [model.label, model.detail].filter(Boolean).join(" ");
  const error = safeError(items);

  return (
    <li
      className="list-none"
      data-status={model.status}
      data-testid="activity-generic-tool-run"
    >
      <ActivityStep
        icon={model.status === "error" ? AlertCircle : model.icon}
        active={model.status === "running"}
        tone={model.status === "error" ? "error" : model.status === "done" ? "success" : "active"}
        label={label}
        aside={model.aside ? (
          <span className="text-[11px] text-muted-foreground/62">{model.aside}</span>
        ) : null}
        title={error ? `${label}: ${error}` : label}
      />
      {evidence.length ? (
        <ActivityEvidencePreview evidence={evidence} className="ml-[1.625rem] mt-1" />
      ) : null}
    </li>
  );
}

function buildModel(items: GenericToolRunItem[]): GenericToolRunModel {
  const family = items[0]?.trace.family ?? "generic";
  const presentation = describeGenericToolRun(items);
  return {
    ...presentation,
    icon: activityIcon(family),
  };
}

function activityIcon(family: ToolFamily): LucideIcon {
  if (family === "content-search" || family === "file-search") return FileSearch;
  if (family === "list") return ListTree;
  if (family === "read") return FolderOpen;
  if (family === "memory") return MemoryStick;
  return Play;
}

function safeError(items: GenericToolRunItem[]): string | undefined {
  const error = items.find((item) => item.error)?.error;
  if (!error) return undefined;
  return truncateMiddle(redactActivityText(error), 320);
}

function uniqueEvidence(evidence: ActivityEvidence[]): ActivityEvidence[] {
  const seen = new Set<string>();
  return evidence.filter((item) => {
    const key = item.attachment.url || item.attachment.name || item.id;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

function truncateMiddle(value: string, maxLength: number): string {
  if (value.length <= maxLength) return value;
  const head = Math.ceil((maxLength - 1) * 0.62);
  const tail = Math.floor((maxLength - 1) * 0.38);
  return `${value.slice(0, head)}…${value.slice(-tail)}`;
}
