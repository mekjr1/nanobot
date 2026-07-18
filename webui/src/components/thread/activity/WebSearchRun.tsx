import { AlertCircle, Globe2, Search } from "lucide-react";
import { useMemo } from "react";

import { ActivityStep } from "@/components/thread/activity/ActivityStep";
import type { WebSearchRunModel, WebSearchSource } from "@/components/thread/activity/web-search-model";
import { useLogoFallback } from "@/hooks/useLogoFallback";
import { faviconUrls } from "@/lib/provider-brand";

export function WebSearchRun({ run, turnActive }: { run: WebSearchRunModel; turnActive: boolean }) {
  const active = run.status === "running" && turnActive;
  const status = run.status === "running" && !turnActive ? "done" : run.status;
  const label = status === "error"
    ? "Web search failed"
    : status === "running"
      ? "Searching the web"
      : "Searched the web";

  return (
    <ul className="space-y-1" data-testid="activity-web-search-run">
      <ActivityStep
        as="li"
        icon={status === "error" ? AlertCircle : Search}
        active={active}
        tone={status === "error" ? "error" : status === "done" ? "success" : "active"}
        label={label}
        detail={run.query}
        aside={run.sources.length ? (
          <span className="text-[11px] text-muted-foreground/58">
            {run.sources.length} {run.sources.length === 1 ? "source" : "sources"}
          </span>
        ) : status === "error" ? (
          <span className="text-[11px] text-destructive/68">Needs attention</span>
        ) : null}
        title={status === "error" && run.error ? run.error : `${label} ${run.query}`}
      />
      {run.sources.map((source) => (
        <WebSearchSourceRow key={source.href} source={source} />
      ))}
    </ul>
  );
}

function WebSearchSourceRow({ source }: { source: WebSearchSource }) {
  return (
    <ActivityStep
      as="li"
      marker={<SourceFavicon source={source} />}
      label={(
        <a
          href={source.href}
          target="_blank"
          rel="noreferrer"
          className="block min-w-0 truncate text-[12.5px] font-medium text-foreground/82 hover:text-foreground"
          title={`${source.title} — ${source.displayUrl}`}
        >
          {source.title}
        </a>
      )}
      aside={(
        <a
          href={source.href}
          target="_blank"
          rel="noreferrer"
          className="block max-w-[9rem] truncate rounded-full bg-muted/65 px-2 py-0.5 font-mono text-[10px] leading-4 text-muted-foreground/72 transition-colors hover:bg-muted/85 sm:max-w-[18rem]"
          title={source.displayUrl}
          data-testid="activity-web-search-url"
        >
          {source.displayUrl}
        </a>
      )}
      className="rounded-[5px] transition-colors hover:bg-muted/26"
      contentClassName="overflow-hidden"
      title={`${source.title} — ${source.displayUrl}`}
    />
  );
}

function SourceFavicon({ source }: { source: WebSearchSource }) {
  const candidates = useMemo(() => faviconUrls(source.host), [source.host]);
  const { logoUrl, onLogoError, onLogoLoad } = useLogoFallback(candidates);

  if (!logoUrl) {
    return <Globe2 className="h-4 w-4 shrink-0 text-muted-foreground/52" aria-hidden />;
  }

  return (
    <img
      src={logoUrl}
      alt=""
      className="h-4 w-4 shrink-0 rounded-[3px] object-contain"
      decoding="async"
      loading="lazy"
      onLoad={onLogoLoad}
      onError={onLogoError}
      data-testid={`activity-web-search-favicon-${source.host}`}
    />
  );
}
