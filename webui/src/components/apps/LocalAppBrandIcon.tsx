import appBrandSpriteUrl from "@/assets/app-brand-icons.svg?url";

const LOCAL_APP_BRAND_SLUGS = new Set([
  "1password",
  "adguard",
  "android",
  "arcgis",
  "audacity",
  "blender",
  "bytedance",
  "contentful",
  "diagramsdotnet",
  "dify",
  "elevenlabs",
  "ethereum",
  "fireflyiii",
  "freecad",
  "gimp",
  "godotengine",
  "googlechrome",
  "googlegemini",
  "inkscape",
  "intel",
  "iterm2",
  "joplin",
  "kdenlive",
  "krita",
  "libreoffice",
  "llvm",
  "mailchimp",
  "mermaid",
  "minimax",
  "n8n",
  "nvidia",
  "obsidian",
  "obsstudio",
  "ollama",
  "pm2",
  "qgis",
  "rss",
  "safari",
  "sanity",
  "sentry",
  "shopify",
  "sketch",
  "suno",
  "unrealengine",
  "wechat",
  "x",
  "zoom",
  "zotero",
]);

const URL_BASE = "http://localhost";

function simpleIconsSlug(value: string | null | undefined): string | null {
  if (!value) return null;
  try {
    const url = new URL(value, URL_BASE);
    if (url.hostname !== "cdn.simpleicons.org") return null;
    const slug = url.pathname.split("/").filter(Boolean)[0]?.toLowerCase();
    return slug && LOCAL_APP_BRAND_SLUGS.has(slug) ? slug : null;
  } catch {
    return null;
  }
}

export function LocalAppBrandIcon({
  logoUrl,
  color,
  className,
}: {
  logoUrl: string | null | undefined;
  color?: string | null;
  className?: string;
}) {
  const slug = simpleIconsSlug(logoUrl);
  if (!slug) return null;
  return (
    <svg
      aria-hidden="true"
      className={className}
      fill="currentColor"
      style={{ color: color || "currentColor" }}
    >
      <use href={`${appBrandSpriteUrl}#app-brand-${slug}`} />
    </svg>
  );
}

export function hasLocalAppBrandIcon(logoUrl: string | null | undefined): boolean {
  return simpleIconsSlug(logoUrl) !== null;
}
