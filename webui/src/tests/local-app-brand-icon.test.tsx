import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import {
  hasLocalAppBrandIcon,
  LocalAppBrandIcon,
} from "@/components/apps/LocalAppBrandIcon";

describe("LocalAppBrandIcon", () => {
  it("renders known Simple Icons brands from the bundled sprite", () => {
    const logoUrl = "https://cdn.simpleicons.org/android/3DDC84";
    const { container } = render(
      <LocalAppBrandIcon logoUrl={logoUrl} color="#3DDC84" />,
    );

    expect(hasLocalAppBrandIcon(logoUrl)).toBe(true);
    expect(container.querySelector("use"))
      .toHaveAttribute("href", expect.stringContaining("#app-brand-android"));
  });

  it("rejects unknown brands", () => {
    expect(hasLocalAppBrandIcon("https://cdn.simpleicons.org/unknown-brand/111827"))
      .toBe(false);
  });
});
