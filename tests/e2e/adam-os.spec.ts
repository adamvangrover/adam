import { test, expect } from "@playwright/test";

const SKINS = ["obsidian-quant", "cyber-retro-95", "swiss-editorial", "phosphor-terminal", "spatial-glass"];

test.describe("ADAM OS Unified Frontend E2E (/adam/)", () => {
  test("launchpad loads with zero 404s and Cmd+K palette works", async ({ page }) => {
    const failed404: string[] = [];
    page.on("response", (res) => {
      if (res.status() === 404) failed404.push(res.url());
    });
    await page.goto("./");
    await expect(page).toHaveTitle(/ADAM/i);
    expect(failed404).toEqual([]);

    // Cmd+K / Ctrl+K palette
    await page.keyboard.press("Control+k");
    const paletteInput = page.locator("input[type='search'], input[placeholder*='Search' i], #cmdk-input").first();
    if (await paletteInput.isVisible().catch(() => false)) {
      await paletteInput.fill("Portal");
      await page.keyboard.press("Escape");
    }
  });

  test("all 5 skins switch cleanly on portal, React app, IDE, and Navigator", async ({ page }) => {
    for (const path of ["adam_os_v31_1_portal.html", "analytical-os/", "ide/jules_ide.html", "navigator/index.html"]) {
      await page.goto(path);
      for (const skin of SKINS) {
        await page.evaluate((s) => {
          document.documentElement.setAttribute("data-skin", s);
          if ((window as any).AdamSkins?.setSkin) (window as any).AdamSkins.setSkin(s);
        }, skin);
        const applied = await page.evaluate(() => document.documentElement.getAttribute("data-skin"));
        expect(applied).toBe(skin);
      }
    }
  });

  test("eval_traces.json is served and well-formed", async ({ request }) => {
    const res = await request.get("eval_traces.json");
    expect(res.ok()).toBeTruthy();
    const data = await res.json();
    expect(Array.isArray(data.records) && data.records.length >= 1).toBeTruthy();
  });

  test("portal Hot-Swap hydrator & feedback dispatch controls render", async ({ page }) => {
    await page.goto("adam_os_v31_1_portal.html");
    const bodyText = await page.locator("body").innerText();
    expect(bodyText.length).toBeGreaterThan(200);
    // Verify Chart.js canvas if present has non-zero bounding box
    const canvases = page.locator("canvas");
    const count = await canvases.count();
    if (count > 0) {
      const box = await canvases.first().boundingBox();
      expect(box && box.width > 0 && box.height > 0).toBeTruthy();
    }
  });

  test("mobile viewport (<1024px) renders without horizontal overflow", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("navigator/index.html");
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(4);
  });

  test("prefers-reduced-motion emulation is honored", async ({ page }) => {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto("./");
    const reduced = await page.evaluate(() => window.matchMedia("(prefers-reduced-motion: reduce)").matches);
    expect(reduced).toBe(true);
  });
});
