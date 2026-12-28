---
name: factory-frontend-ts-craft
description: Consolidated TypeScript, React, and frontend design craft suite combining strict type safety (banning `as` type assertions), React `useEffect` elimination patterns, `knip` unused-export triage, and design-first web/HTML UI architecture. Use when writing or reviewing TypeScript or React code, refactoring `useEffect` hooks or `as` casts, cleaning up unused exports with knip, or designing visually polished web apps, dashboards, landing pages, and self-contained HTML interfaces.
---
# Factory Frontend & TypeScript Craft

Consolidated from Factory-AI's `typescript` plugin (`ban-type-assertions`, `no-use-effect`, `fix-knip-unused-exports`) and `frontend-design` skill. Enforces compiler-verified TypeScript, effect-free React architecture, clean module boundaries, and intentional UI design.

## When to Use

- Writing or reviewing TypeScript code where `as` casts, `as any`, or non-null assertions (`!`) appear.
- Writing or refactoring React components that contain `useEffect` hooks.
- Resolving `knip` "Unused exports" or dead-code reports across a TypeScript repository.
- Designing or polishing web apps, dashboards, landing pages, utilities, or standalone HTML interfaces.

## Part 1: Ban Type Assertions (`as` Casts)

Type assertions silence the compiler without validating runtime data. Replace every `as` cast and `!` assertion with compiler-verified patterns:

1. **External / Untrusted Data (API responses, JSON, `localStorage`, env vars):** Validate at the boundary with a runtime schema (such as Zod `schema.parse()`) or a dedicated type guard function (`value is TargetType`).
2. **Union Narrowing:** Use discriminated unions with `switch` or `if` checks, `in` operators, `typeof`, `instanceof`, or `Array.isArray()`.
3. **Object Literals & Configs:** Replace `obj as Config` with `const obj = { ... } satisfies Config` or an explicit variable type annotation (`const obj: Config = { ... }`).
4. **Narrow Escape Hatch:** Only `as const` for literal inference is acceptable by default. If a third-party library type definition is genuinely broken, isolate the cast in a tiny, well-documented adapter function with a runtime check.

## Part 2: Five Replacements for React `useEffect`

Avoid reaching for `useEffect` by default. Most effects introduce race conditions, double renders, and stale-state bugs. Replace each `useEffect` with the matching pattern:

1. **Derived State:** Never sync props or state into another `useState` via `useEffect`. Compute the value directly during render (use `useMemo` only if profiling proves an expensive calculation).
2. **Data Fetching:** Replace fetch-in-effect with a query library (TanStack Query, SWR) or framework loader that handles caching, deduplication, cancellation, and retries.
3. **User-Driven Actions:** Move logic triggered by user clicks, submits, or inputs directly into the event handler rather than watching a state flag inside `useEffect`.
4. **Resetting State on Prop Change:** Instead of clearing state inside `useEffect([id])`, pass `key={id}` to the child component so React cleanly remounts it with fresh initial state.
5. **External System Sync (`useMountEffect` escape hatch):** Only use an effect when synchronizing with an external non-React system (DOM APIs, WebSockets, ResizeObserver, third-party widgets). Wrap mount-only setup/teardown in a named, single-purpose custom hook (e.g., `useMountEffect` or `useWindowEvent`) with proper cleanup.

## Part 3: Fixing `knip` Unused Exports

When resolving `knip` unused-export diagnostics, classify each finding before editing:

1. **True Dead Code:** Delete unused helper functions, types, and dead files cleanly.
2. **Internal-Only Symbols:** Remove the `export` keyword when a symbol is only used inside its own module.
3. **Missing Entrypoint / Dynamic Import:** If the symbol is consumed by a framework router, worker, CLI, test harness, or plugin loader, register the entrypoint in `knip.json` rather than deleting live code.
4. **Public Library API:** For packages meant for external consumers, verify the export is listed in `package.json` `exports` and configure `knip` accordingly.

## Part 4: Design-First Frontend Craft

Establish visual foundations before writing CSS or JSX, even for small utilities or standalone HTML pages:

1. **Intentional Direction:** Choose a clear aesthetic tone suited to the domain (editorial, institutional terminal, crisp utility, warm consumer) instead of generic default templates.
2. **Design Tokens First:** Define a restrained color palette (1 primary background surface, 1 elevated surface, high-contrast text hierarchy, 1 primary accent, semantic status colors), a consistent spacing scale (4px/8px grid), and clear typographic hierarchy (distinct display vs. body/mono pairing, comfortable line-height and measure).
3. **Layout & Hierarchy:** Build responsive layouts with clear visual hierarchy, generous whitespace, and aligned grids. Keep primary actions obvious and secondary controls tucked away.
4. **Core Component Discipline:**
   - **Cards & Panels:** Subtle borders or elevation, consistent internal padding, clear header-to-body contrast.
   - **Forms:** Visible labels, clear focus rings, inline validation states, and disabled/submitting feedback.
   - **Navigation & States:** Explicit active states, keyboard accessibility, and thoughtful empty, loading (skeleton/spinner), and error states.

## Gotchas

- **Do not apply all four parts blindly:** If the user only asks to fix a React `useEffect`, apply Part 2 concisely without rewriting their styling or running a `knip` lecture.
- **Avoid `any` as a workaround for `as`:** Replacing `x as Foo` with `x: any` makes type safety worse. Always narrow or validate.
- **Preserve runtime behavior when removing `useEffect`:** Verify cleanup logic and subscription lifecycles carefully before refactoring external-system effects.
