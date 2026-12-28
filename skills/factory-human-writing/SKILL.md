---
name: factory-human-writing
description: Rewrite, edit, or draft prose so it sounds crisp, natural, and unmistakably human by stripping common AI writing patterns, filler transitions, inflated adjectives, and formulaic listicle rhythms. Use when the user asks to humanize text, remove AI-isms or "AI slop", polish emails, memos, newsletters, essays, or documentation, or make writing sound natural and direct.
---
# Factory Human Writing

Adapted from Factory-AI's `human-writing` skill. Edits drafts and generates prose free of LLM tells, corporate padding, and synthetic cadence while preserving the author's voice, facts, and nuance.

## When to Use

- Editing or rewriting drafts to remove AI writing patterns and make them sound natural.
- Polishing executive memos, newsletters, emails, blog posts, READMEs, or essays where robotic phrasing undermines credibility.
- Auditing a piece of writing for filler, clichés, and over-structured symmetry.

## Workflow Steps

### Step 1: Diagnose AI Patterns in the Draft

Scan the text for the most common synthetic tells:

- **Inflated Vocabulary:** Overused LLM favorites such as "delve", "tapestry", "testament", "underscore", "pivotal", "landscape", "foster", "realm", "beacon", "meticulous", "comprehensive", "robust", "seamless", "leverage" (outside finance), and "game-changer".
- **Formulaic Framing:** Empty openers ("In today's fast-paced world...", "When it comes to..."), throat-clearing transitions ("Moreover,", "Furthermore,", "Additionally,", "It is worth noting that"), and neat moralizing closers ("In conclusion, by embracing X, we can unlock a brighter future").
- **Mechanical Symmetry:** Repetitive "Not just X, but Y" or "It's not about X; it's about Y" constructions, relentless rule-of-three adjective stacks, and uniform sentence lengths.
- **Bold-Label Bullet Fatigue:** Overusing `* **Concept:** Explanation.` when two crisp paragraphs would read faster and sound more authentic.
- **Hedged Vagueness:** Abstract nouns replacing concrete actors, numbers, or verbs.

### Step 2: Rewrite for Natural Cadence

Apply these editing rules while keeping every factual claim intact:

1. **Lead with the Point:** Cut the warm-up paragraph. Start with the actual claim, finding, or request.
2. **Prefer Concrete Verbs and Nouns:** Replace abstract padding ("facilitate the optimization of") with direct verbs ("speed up", "cut", "fix").
3. **Vary Sentence Rhythm:** Mix short, punchy sentences with longer, flowing ones. Read the draft mentally for breath and cadence.
4. **Match the Audience and Register:** Keep executive memos tight and analytical, emails warm and brief, and essays conversational or sharp depending on the author's voice. Never flatten distinctive personality into bland neutrality.
5. **Stop When You Are Done:** End on the last substantive point rather than adding a generic wrap-up sentence.

### Step 3: Final Sanity Check

Before returning the rewrite:

- Verify no facts, numbers, names, or caveats were lost or invented.
- Check that no AI-isms or "Not only X, but Y" crutches crept back in.
- Return the polished text directly (add a brief 2-3 bullet edit note only if the user asked what changed).

## Gotchas

- **Do not over-casualize formal writing:** "Human" does not mean slangy or sloppy. An institutional credit memo or legal email should still sound authoritative, just written by a sharp human expert rather than a template.
- **Preserve domain terminology:** Do not strip accurate technical or financial terms (like "leverage" in a leveraged finance memo) just because they appear on a cliché list in general prose.
