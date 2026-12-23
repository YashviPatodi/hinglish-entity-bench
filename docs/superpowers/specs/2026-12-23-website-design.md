# Website design (2026-12-23)

**Goal:** a public page that shows a first-time visitor, without reading code, what the benchmark tests and what it found.

**Decisions (from the user):** host on GitHub Pages (switched on only after the user says yes); every Hindi example shows a plain-English meaning.

**Audience:** recruiters and engineers landing from the repo or an email. Few numbers, real examples first.

## Sections
1. **Hero:** the question in one line, plus the nine-thousand-rupee example.
2. **What we found:** four plain findings, with one simple bar chart of "entities right" per model.
3. **Explore the examples:** all 141 test commands. Each card shows the Hindi sentence, its English meaning, and the key words (brand / price / quantity). A model switcher shows that model's output, with each key word marked right or wrong. Filters: native language, entity type, "only where the model got it wrong". Search.
4. **Accents:** entities right per native language for each model, with a note that groups are small.
5. **How it's built:** the six quality points from the README.
6. **Footer:** links to the repo, RESULTS.md and LIMITATIONS.md; Lahaja attribution (CC BY 4.0) and the changes made (subset, English meanings added).

## Constraints
- Every number is read from `results/` files at build time; none is typed by hand.
- No audio. Reference text is Lahaja's (CC BY 4.0), with attribution.
- English meanings are written for this site and labelled as approximate.
- Static files only (`site/`), with no framework and no tracking. Devanagari uses Noto Sans Devanagari with system fallbacks.
- Works on a phone, and stays readable with JavaScript off (the hero and findings are static HTML).
