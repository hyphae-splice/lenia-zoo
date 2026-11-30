# Lenia Lab

An automated search for artificial life in **multi-channel Lenia**, with a live, interactive zoo of what it found.

**Open `index.html`** (or the GitHub Pages site, if enabled) to watch more than 40 creatures running live in your browser. You can wound them, crash them into each other, and build reefs of several species in one world.

The search follows the illumination loop from *Automating the Search for Artificial Life with Foundation Models* (Kumar et al.). It differs in one way: the paper measures novelty with CLIP, but this project had no CLIP available, so it uses a 59-feature hand-built image and motion embedding instead. The paper's own ablation found that low-level features give less human-meaningful variety than a foundation model.

## The world

- A 128 × 128 grid that wraps at the edges, with three fields drawn as red, green and blue.
- Each species has up to nine ring-shaped kernels. Each kernel reads one field and pushes another up or down, depending on how close the local average is to a preferred value. Ten steps make one time unit.
- **Reefs:** several species share one world. Each species keeps its own rules and senses the others' matter at its own strength λ. Matter is capped where species overlap.

## What's in the zoo

| Group | What it is |
|---|---|
| Original zoo | 14 finds from the first novelty search: gliders, dividers, colonies, waves and swarms |
| Self-replicators | Four species that copy one cell into a colony of look-alikes. Rapid copier goes from 2 to 106 bodies in 1,250 steps on a 256 × 256 world |
| Ring glider's relatives | Gliders from a walk through nearby working rules: 28 verified, at 0.3–2.55 cells per time unit |
| Strict search finds | New creatures from MAP-Elites with the strict robustness score |
| Robust archive | The best creature in each behaviour niche from the first robustness search |
| Stable populations | Schools of cells that hold their number without dying out or filling the world |

## Experiments on the page

- **Strict robustness score:** three random starts, steady to step 3,000, healing a standard wound, and a shifted-copy control that catches creatures tipped over by rounding. Badges in the zoo show this score.
- **Neighbourhood:** 296 one-parameter variants of the Ring glider (79% still glide), plus a scatter plot of its relatives.
- **Collisions:** two Ring gliders always fuse and flood the world, even running side by side 32 cells apart. Rosette drifters mostly steer away from each other.
- **Reefs:** a matrix of pairs across three coupling strengths, plus multi-species reefs. Pairs that coexist do not guarantee that a group will.
- **Predators and prey:** a parasite coat and an engulfer. No sustained population cycles were found.

## Tools

- **Wound:** disc, square, slash, ring or scatter, with adjustable size and strength. A **wound test** measures recovery over 1,000 steps.
- **Place:** stamp up to four species into one world, rotated in 90° steps.
- **Zoom:** pinch, scroll wheel, buttons or the keys `+` `−` `0`. Zoomed out, the wrapping world repeats with dashed seams. Pan with two fingers or the Pan tool.

The simulation runs in a Web Worker. The browser engine matches the Python simulator to one decimal place of mass over 300 steps. Long runs still drift apart, because small rounding differences grow.

## Source (`lab/`)

| File | Role |
|---|---|
| `lenia.py` | Batched numpy/FFT simulator: genome decoding, rollouts, torus-aware body counting |
| `reef.py` | Multi-species world with per-species sensing |
| `illum.py` | Novelty illumination (the paper's search loop, with the hand-built embedding) |
| `robust.py`, `strict.py` | MAP-Elites with the round-2 and strict robustness scores |
| `sweep.py`, `ridge.py` | One-parameter neighbourhood map and the ridge walk |
| `replic.py`, `divide.py` | Self-replicator and balanced-population searches |
| `pp.py`, `friendly.py`, `reefexp.py`, `collide.py` | Predator–prey, reef-friendliness, reef-pair and collision experiments |
| `engine.js`, `sim.js` | Browser engine and simulation controller |
| `page2.html`, `build3.py` | Page template and the script that assembles `index.html` |

The search outputs (about 300 MB of pickles) are not committed. To rebuild `index.html`, run the experiments first. Every creature's rules and starting state are embedded in `index.html` itself.

To try a foundation model, replace `illum.embed()` with a CLIP image embedding of rendered frames. The rest of the loop works on any embedding vector.

Requirements: Python 3 with numpy and scipy for the experiments; any modern browser for the page.
