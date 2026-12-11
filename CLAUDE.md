# DeePC Sandbox — data-enabled predictive control on simulated plants

A DeePC controller (Coulson, Lygeros & Dörfler 2019) on a simulated plant typed as equations; what
it is and how it runs: `README.md`. Only advisory rules live here; a checked rule lives in its
test, whose docstring carries its incident. Each rule cites what holds it: an incident in
`docs/project/failures.md` (`[D1]`–`[D18]`), a sibling's (BESS `[B…]`, RCWS `[A…]`), or a
test; a rule without its incident degrades into a slogan. When in doubt, the rules win.

## Where things go: one home each

| Kind | Its one home |
|---|---|
| Where the work stands; what waits for the developer; what is left | dim-sous/project-notes (private), `deepc/status.md` |
| Finished work | the pull requests and `git log --first-parent` |
| Events with no pull request | dim-sous/project-notes, `deepc/log.md`, one line each |
| How to talk to the developer | dim-sous/project-notes, `how-we-work.md` |
| How to work here | this file, its length held by `test_claude_md_stays_within_its_heft_budget`; a checked rule in its test; a procedure in a skill (the `notes` plugin's) |
| What it is, how it works, how to run it | `README.md`; `devkit/README.md`; each equation with its source in `docs/math.md` |
| Decisions and why | `docs/project/decisions.md` |
| What was measured | the run's record; a number at its point of use, with what was observed |
| What went wrong | `docs/project/failures.md`; a rule cites its incident |
| Plans | the plan file: the work in progress; gone when merged |
| The project explained to the developer | dim-sous/project-notes, `deepc/explained.html`, made when asked (`/notes:explain`) |
| Claude's memory | `.claude/memory/`: facts about the machines only |

Changing this table is a decision, entered in `decisions.md`. Every session reads `status.md` first
(the `notes` plugin shows it; a cloud session attaches dim-sous/project-notes), or says at the
start that it cannot reach it. A branch ends with `/notes:close-branch`.

## Commands

- Python through uv only, 3.13 as pinned: `uv run pytest …`, `uv run python …` — never a venv
  python. For parallel jobs `uv sync` once, then `uv run --no-sync`. After pulling a branch
  that moved packages, `uv sync` once (the editable install records the package list).
- Entry points: `uv run deepc run <piece> [--set k=v] [--sweep k=a,b]` (one record per run under
  `results/<piece>/`), `uv run deepc draw <record.json>…` (stills), `uv run lab [--no-open]` (the
  Lab; it computes nothing); flags and examples: `devkit/README.md`.
- The suite: `uv run pytest`, whole — it runs LOCALLY and IS the PR gate. Its safety net,
  `tests/reference/`, is remade only by `uv run python -m tests.reference.make`, on a branch
  that means to move the numbers, whose PR says so, or on the computer that is to hold it.

## Workflow

- One branch per gap (group similar ones), landed through a GitHub PR — merge commit, never
  squash/rebase. Merge only after the suite is green LOCALLY. Branch deleted on merge; the
  clean read of `master` is `git log --oneline --first-parent`.
- **Pause before git on something the developer can JUDGE:** run the code review yourself
  (`/code-review`; say so in the PR), then hand off IN THE LAB — the address with its runs and
  charts open, what to click, what each chart shows; never an image file — or say plainly there
  is nothing to drive. No git write until they say so, each time; an earlier approval does not
  carry over. Skill: `notes:branch-handoff`. (BESS `[B6, B7]`)
- Propose, then plan mode, then build: a short what/why/risks/dependencies note before any
  code, plan mode for anything non-trivial. One gap per branch; the smallest change that
  closes it, its cost in lines and compute time named; no abstraction for a future no branch
  needs yet.
- A refactor proves itself by NOT changing the numbers: the safety net, bit for bit on the
  computer that made it, else within its tolerance, said so; a key's presence proves nothing. `[B4]`
- Name the conditions every number came from — the plant, the scenario, the seed, the
  duration, and every setting off its default, stated in full; a default config is a posture,
  not a neutral one; a run at one condition is that condition, not a capability. `[D1]`
- A method changes `docs/math.md` with it, each citation marked until checked against its source.
  A measured number is never transcribed into prose, where it goes stale unread. (BESS `[B3, B5]`)
- Git is the only sync between computers; ignore only regenerable or machine-specific files,
  and `references/` (the papers): the repository is public.

## Architecture

Layout is where files live; architecture is what depends on what — keep the two words apart.
Three roots, one direction, as BESS's: `src/` is the controller a real system would run, `tools/`
the simulated world it never sees on hardware, `devkit/` the bench (`devkit/README.md`) on RunLab,
which holds the records, charts, `deepc` command and Lab, taken by a range in `pyproject.toml` at
the commit `uv.lock` holds: a change to those is made in RunLab, of which DeePC uses only what its
README lists for a project (`tests/test_bench.py`). Imports run `src ← tools ← devkit` and stay
flat (`import deepc`, never `import src.deepc`), held by `tests/test_roots.py`; inside devkit, by
`tests/test_devkit_layers.py`.

The judgment calls no test can make yet:

- A change in A must not require a change in B — when a change forces an edit somewhere it has
  no business reaching, the coupling is the defect, not the edit. `[D5]`
- The controller names no plant: it receives values (data, outputs, constraints), never a plant
  class (the import half is held by `tests/test_roots.py`).
- One block, one package; one file per variant, and the block's registry is the only place
  that knows which exist. Code nothing calls goes. `[D8]`
- A setting the run did not use is refused or recorded as unused, never accepted. `[D1, D11]`
- One quantity, one formula: the output the training data holds and the one the loop gives the
  controller come from one function, or the divergence is declared where it lives. `[D4, D10, D12]`
- A number is stated once, where it is used, with its source; everything else reads it.
- Any value a block computes is surfaced with one line — kept by the record, plotted by the
  Lab, with no other edit (RCWS `dd18796` took ten files).
- After any move, search code, docs and settings for the old names (RCWS #159).
- The words a Lab user reads — labels, chart names, legends; no hovers but a greyed control's
  reason and a chart's own (decision 5 of RunLab's `design.md`) — follow the developer's pattern
  (2026-11-11): inputs u1…, outputs y1…, states x1…, time t, everywhere; no units; a capital
  first for words, no articles, acronyms and the standard mathematical terms; the page's own in
  `devkit/harness/words.toml`, the rest in `docs/project/lab-words.md`; on their word (RCWS #96).

## Conventions & invariants

Break these and the results are worthless: evidence over judgement · no cheating · independent
truth. Break these and the work needs redoing: realism kept · literature-grounded · compute
cost named. Re-read this section before writing a COMMENT or README line that says what the
code does, and before adding any ERROR HANDLING, fallback or guard.

**Evidence over judgement — you are a programming assistant, NOT a scientist.** Never assert a
physical, mathematical or engineering explanation as established. The permitted moves:
reproduce the cited reference and locate the difference; quote what a named source says; or
say "I don't know — here is the experiment", then run it. One rule, four faces:

- In prose — README, PR bodies, commit messages: a claim about the code is checked against the
  source the day it is written. The README's "claims from before the rebuild" stay unverified
  until a record re-measures them. `[D1]`
- In code — a comment states what the code DOES, checked against the lines below it;
  identifiers name the condition, never its cause. `[D6]`
- In figures — they DESCRIBE, never conclude (skill `notes:figure-conventions`): axis labels
  name the quantity (t, u1, y1, x1), no units; a legend naming every trace when more than one,
  nothing else, no title. A bound names the quantity it bounds. `[D7]`
- In error handling — fail LOUD: no swallowed exceptions, no stand-in answer for one the code
  failed to compute. A solver status is counted by its own name in the record, and a fallback
  is counted where it happens. `[D2, D3]`

The comment rule — four kinds, nothing else: (1) function/parameter/return doc with units;
(2) a citation (source + page or equation); (3) a `# MISMATCH` flag where the code knowingly
departs from the plant or the cited method, saying what it does instead; (4) a decision with
its observed consequence. State what was observed, never what it means.

- No cheating — name it *data leakage*: the plant's state generates its outputs, the scores and
  the plots; it reaches the controller only as the output the plant reports. `[D4]`
- Realism kept: the plant is never tuned to make the controller look right; its step, noise
  and limits are the plant's, set apart from the controller's settings. `[D1]`
- Independent truth (the *inverse crime*): a controller scored on the plant, seed and noise its
  data came from is scored on its own data source. Say so in every such number; prefer
  conditions the data never saw.
- Compute cost is part of the result: solve time and its spread are summary numbers in every
  record, not a footnote.
- Literature-grounded: when the thing exists in the literature (regularised DeePC, online
  Hankel updates, persistency of excitation), find the established method BEFORE designing;
  cite it where it is used; a departure from it is declared. `[D9, D13–D17]`
- Every guard makes a failure less legible: a new clip, fallback, threshold or relaxation must
  earn its place, states its source, and defaults to reporting, not acting. `[D3, D5]`
