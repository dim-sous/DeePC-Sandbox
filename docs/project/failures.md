# The failures the rules were written after

`CLAUDE.md` states the rules. This file keeps the incidents, because **a rule without its
incident degrades into a slogan** — every rule tagged `[D…]` was written after something here
was found in this repository. Rules taken from the sibling repositories cite theirs (BESS
`[B…]`, RCWS `[A…]`).

Referenced from `CLAUDE.md` as `[D1]`–`[D18]`. The labels are stable: add new ones, do not
renumber. Each entry states what was observed, with the lines; what it means is the rule's job.

D1–D8 were found on 2026-11-10, reading the code at `45dc91b` (untouched since 2026-05-29) and
running its own functions. D9–D12 were found the same day while writing `METHODS.md` (now
`docs/math.md`) from the code at `3067d03` (the same code), D12 by its code review. D13–D17 were
found on 2026-11-11, reading the papers `METHODS.md` cites (its References, arXiv versions;
numbers in brackets refer to that list). On 2026-11-11 the layout move put the code
under `src/`, `tools/` and `devkit/`: every path and line number here was re-pointed from
`c257f5f` to the new files by matching each line's text, so each still names the same code. **D1–D3
are fixed** (PRs #8 and #9, at the end of each entry); until 2026-11-17 none of the others was: the
safety net (`c7f4569:tests/reference/`) froze each as it behaved, each waiting for the Lab to show it
before a branch fixed it and moved the frozen numbers on purpose. `run.py` and its HTML report were retired
in PR #10; a line of `run.py` named here is a line of it as it was.

The kinematic bicycle was deleted on 2026-11-11 (branch `delete-bicycle`; the developer: "i do not
remember where i found the model and i dont trust it"), and with it the loop's position lines,
which only it used, and its frozen files. A pointer into any of them names a commit that held
it, `<commit>:<path>:<line>` (read it with `git show c71826d:tools/plants/bicycle_model.py`): in
D1–D3, the commit before each fix their pointers already named; elsewhere `c71826d`, the last. A
number measured on the bicycle is a number of it as it was. The pointers of D4 on were re-pointed
to the branch's files by matching each line's text. **D7 is closed** by the deletion.

On 2026-11-17 the rewrite's third branch, framework only (the developer: "No math-based
edit/decisions yet, only framework/structure work"), deleted the old pipeline: the plant class and
its scenarios, the dataset piece, the bench's simulation code, `tune.py`, the old closed loop and the
safety net that froze them. The new closed loop runs on one open-loop run and samples its plant by
the open-loop run's own functions. A pointer into a deleted file names `c7f4569`, the last commit
that held it. **D4, D9, D10, D12 and D15 are closed** by the deletion and the new loop, each said at
the end of its entry; **D5, D11, D16 and D17** are in code no piece reaches since, kept in `src/`
until the maths phase (D8). D18 was found by that branch.

---

## D1 — `--Ts` never reaches the plant

- Line 558 of `run.py` and `c7f4569:tune.py:331` build the plant with no arguments, so it integrates at its
  constructor's default step: bicycle `Ts = 0.1` (`768612f:tools/plants/bicycle_model.py:95`, used at `:182`),
  coupled masses `Ts = 0.05` (`c7f4569:tools/plants/coupled_masses.py:38`, discretised at `:73`).
- `build_deepc_config` sets the config's `Ts` from the plant, then lets the override replace it
  (`c7f4569:devkit/sim/config.py:22-23`). What reads the config's `Ts`: the step count
  (`src/deepc/config.py:63`), the reference's spacing (`c7f4569:devkit/sim/scenarios.py:31`), the results' time
  axis (`c7f4569:devkit/sim/simulation.py:179`) and the report's plots (lines 113 and 586 of `run.py`,
  line 480 of `bicycle_model.py`). What reads the plant's: its own step, the excitation signals
  (`768612f:tools/plants/bicycle_model.py:352`, `c7f4569:tools/plants/coupled_masses.py:268`) and the data-collection
  reference (`c7f4569:devkit/sim/data_generation.py:53`).
- `c7f4569:tune.py:62` searches `Ts` over [0.02, 0.2] through this path; the README's example runs
  `--Ts 0.039` (README, Quick Start); the old CLAUDE.md held the lesson "Sampling time (Ts)
  dominates tracking accuracy more than any regularization parameter". No record of the runs
  behind the lesson exists.

Measured with the repository's functions as `run.py` calls them — bicycle, scenario `default`,
seed 42, `sim_duration` 10 s (default 60 s), every other setting at the plant's default:

| `--Ts` | config `Ts` | plant `Ts` | steps | plant travel in x | reference travel in x | `rmse_position` |
|---|---|---|---|---|---|---|
| (default) | 0.1 | 0.1 | 100 | 64.2 m | 50.7 m | 6.84 m |
| 0.039 | 0.039 | 0.1 | 256 | 101.5 m | 50.2 m | 39.3 m |

Coupled masses, same conditions (`sim_duration` 10 s, default 30 s), `--Ts 0.1`: config 0.1,
plant 0.05, 100 steps.

Rules: a setting the run did not use is refused or recorded as unused, never accepted silently;
name the conditions every number came from; the plant is never tuned to make the controller
look right.

**Fixed 2026-11-11, PR #8.** The pointers above name the code before the fix (`768612f`).

- T_s is a setting of the dataset piece, the plant's step: `plant_of`
  (`c7f4569:devkit/harness/dataset/run.py`) builds the plant at it, for the dataset run and for every
  closed loop on that run. The closed loop has no T_s of its own.
- `build_deepc_config` refuses a `Ts` override (`c7f4569:devkit/sim/config.py`); `run.py --Ts` builds the
  plant at it; each `c7f4569:tune.py` trial builds its plant at the trial's T_s.
- Held by the two `[D1]` tests in `c7f4569:tests/test_harness.py`. No frozen number moved: the safety
  net's cases run at the plants' own steps.
- Open: both plants integrate by forward Euler at T_s itself (`docs/math.md` §1), so a run at
  another T_s also integrates the plant at another step. **Gone 2026-11-17** with the plant class:
  the typed system integrates by RK45 with the input held over T_s (`docs/math.md` §10).

## D2 — an inaccurate solve counted as optimal

- Line 85 of `run.py` and `c7f4569:devkit/sim/simulation.py:195` count a status as optimal when it contains the word
  `"optimal"`, so OSQP's `optimal_inaccurate` counts.
- The frozen `bicycle-default` loop (`4d417f9:tests/reference/bicycle-default.npz`, 5 s) holds 3
  `optimal_inaccurate` of 50 statuses; `bicycle-noise-adaptive` 4 of 50,
  `bicycle-online-hankel` 3 of 50. `compute_metrics` reports each as 100 % optimal.
- Measured at 10 s (conditions as D1): bicycle 3 of 100, coupled masses 1 of 200, both
  reported 100 %.

Rules: fail loud — a solver status is counted by its own name in the record, never folded
into another.

**Fixed 2026-11-11, PR #9**, with D3. The pointers above name the code before the fix (`4d417f9`).

- One function, `solve_counts` (`c7f4569:devkit/sim/simulation.py`), counts every status by its own name;
  the loop's printed line, the closed-loop piece and the metrics `c7f4569:tune.py` scores by read it
  (`run.py`'s metrics until PR #10). `optimal_solve_pct` counts `status == "optimal"` only.
- The safety net moved on purpose: `run-py-bicycle.json`'s (`metrics-bicycle.json` since PR #10)
  `optimal_solve_pct` went from 100 to 90 (3 `optimal_inaccurate` of 30 solves), and both
  metrics files gained the counts. No frozen array moved.
- Held by `tests/test_solve_outcomes.py` (`[D2]`) and the frozen metrics
  (`c7f4569:tests/reference/metrics-*.json`).

## D3 — failures that make no sound

- `src/deepc/controller.py:260` catches every exception from the OSQP solve, `Exception`
  included, and solves again with SCS (`:261-262`); nothing records that it happened.
- `src/deepc/controller.py:280-281`: when the solve leaves no solution, the controller returns
  an input of zeros and the loop applies it to the plant.
- The persistent-excitation check prints a warning and the controller is built anyway
  (the print at line 36 of `regularization.py` and lines 75-77 of `controller.py`, at `4d417f9`).
- `c7f4569:tune.py:96-98` turns any exception in a trial into the score 1e6; `c7f4569:tune.py:87` does the
  same for a NaN or infinite score.

Rules: fail loud — no swallowed exception, no stand-in answer for one the code failed to
compute; a fallback is counted in the record; every guard makes a failure less legible.

**Fixed 2026-11-11, PR #9**, by reporting; the two fallbacks stay. The pointers above name the
code before the fix (`4d417f9`).

- The controller catches `cvxpy.SolverError` only, retries it with SCS, and names the solver that
  answered on each solve; any other exception reaches the caller.
- A solve that leaves no solution is flagged where the zero input is returned. The closed-loop
  record keeps both per solve (`solvers`, `zero_input`) and counts them (`solves_by_<solver>`,
  `zero_inputs_applied`), as do the metrics `c7f4569:tune.py` scores by.
- The excitation check returns its rank; the controller keeps it and $L\,m$, the closed-loop
  record keeps both in `constants` and the metrics `c7f4569:tune.py` scores by as numbers; the controller prints
  nothing.
- `c7f4569:tune.py`: a trial that raises, or scores NaN or infinity, stops the study.
- Held by `tests/test_solve_outcomes.py` (`[D3]`). Open: whether the SCS retry and the zero input
  should stay at all, or a failed solve stop the run.
- Found while remaking the safety net for this fix: `c7f4569:tests/reference/make.py` ran
  `git status -- src tools devkit run.py` from `c7f4569:tests/reference/`, where those paths match
  nothing, so every manifest recorded `code_changed: []`. It runs from the root now.

## D4 — one measurement, two formulas

- Training data: the recorded output is the plant's error plus Gaussian noise of
  `noise_std_output` (`c7f4569:devkit/sim/data_generation.py:61-62`).
- The baseline controller that runs during data collection reads the error before any noise
  is added (`c7f4569:devkit/sim/data_generation.py:54-56`).
- Closed loop: the output DeePC receives is the error with no noise
  (`c7f4569:devkit/sim/simulation.py:87`, `:147`).

Rules: one quantity, one formula, or each divergence declared where it lives (`# MISMATCH`);
the controller receives only what the plant reports.

**Closed 2026-11-17** (the rewrite's third branch): the open-loop run's outputs and the closed
loop's are both $h(x_k)$ plus noise of the open-loop run's σ, by one function
(`tools/system/step.py`, `measure`); no baseline controller acts in the data. Held by
`tests/test_closed_loop.py`.

## D5 — the online Hankel gate reads a switch it does not name

- Under `online_hankel`, a column is added only while the mean of the noise estimator's
  standard deviations is below `1.0` (`c7f4569:devkit/sim/simulation.py:150-153`); no source states the
  threshold.
- The estimator is updated only under `noise_adaptive` (`c7f4569:devkit/sim/simulation.py:113-115`).
  Without it, its standard deviations stay at their initial zeros and the gate passes at
  every step.

Rules: a change in A must not require a change in B; a guard states its source and defaults
to reporting, not acting.

**Unreachable since 2026-11-17:** no piece offers `online_hankel` or `noise_adaptive`; the code
stays in `src/deepc/` (D8).

## D6 — comments that describe other code

- `src/deepc/online_hankel.py:53`: "max_cols: 0 means use offline size + sim_steps headroom";
  the lines below use the offline size alone.
- `c71826d:tools/plants/bicycle_model.py:28`: the reference point is the "nearest waypoint"; the loop passes
  the waypoint at the current step's index (`c7f4569:devkit/sim/simulation.py:147`, `path[step_idx]`).

Rules: a comment states what the code does, checked against the lines below it, the day it is
written.

## D7 — the bicycle's output bounds sit on the speed error

- `c71826d:tools/plants/bicycle_model.py:197-199` bounds `e_velocity` (speed minus reference speed) to
  [0, 10], so with the bounds active the controller is asked to keep the speed at or above the
  reference speed.
- They are active only while `lambda_out > 0` (`src/deepc/controller.py`, the output-constraint
  block); every plant's default is 0.

Whether bounds on the speed itself were meant is the developer's question; the code does not
say.

**Closed 2026-11-11, branch `delete-bicycle`:** the bicycle was deleted, unanswered. The plant left,
the coupled masses, declares no output bounds (`c7f4569:tools/plants/coupled_masses.py:135-136`).

Rules: a bound names the quantity it bounds, with its unit.

## D8 — code nothing calls

`DeePCConfig.Q` and `.R` (`src/deepc/config.py:70`, `:74`), `build_data_matrices`
(`src/deepc/hankel.py:40`; `src/deepc/online_hankel.py` splits the blocks itself),
`SlidingHankelWindow.get_pe_rank` and `.get_sigma_min` (`src/deepc/online_hankel.py:145`,
`:148`), `BicycleModel.position`, `.heading`, `.speed` (`c71826d:tools/plants/bicycle_model.py:144-153`), and
the locals `rmse_x1`, `rmse_x2` (`c7f4569:tools/plants/coupled_masses.py:197-198`). Found by searching the
repository for each name's callers. The `BicycleModel` properties went with the bicycle (branch
`delete-bicycle`); the rest stand.

Rules: no code stays that the developer cannot explain; one variant, one file, and the
registry is the only place that knows which exist.

**2026-11-17:** `rmse_x1`, `rmse_x2` went with the plant class. `build_data_matrices` is now
called by a test (`tests/test_closed_loop.py`). `constraints_to_arrays` and `Constraints`
(`src/deepc/constraints.py`) are called by nothing since. The noise-adaptive and online-Hankel variants
(`src/deepc/noise_estimator.py`, `DeePCController.update_robustness` and `.update_hankel`,
`SlidingHankelWindow`'s sliding) and the controller's rate and output-bound blocks are reached by no
piece since; kept on purpose, unedited, until the maths phase (the developer: "No math-based
edit/decisions yet, only framework/structure work").

## D9 — Hankel columns that join two runs

- The training data is collected in episodes, each starting from its own reset state
  (`c7f4569:devkit/sim/data_generation.py:44`), and the episodes are stacked end to end into one record
  (`:70`). The Hankel matrix is built over the stacked record
  (`src/deepc/online_hankel.py:49-50`, through `src/deepc/hankel.py:6-37`), so a column whose window
  spans an episode boundary holds samples from two episodes.
- Counted at the plants' defaults (5 episodes; bicycle `T_data` 400, $L$ = 18; coupled masses
  `T_data` 600, $L$ = 24): 68 of the bicycle's 383 columns and 92 of the masses' 577 span a
  boundary.
- The same holds for the online window (`online_hankel`): its buffer is seeded with the last
  $L - 1$ training samples (`src/deepc/online_hankel.py:79-82`) and then receives the loop's
  samples from step `hankel_warmup_steps` on (default 100), so its first $L - 1$ online columns
  join the end of the training data to the loop.

- The literature's construction for several datasets, found 2026-11-11: the mosaic-Hankel matrix,
  one Hankel block per dataset side by side ([6, Definition 2, eq. (8)], with the fundamental
  lemma extended to it in [6, Theorem 2]; [3, Definition 3, eq. (4)] uses the same). Measured on
  the frozen training data (`c7f4569:tests/reference/*-data.npz`; seed 42, plant defaults), the
  per-episode mosaic of the inputs has full row rank at order $L$: 48 of 48 rows over 485
  columns for the coupled masses, 36 of 36 over 315 for the bicycle.

Rules: literature-grounded — several datasets are combined the way the literature does it
(`docs/math.md` §3); a data matrix states what each of its columns holds.

**Closed 2026-11-17:** the closed loop builds its Hankel matrices from one open-loop run, one
trajectory from one initial state; the online window is reached by no piece.

## D10 — the loop and the data align the reference differently

- Closed loop: after step $i$ the state, at time $(i+1)T_s$, is compared with waypoint $r_i$,
  computed at time $iT_s$ (`c7f4569:devkit/sim/simulation.py:84-89`, `:145-147`; the scenarios'
  $t_k = kT_s$, `c71826d:tools/plants/bicycle_model.py:267-309`).
- Data collection (bicycle): after step $k$ the state is compared with the nominal waypoint at
  $(k+1)\,v_{ref}T_s$ (`c71826d:tools/plants/bicycle_model.py:353-356`, `c7f4569:devkit/sim/data_generation.py:53-61`), the
  same instant.
- The bicycle's position RMSE compares positions at equal times
  (`c71826d:devkit/sim/simulation.py:89`, `:214`; `c71826d:tools/plants/bicycle_model.py:256-257`).
- Not measured.

Rules: one quantity, one formula — the output the data holds and the output the loop gives the
controller come from one function, or the divergence is declared where it lives.

**Closed 2026-11-17:** the data and the loop measure $y_k = h(x_k)$ by one function at the
same sample, and the loop's reference is typed in $t$ and read at $t_k = kT_s$
(`devkit/harness/closed_loop/run.py`).

## D11 — a tightening that enters no constraint

- Under `noise_adaptive` the loop computes an output-bound tightening from the noise estimate
  and passes it to the controller every step (`c7f4569:devkit/sim/simulation.py:124-127`).
- The tightening enters only the soft output bounds, which the QP holds only when
  `lambda_out > 0` (`src/deepc/controller.py:180-197`), and only on outputs with a finite bound
  (`:185-186`). Every plant's default is 0, so at the defaults it enters no constraint; only the
  scaling of `lambda_g` and `lambda_y` acts. The coupled masses have no output bounds
  (`c7f4569:tools/plants/coupled_masses.py:135-136`), so for them it enters no constraint at any `lambda_out`.

Rules: a setting the run did not use is refused or recorded as unused, never accepted.

**Unreachable since 2026-11-17** (as D5).

## D12 — training inputs the plant never applied

- During data collection the input $u_k$ = baseline + excitation is passed to the plant
  (`c7f4569:devkit/sim/data_generation.py:57-58`) and recorded as it was passed (`:64`). The bicycle clips
  its inputs inside its step (`c71826d:tools/plants/bicycle_model.py:160-161`) to $|\delta| \le 0.5$ rad and
  $a \in [-1, 1]$ m/s²; its excitation alone reaches ±0.5 rad and ±2.5 m/s²
  (`c71826d:tools/plants/bicycle_model.py:317-340`).
- In the frozen bicycle training data (`c71826d:tests/reference/bicycle-data.npz`; seed 42, plant
  defaults, `T_data` 400) 12.0 % of the steering samples and 33.8 % of the acceleration samples
  lie outside the clip. In the coupled masses' (`c7f4569:tests/reference/coupled_masses-data.npz`) none
  do.
- The Hankel input blocks are built from the recorded inputs (`src/deepc/online_hankel.py:49`).

Rules: one quantity, one formula — the input the data records is the input the plant applied,
or the divergence is declared where it lives.

**Closed 2026-11-17:** the controller's data is an open-loop run, which records the input the
plant applied, after the clip (`devkit/harness/open_loop/run.py`, since PR #15).

## D13 — persistency of excitation checked at a lower order than the lemma asks

- The code checks $\mathrm{rank}\, H_L(u) \ge Lm$, order $L = T_{ini} + N$
  (`src/deepc/regularization.py:29-30`, called at `src/deepc/controller.py:77-78`).
- [1, §V-A] assumes the input "persistently exciting of order $T_{ini} + N + n(\mathcal B)$";
  [1, Lemma 4.2] and [6, Theorem 1] state the lemma under order $t + n(\mathcal B)$ and $n + L$.
- Measured on the frozen training data (`c7f4569:tests/reference/*-data.npz`; seed 42, plant defaults),
  the stacked inputs have full row rank at both orders: coupled masses 48 of 48 at $L$ = 24 and
  56 of 56 at $L + 4$ = 28; bicycle 36 of 36 at $L$ = 18 and 44 of 44 at $L + 4$ = 22 (4 is the
  state dimension; the lemma is stated for linear systems, which the bicycle is not).

Rules: literature-grounded — a condition the method rests on is checked as the source states it.

## D14 — the regulariser on $g$, and no low-rank step

- Both plants default to `reg_norm_g = "L2"` (`c71826d:tools/plants/bicycle_model.py:202-216`,
  `c7f4569:tools/plants/coupled_masses.py:139-153`), which the QP implements as the squared 2-norm,
  `cp.sum_squares(self.g)` (`src/deepc/controller.py:137-140`).
- [1, eq. (8)] regularises with $\lambda_g \lVert g \rVert_1$; [2, Remark 4.3] pairs robustness in
  the 2-norm sense with regularising by the 2-norm itself.
- [1, eq. (8)] also replaces the data matrix by "a low-rank matrix approximation" of it; the code
  builds its blocks from the raw Hankel matrix (`src/deepc/online_hankel.py:49-50`, `:86-90`).

Rules: literature-grounded — a departure from the cited method is declared where it lives
(`# MISMATCH`).

## D15 — tracking on errors with a zero reference

- [1, eq. (6)] penalises $\lVert y_k - r_{t+k} \rVert_Q^2$, with $y$ the system's outputs and $r$
  the reference.
- The code's outputs are errors against a reference (`c71826d:tools/plants/bicycle_model.py:44-49`,
  `c7f4569:tools/plants/coupled_masses.py:127`) and its cost reference is zero (`c7f4569:devkit/sim/simulation.py:132`); the
  training errors are taken against a nominal reference (bicycle: a straight line at $v_{ref}$,
  `c71826d:tools/plants/bicycle_model.py:353-356`; coupled masses: zero), the closed-loop errors against the
  scenario's (`c7f4569:devkit/sim/simulation.py:147`).
- The old CLAUDE.md recorded this as a lesson ("use error-based or shift-invariant outputs"),
  backed by no record (README, "Claims from before the rebuild").

Rules: literature-grounded — a departure from the cited method is declared where it lives and
re-measured against the method it departs from.

**Closed 2026-11-17:** the closed loop tracks a typed reference $r$ with the system's outputs,
$y_{ref} = (r(t_k), \dots, r(t_{k+N-1}))$ (`devkit/harness/closed_loop/run.py`).

## D16 — a noise-adaptive rule the cited paper does not state

- `src/deepc/noise_estimator.py:1-5` cites arXiv:1903.06804 ([2]) for scaling "the Wasserstein
  robustness radius (lambda_g, lambda_y)" from estimated noise. The code multiplies
  `lambda_g` and `lambda_y` at every step by $\mathrm{clip}(\mathrm{mean}(\hat\sigma)/\sigma_0, 1, 10)$,
  $\hat\sigma$ from a window of its own prediction residuals, and tightens the output bounds
  (`c7f4569:devkit/sim/simulation.py:113-127`, `src/deepc/noise_estimator.py:36-46`).
- [2] relates $\lambda_g$ to the radius $\epsilon$ (after [2, Theorem 4.2]), says to choose
  $\epsilon$ "in a data-driven fashion" ([2, Remark 4.1]), and in [2, §V] fixes $\epsilon$ for a
  run and compares runs over 15 random simulations per $\epsilon$. Its text, searched for
  "estimat", "tighten" and "adaptive" (`pdftotext` of arXiv v2) and read around each hit, mentions
  neither an online noise estimate nor an output tightening.

Rules: literature-grounded — a citation names the source of what the code does, and a rule of
our own is said to be ours.

**Unreachable since 2026-11-17** (as D5).

## D17 — an online window cited to a paper that describes another

- `src/deepc/online_hankel.py:9` cites arXiv:2407.16066 ([3]). The code slides a fixed-width
  window, dropping the oldest column for each new one (`src/deepc/online_hankel.py:109-114`),
  and gates updates on the noise estimate (D5).
- [3, Algorithm 1] grows a mosaic-Hankel matrix and keeps a new column only if the minimum
  non-zero singular value stays at or above a threshold; [3, §III-B] reduces its order by a
  numerical SVD. [3, §I] attributes the sliding window to Baros et al. (*Automatica* 138, 109926,
  2022, its reference 18; not read here) and says that method "requires a PE control input in
  real-time".

Rules: literature-grounded — a citation names the source of what the code does.

**Unreachable since 2026-11-17** (as D5).

## D18 — the fallback solver finds no solution with infinite rate bounds

- The closed loop hands the controller $\pm\infty$ as the input-rate bounds, the open-loop run
  holding none (`devkit/harness/closed_loop/run.py`); the controller writes them into the QP as
  constraints all the same (`src/deepc/controller.py:169-178`). The old plant class handed it ±2
  (`c7f4569:tools/plants/coupled_masses.py:48`).
- Measured 2026-11-17 on the default system run and an open-loop run on it at $T$ = 300 (seed 42,
  every other setting at its default), the closed loop's default controller settings, one solve
  from rest with the solver set to SCS, the controller's fallback: with $\pm\infty$ rate bounds,
  status `unbounded_inaccurate`, no solution, 41.2 s; with $\pm 10^6$, `optimal`, 0.0 s to one
  decimal. OSQP with $\pm\infty$ answered `optimal` at all 40 solves of a 2 s closed loop on the
  default system and open-loop runs ($T$ = 600, loop seed 1, every other setting at its default).
- With no solution the closed loop stops (the developer, 2026-11-17), so a `SolverError` from OSQP
  would stop the run where the old plant's loop went on with SCS's answer.
- Measured 2026-11-17, on a scratch copy of the controller that leaves the infinite rate rows out
  of the QP: both closed-loop cases of the safety net (`tests/reference/`) matched byte for byte,
  and SCS answered `optimal` at once on the solve where it had found no solution in 41.2 s.

Rules: fail loud — a fallback is counted where it happens.
