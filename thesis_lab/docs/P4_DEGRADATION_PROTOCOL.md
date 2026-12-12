# P4 protocol: degradation pipeline

Written before implementation. Source: proposal §7.3 and Table 3.
Anything the proposal leaves open is stated below as an interpretation, with its reason, and logged in DECISION_LOG.

## Rules that apply to every defect

1. Defects are applied **only to a copy of the training subset**. The test set and the pool are never passed to a defect function (checked).
2. **One defect per condition** (no combinations), as in proposal §7.3.
3. **Exact severity, not approximate.** For example, "20% label noise" at n = 100 means exactly 20 labels are flipped, not "each label flipped with probability 0.2". This removes one source of noise from the dose–response curves.
4. **Nested severities.** For a given seed, the rows (or cells) corrupted at 10% are a subset of those corrupted at 20%, and those at 20% a subset of those at 30%. Each step in severity therefore adds damage to the same draw, rather than drawing new damage. This makes the slope estimates for RQ2 cleaner.
5. **Seeded and reproducible.** Randomness comes from `np.random.default_rng([seed, defect_salt])`, so the same seed always produces the same damage, and different defects do not reuse the same random stream.
6. Severity 0 returns the training data **unchanged** (checked).

## Defect 1: label noise

- Severities: 0, 10, 20, 30% (proposal).
- Operation: draw one random permutation of the n rows, and flip the labels (0↔1) of the first round(rate × n) rows.
- This is symmetric (uniform) noise: every row has the same chance of being flipped, whatever its class.

## Defect 2: class imbalance

- Ratios (majority:minority): n = 100 → 1:1, 2:1, 4:1; n = 250 → also 6:1; n = 500 → also 8:1 (proposal Table 3).
- The "majority" class is the dataset's naturally larger class.
- **Interpretation (D-12): fixed n.** The training subset is drawn from the pool with exactly n_min = round(n / (ratio + 1)) minority rows and n − n_min majority rows.
  - **Why:** the proposal's floor of "about 20 minority instances" fits exactly with fixed n: at n = 100 and 4:1 the minority is 20 (80/20). Under-sampling the existing subset would instead shrink n, which would confound imbalance with sample size.
  - **Consequence:** imbalance subsets are drawn from the pool rather than by corrupting the stratified clean subset. The 1:1 (balanced) level is the lowest-severity reference for this defect.
- Minority floor: n_min ≥ 20 for every configured ratio (checked). A condition the pool cannot supply (for example, balanced n = 500 on Pima) raises an error and is recorded as infeasible, not silently changed.

## Defect 3: feature corruption

- Numeric columns: in each column, independently, exactly round(rate × n) cells are replaced with draws from N(μ, σ). μ and σ are that column's mean and SD **on the training subset**. Rates: 0, 10, 20, 30%.
- **Plausible range (D-14):** replacement values are clipped to the column's training [min, max], and rounded if the column holds only whole numbers (e.g. age, pregnancies). This implements the proposal's "keeping corrupted values within a plausible range".
- Categorical columns: exactly round(rate × n) cells per column are swapped to a **different** category seen in that training column. Rates: 10 and 20% (proposal §7.3).
- **Open question (D-13):** the proposal caps categorical corruption at 20%. At severity 30%, Mushroom (all categorical) therefore has no condition, and Adult gets 30% numeric with 20% categorical. This leaves the severity × dataset grid incomplete for Friedman tests. Two alternatives for the supervisor: (a) keep the proposal setting and analyse feature corruption at 30% without Mushroom, or (b) allow 30% categorical swaps to complete the grid.
- Labels are never changed by this defect (checked).

## Evidence this phase must produce

- `tests/check_degradation.py`: automated PASS/FAIL checks for every rule above → `outputs/degradation_checks.txt`
- `scripts/07_audit_degradation.py`: for every dataset at n = 100 and seed 0, the **realised** severity (actual flipped fraction, class counts, changed-cell fraction) next to the intended one → `outputs/degradation_audit/`, with before/after figures
