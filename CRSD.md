# CASD implementation notes

The source uses the names `CRSD` for CASD and `RTIG` for RiEG.

## Repository semantics and data flow

- `censorship=0` means an observed event; `censorship=1` means right-censored.
  CRSD therefore uses `event_indicator = 1 - censorship`.
- Baseline training returns a single view of patch features and coordinates.
- CASD training uses aligned teacher and student views. The protocol in the
  README uses the first 20,000 stored patches, or all patches if fewer are
  available. In subset mode the student samples a subset of the teacher view.
- Seeds are derived from global seed, epoch, fold, case id, and view name with
  SHA-256, so sampling is stable across Python processes and DataLoader workers.
- The model exposes its final 512-dimensional slide CLS representation only
  when called with `return_slide_embedding=True`.  RTIG uses the representation
  after its existing graph fusion; PAMoE-MLP uses the pre-graph CLS feature.

For four-way virtual batching, every two-patient shard performs an EMA-teacher forward and a
student forward.  The four outputs are concatenated before Cox and CRSD losses:

```
student_risk_global       [8, 1]
teacher_risk_global       [8, 1]
student_embedding_global  [8, 512]
teacher_embedding_global  [8, 512]
survival_times_global     [8]
event_indicators_global   [8]
```

The first pass obtains global risk/embedding gradients.  The student shards are
then replayed with their preserved CUDA RNG states, exactly as in the original
four-way implementation.  PAMoE and RTIG losses remain student-only.  EMA is
updated after the optimizer step.

## Loss

An ordered pair `(i,j)` is comparable exactly when `event_i=1` and `time_i <
time_j`.  For a valid pair:

```
p_teacher = sigmoid((risk_teacher_i - risk_teacher_j) / teacher_temperature)
L_pair_raw = BCEWithLogits(
    (risk_student_i - risk_student_j) / student_temperature,
    stopgrad(p_teacher))
confidence = 2 * abs(p_teacher - 0.5)
```

The default filter retains teacher-correct pairs with confidence at least 0.1,
and reduces them with `confidence ** gamma` weights.  The representation head is
`LayerNorm(512) -> Linear(512,256) -> GELU -> Linear(256,128)` followed by L2
normalization and same-patient cosine loss.

```
L_total = L_cox_student + alpha_pamoe * L_pamoe + L_existing_rtig
        + warmup * 0.10 * L_pair + warmup * 0.05 * L_repr
```
