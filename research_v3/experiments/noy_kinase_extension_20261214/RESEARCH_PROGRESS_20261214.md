# GeoFuse-CPI research progress â€” 2026-12-14

## Scope
Validation-only protein-conditioned chemical-kernel experiments, followed by frozen held-family scoring. All comparisons use five seeds and 256 unique compoundâ€“protein pair anchors. The protein kernel is the PSD-shifted ESM2 cosine, (1 + cosine) / 2, multiplied by the 50:50 Morgan/FCFP generalized-Tanimoto chemical kernel.

## Method corrections
1. Initial exploratory protein cosine was raw cosine and was not guaranteed PSD. It is retained only as exploratory.
2. Corrected kernel uses (1 + cosine) / 2, making the protein similarity PSD; the product with the chemical PSD kernel remains PSD.
3. Anchors were changed from one arbitrary representative per compound to unique compoundâ€“protein pairs.
4. Final uncertainty analysis resamples targets, then homology clusters within each target, preserving the target-macro estimand.
5. Held-family labels were opened only after prediction and input-lock hashes were verified.

## Kinase validation
Five-seed validation target-macro RMSE:
- Kd compound-only: 1.3795; protein-conditioned: 1.3515.
- Ki compound-only: 1.4679; protein-conditioned: 1.4568.
The validation blend grid selected alpha=0 (full protein product) for every Kd seed; for Ki it selected alpha=0 for three seeds and alpha=0.5 for two.

## Kinase held-family evaluation
Prediction artifact: PREDICTIONS_KERNEL_NOY.npz
Freeze manifest: FREEZE_KERNEL.json
Prediction SHA-256: 615aae9c2edd05c0e08e1340dabaed93e4207deb811fd29806f46adaf01b7424
Freeze manifest SHA-256: e0a68ec1eca83c37d2d800533642a887d8c6ae779ed0cf49b2d8262fdc70d2a7
Input lock SHA-256: 7bc345a2aa356ab3b901943f8a4252282e133d829d5bd1fbeae011c2ebe1c1b2

Ensemble target-macro RMSE:
- Kd compound-only 1.076108; protein product 1.070430; selected blend 1.070430.
- Ki compound-only 1.227868; protein product 1.230732; selected blend 1.230178.

Paired target-then-homology-cluster bootstrap (5,000 replicates):
- Kd product minus compound-only: -0.005688; 95% CI [-0.009702, -0.001532]; bootstrap probability delta < 0 = 0.9958.
- Ki product minus compound-only: +0.002987; 95% CI [-0.012494, +0.018121]; probability delta < 0 = 0.3476.
Thus the Kd absolute-error improvement is modest but supported on this split; Ki improvement is not supported.

Target-level decomposition:
- Kd: product improves 224/404 targets; mean per-target delta -0.005679.
- Ki: product improves 90/197 targets; mean per-target delta +0.002865.
The Kd gain is broad but not universal. Sequence-similarity audit found negligible correlation between nearest-training ESM2 cosine and per-target gain (Kd Spearman 0.020; Ki -0.032).

## GPCR held-family evaluation
Prediction SHA-256: b290b3b371b0064a9d3d2928a78d8afca18ed59093d908b1d94ee5d269444458
Freeze manifest SHA-256: 125b557d94100a731b60b7a916c69eff370bfa266d921b84893f1fe32fc50f92

Ensemble target-macro RMSE:
- Kd compound-only 1.999437; protein product 1.970325; selected blend 1.985912.
- Ki compound-only 1.330721; protein product 1.334803; selected blend 1.335793.

Paired target-then-homology-cluster bootstrap (5,000 replicates):
- Kd product minus compound-only: -0.029065; 95% CI [-0.044502, -0.013613].
- Ki product minus compound-only: +0.004125; 95% CI [-0.012472, +0.022942].
Caution: GPCR test Kd has 7 homology clusters and Ki 11; inference is limited by low independent-cluster support despite many pair records.

## Other-family validation pilots
- Protease Kd: protein conditioning worsened validation target-macro RMSE (1.3424 to 1.3475).
- Ion-channel Kd: pilot completed; see ION_CHANNEL_KD_PROTEIN_CONDITIONED_KERNEL_PAIR_ANCHOR_PSD_VALIDATION_PILOT.json.
- Protease Ki was not tested because validation has one homology cluster; ion-channel Ki was excluded from this pilot due five-cluster validation support.
- GPCR validation: Kd essentially tied; Ki showed a small validation gain.

## Interpretation
Protein conditioning is endpoint- and family-dependent, not a universal improvement. The clearest evidence so far is a modest kinase Kd improvement on the held-family split. Kd ranking slightly worsened, so absolute-error and ranking objectives must remain separate. Ki did not improve on kinase or GPCR held-family evaluation.

## Next research priorities
1. Replicate kinase Kd effect with a stricter chemical-scaffold-disjoint test and more independent homology clusters.
2. Investigate why Kd benefits while Ki does not; test endpoint-specific protein-kernel weights using nested validation, not the final holdout.
3. Analyze calibration and target-level outliers; the protein kernel changes mean error and prediction variance as well as RMSE.
4. Run a prospective external split before making any generalization claim.
5. Keep the compound-only kernel as default outside validated endpoint/family strata; do not promote a universal protein-conditioned model yet.

## Artifact locations
All experiment outputs are under:
research_v3/experiments/noy_kinase_extension_20261214/runs_noy_multiview_attention_20261213/screen/


## Kinase scaffold-stratified held-family kernel result
The test set contains 5,509 pairs with a training-shared scaffold and 14,744 pairs with a scaffold absent from training. The split-specific paired target-then-homology-cluster bootstrap used 3,000 replicates.

- Shared-scaffold Kd: compound-only 1.02848; protein product 1.03791; delta +0.00944; 95% CI [+0.00479, +0.01427]. Protein conditioning is worse.
- Novel-scaffold Kd: compound-only 1.06560; protein product 1.04753; delta -0.01804; 95% CI [-0.02296, -0.01293]. Protein conditioning is better.
- Shared-scaffold Ki: delta -0.00872; 95% CI [-0.03083, +0.01201], inconclusive.
- Novel-scaffold Ki: delta +0.00481; 95% CI [-0.01256, +0.02203], inconclusive.

This supports a conditional interpretation: protein context appears most useful for Kd when the compound scaffold is novel to training. It is not a universal improvement. The current held-family test has now been used for this analysis and must not be reused to tune a scaffold gate or additional hyperparameters. A new untouched split is required for confirmation.

## Additional target-level diagnostics
The kinase Kd effect is not explained by maximum ESM2 cosine to training proteins (Spearman 0.020). Thus, nearest protein-sequence similarity alone does not explain which targets benefit.


## Training-only homology-group CV
Three-fold group CV was run only within the kinase training partition, with fold-specific centering means to avoid leakage. Five seeds were evaluated.
- Kd: compound-only mean target-macro RMSE 1.58713; protein product 1.58521; paired delta -0.00192; product won 9/15 fold-seed comparisons.
- Ki: compound-only 1.49087; protein product 1.47400; paired delta -0.01687; product won 13/15 comparisons.
This internal CV overestimates the held-family Ki benefit; it does not override the untouched-family result.

## Endpoint distribution and calibration shift
- Kd mean label: train 6.620, validation 5.920, held family 6.517.
- Ki mean label: train 6.820, validation 6.699, held family 7.289.
For held-family Ki, compound-only prediction SD ratio was 0.282 and mean error -0.414; protein product SD ratio was 0.266 and mean error -0.534. The product kernel is more under-dispersed and more negatively biased on held-family Ki. This is consistent with a family-level endpoint distribution shift.
No test-set recalibration or tuning was performed. The current test split is spent for this hypothesis; any calibration or endpoint-gating change must be assessed on a new untouched split.


## Training-only scaffold-stratified homology CV
Three-fold homology-group CV within the kinase training partition, three seeds per fold, validation-selected ridge lambda, and fold-specific centering. No validation-partition or held-family labels were used.
- Kd shared-scaffold: compound-only 1.73485; protein product 1.72502; delta -0.00983; product won 6/9 fold-seed runs.
- Kd novel-scaffold: compound-only 1.54950; protein product 1.53434; delta -0.01516; product won 6/9.
- Ki shared-scaffold: delta -0.01607; product won 8/9.
- Ki novel-scaffold: delta -0.01110; product won 7/9.
Internal cluster CV therefore favors protein conditioning in both endpoints and scaffold strata, unlike held-family Ki and shared-scaffold Kd. This points to distribution shift across protein families rather than a universal within-family failure.

## Nested scaffold-disjoint holdout within kinase training partition (2026-12-15)
A pre-registered-style nested evaluation was run using only the kinase training partition. Chemical scaffolds were split 80/20 into fitting and outer holdout; all 5,550 outer scaffolds were disjoint from 22,198 fitting scaffolds. Three inner scaffold folds selected ridge regularization, with five random seeds. The original kinase validation and held-family test labels were not accessed. Locked source/feature/external-prediction/split hashes were revalidated (zero mismatches). The runner code hash differs from the historical lock, so its current SHA-256 is separately recorded in the result JSON.

Outer results:
- Kd: 1,708 outer pairs, 240 targets, 148 homology clusters, 558 holdout scaffolds. Compound-only target-macro RMSE 1.44045; protein-product 1.38570; delta -0.05476 (3.80% relative improvement).
- Ki: 24,811 outer pairs, 462 targets, 211 homology clusters, 5,136 holdout scaffolds. Compound-only 1.39930; protein-product 1.38582; delta -0.01348 (0.96% relative improvement).

Corrected paired hierarchical bootstrap (3,000 replicates): sample targets with replacement, then homology clusters within each sampled target, and compute one RMSE per sampled target across its sampled rows. Prediction rows are mapped explicitly by saved row IDs.
- Kd mean delta -0.05497; 95% CI [-0.07765, -0.03378]; bootstrap probability delta < 0 = 1.000.
- Ki mean delta -0.01343; 95% CI [-0.02486, -0.00181]; bootstrap probability delta < 0 = 0.9887.

Audit note: the first bootstrap implementation was superseded because it used sorted-index lookup on unsorted resampled rows and averaged cluster-level RMSEs rather than computing the target-level metric. Its output is marked superseded in KINASE_NESTED_SCAFFOLD_DISJOINT_TRAIN_HOLDOUT.json. Only the corrected results in KINASE_NESTED_SCAFFOLD_DISJOINT_BOOTSTRAP_CORRECTED.json and bootstrap_corrected field should be cited.

Interpretation: protein-product similarity improves both endpoints on this internal scaffold-disjoint kinase training holdout, with a substantially larger effect for Kd. This is an internal training-partition holdout, not independent external validation; it does not supersede the previously evaluated family holdout. Next confirm on a new untouched family/split and assess whether the Kd/Ki difference persists.


## Per-target effect heterogeneity on nested scaffold holdout
Computed per-target RMSE differences from the saved outer predictions (protein-product minus compound-only).
- Kd: product wins on 151/240 targets (62.9%); median per-target delta -0.02465; 10th–90th percentile [-0.26243, +0.12023].
- Ki: product wins on 250/462 targets (54.1%); median per-target delta -0.00732; 10th–90th percentile [-0.15210, +0.11386].
The aggregate gain is more consistently distributed across Kd targets than Ki targets. Per-target sample sizes are small (median 2 pairs for Kd, 6 for Ki), so these win fractions are descriptive and should not be interpreted as independent significance tests.

