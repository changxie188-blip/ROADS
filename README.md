# ROADS

**Relational Expert Learning with Censoring-Aware Self-Distillation for Whole-Slide Image Survival Prediction**

AAAI 2027

ROADS predicts patient risk from whole-slide image features. The Routing-Induced Expert Graph (RiEG) connects experts that process overlapping sets of patches. During training, Censoring-Aware Self-Distillation (CASD) aligns two views of a slide and transfers relative risks for comparable patient pairs.

## Where to start

| Component | Implementation |
| --- | --- |
| Expert graph and routing bias | [expert_graph.py](models/pamoe_layers/expert_graph.py) |
| TransMIL with expert aggregation | [model_transmil_pamoe.py](models/models_demo/model_transmil_pamoe.py) |
| Teacher and student patch views | [crsd_view_sampler.py](datasets_custom/crsd_view_sampler.py) |
| Pair filtering and representation loss | [crsd_losses.py](utils/crsd_losses.py) |
| EMA updates and checkpoint handling | [ema_teacher.py](utils/ema_teacher.py) and [crsd_checkpoint.py](utils/crsd_checkpoint.py) |
| Training and evaluation | [train.py](train.py), [core_utils.py](utils/core_utils.py) and [core_funcs.py](utils/core_funcs.py) |

The code uses the earlier names `RTIG` for RiEG and `CRSD` for CASD. See the [training notes](CRSD.md) for the loss definitions and view sampling.

## Check the implementation

From the repository root, run the following commands with PyTorch, NumPy, pandas, h5py, PyYAML, SciPy, scikit-learn, OpenCV, tqdm and pytest installed. The tests use synthetic inputs. The CASD suite substitutes lightweight modules for some optional dependencies and includes CUDA-specific checks.

```bash
python -m pytest -q tests/test_crsd.py
python tests/test_review3_controls.py
python tests/test_mechanism10_pair_controls.py
```

The separate `tests/test_cox_breslow.py` script checks an alternative Cox loss with grouped ties. The training code uses PAMoE's sorted cumulative risk sets, so its outputs can differ on tied follow-up times. The alternative loss is not used in ROADS.

## Training on your own data

This source release excludes trained weights, prototypes, patient records, slide features, dataset splits and experiment-specific configuration files. The scripts in [cross_val_split](cross_val_split) generate splits from user-supplied data. They contain no patient assignments.

1. Prepare an HDF5 file for each slide. Each file should contain `features` with shape `[N, 1024]` and `coords` with shape `[N, 2]`. Supply a metadata CSV with case and slide IDs, the cohort, survival time and censoring indicator. The loader uses `censorship=0` for an observed event and `1` for right censoring.
2. Prepare your own patient-level folds and tissue prototypes. See [data_preparation](data_preparation) for prototype extraction. For independent testing, provide separate train, validation and test columns and set `testing: true`.
3. Prepare a local YAML configuration. The [PAMoE configurations](https://github.com/wjx-error/PAMoE/tree/master/configs/survival) provide the backbone settings. Set the paths for your data, folds, prototypes and results in accordance with [get_args](utils/utils.py). The following fields specify the ROADS training protocol and belong in a complete configuration.

```yaml
model_type: mlp_rtig
crsd_enable: true
crsd_ablation_mode: crsd_full
crsd_student_ratio: 0.75
batch_size: 8
num_workers: 0
patch_budget_protocol: prefix20000_v1
fullbag_input: false
max_patch_num: 20000
max_patch_num_eval: 20000
crsd_teacher_max_patches: 20000
```

4. Install the training dependencies, including `nystrom-attention`, `lifelines`, `scikit-survival` and `tensorboardX`, in a CUDA-enabled PyTorch environment. Run the entry point with your own cohort name and configuration path.

```bash
python train.py --task survival --project_name BRCA --yml_opt_path ./configs/survival/roads.yml
```

The optional diagnostics in `fullbag_support.py` use `ROADS_PROJECT_ROOT`, `ROADS_RUN_ROOT` and `ROADS_GPU_UUIDS` for local paths and device IDs. Keep diagnostics and run outputs private because they can contain case identifiers.

## Acknowledgments

ROADS builds on [PAMoE](https://github.com/wjx-error/PAMoE) by Wu et al., [Learning Heterogeneous Tissues with Mixture of Experts for Gigapixel Whole Slide Images](https://openaccess.thecvf.com/content/CVPR2025/html/Wu_Learning_Heterogeneous_Tissues_with_Mixture_of_Experts_for_Gigapixel_Whole_CVPR_2025_paper.html), CVPR 2025, and [TransMIL](https://github.com/szc19990412/TransMIL). We thank the authors for sharing their implementations. The preparation scripts also draw on [CLAM](https://github.com/mahmoodlab/CLAM), [CONCH](https://github.com/mahmoodlab/CONCH) and [PANTHER](https://github.com/mahmoodlab/PANTHER).
