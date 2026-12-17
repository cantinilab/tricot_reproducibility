# TRICOT reproducibility

This repository contains the code used to reproduce the experiments and figures of TRICOT.

## Installation

```bash
conda env create -f environment.yml
conda activate TRICOT-reproducibility
```

To match the figure typography, download the Inter font from the [official Inter website](https://rsms.me/inter/).

## Data availability

The datasets and analysis outputs are available on [Figshare](https://doi.org/10.6084/m9.figshare.35364136). Download and extract the three ZIP archives into the repository root, preserving their directory structure.

- `data.zip` contains:
  - `data/bcell/` and `data/cad/`: original and processed datasets, gene references and analysis-ready benchmark and test-case AnnData files;
  - `data/Curated/`: BoolODE simulation inputs;
  - `data/tf_references/`: human and mouse transcription factor reference lists;
  - `data/cad/validation/`: bulk RNA-seq count matrices used for differential expression.

- `experimental_validation.zip` contains:
  - `experimental_validation/inputs/`: differential expression results and human-mouse ortholog mappings.

- `testcase_analysis.zip` contains:
  - `testcase_analysis/data/`: inferred transition-specific interaction matrices and ranked interactions for both case studies.

The analysis-ready datasets in `data/bcell/ready/` and `data/cad/ready/` allow benchmarking and case-study inference without repeating dataset preprocessing.

## Repository structure

- `src/`: TRICOT's code, benchmark methods, evaluation and shared result-processing functions.
- `data/`: source, processed, training ready and reference data.
- `dataset_processing/`: construction of the B-cell and atherosclerosis benchmark and test-case AnnData files.
- `benchmark_launchers/`: commands used to run the real-data and BoolODE benchmarks.
- `benchmark_results/`: compact benchmark results, tables, figures and figure notebooks.
- `hyperparameter_sweeps/`: frozen sweep results and the three TRICOT sensitivity notebooks.
- `data_visualization/`: dataset and marker-expression visualizations.
- `testcase_analysis/`: B-cell and atherosclerosis regulatory, fate-preference and trajectory analyses.
- `remap_shared_target_validation/`: ReMap ChIP-seq inputs, shared TF-program analysis, target validation and GENCODE TSS preparation.
- `experimental_validation/`: pathway enrichment, target validation, cross-species analyses and selected validation subnetworks.
- `sup_analyses/`: atherosclerosis state preservation and coefficient-magnitude analysis.
- `source_data/`: numerical values displayed in manuscript figures.

## Dataset construction

### B-cell

1. [Align donor labels](dataset_processing/Bcell_DEA_training/align_donors.ipynb).
2. [Build the benchmark dataset](dataset_processing/Bcell_DEA_training/build_bcell_benchmark.ipynb).
3. [Build the test-case dataset](dataset_processing/Bcell_DEA_training/build_bcell_test_case.ipynb).

The final files are `data/bcell/ready/bcell_benchmark.h5ad` and `data/bcell/ready/bcell_testcase.h5ad`.

### Atherosclerosis

1. [Process wild-type and perturbation datasets](dataset_processing/CAD_DEA_training/Unified_CAD_processing.ipynb).
2. [Build the benchmark dataset](dataset_processing/CAD_DEA_training/build_cad_benchmark.ipynb).
3. [Build the test-case dataset](dataset_processing/CAD_DEA_training/build_cad_test_case.ipynb).

The final files are `data/cad/ready/cad_benchmark.h5ad` and `data/cad/ready/cad_testcase.h5ad`.

## Frozen experiment results

Benchmark and hyperparameter notebooks use exports of the archived W&B results. Each `run_manifest.csv` records the originating project, run, configuration and URL. Test-case analyses use the frozen matrices and ranked interactions under `testcase_analysis/data/`. Experimental-validation notebooks use frozen bulk differential-expression and ortholog-mapping inputs.

## Benchmark rerun

The benchmark entry point is:

```bash
python run_benchmark_time_experiments.py
```

The launching commands are provided under `benchmark_launchers/`.

GENIE3 and GRNBoost2 runs require Arboreto 0.1.6 with the following compatibility line commented in `arboreto/core.py`:

```python
# all_meta_df = from_delayed(delayed_meta_dfs, meta=_META_SCHEMA)
```

This workaround addresses a known Arboreto issue described in [this GitHub issue](https://github.com/aertslab/arboreto/issues/42).

Benchmark experiments use Weights & Biases (W&B) for logging. Authenticate with `wandb login` before running experiments.

### TRICOT implementation

- [Model interface](src/models/iotModel.py)
- [Reference transport](src/models/iot/reference_transport.py)
- [Training](src/models/iot/training.py)

## Main figures

### Figure 2 - Benchmarking network recovery

- Panel b
  - SVGs: [B-cell wild type](data_visualization/figures/fig2b_fig3b_BCell_WT_projection_WT.svg), [D4 perturbations](data_visualization/figures/fig2b_BCell_WT_projection_D4.svg), [D6 perturbations](data_visualization/figures/fig2b_BCell_WT_projection_D6.svg)
  - Source Data: none (UMAP).
  - Notebook: [data visualization](data_visualization/visualize_data_methods.ipynb)
- Panel c
  - SVGs: [atherosclerosis wild type](data_visualization/figures/fig2c_fig4b_CAD_WT_projection_WT.svg), [cell types](data_visualization/figures/fig2c_CAD_WT_projection_cell_types.svg), [perturbations](data_visualization/figures/fig2c_CAD_WT_projection_perturbations.svg)
  - Source Data: none (UMAP).
  - Notebook: [data visualization](data_visualization/visualize_data_methods.ipynb)
- Panel d
  - SVGs: [B-cell precision](benchmark_results/bcell/figures/fig2d_signed_top_fraction_precision.svg), [B-cell recall](benchmark_results/bcell/figures/fig2d_signed_top_fraction_recall.svg), [B-cell per-TF AUPRC](benchmark_results/bcell/figures/fig2d_per_tf_average_precision.svg), [atherosclerosis precision](benchmark_results/cad/figures/fig2d_signed_top_fraction_precision.svg), [atherosclerosis recall](benchmark_results/cad/figures/fig2d_signed_top_fraction_recall.svg), [atherosclerosis per-TF AUPRC](benchmark_results/cad/figures/fig2d_per_tf_average_precision.svg)
  - Source Data: [B-cell, left](source_data/fig2d_left_bcell_global_recovery.csv), [atherosclerosis, right](source_data/fig2d_right_atherosclerosis_global_recovery.csv)
  - Notebooks: [B-cell benchmark](benchmark_results/bcell/benchmark_bcell.ipynb), [atherosclerosis benchmark](benchmark_results/cad/benchmark_cad.ipynb)
- Panel e
  - SVGs: [B-cell temporal recovery](benchmark_results/bcell/figures/fig2e_temporal_ap_early_late.svg), [atherosclerosis temporal recovery](benchmark_results/cad/figures/fig2e_temporal_ap_early_late.svg)
  - Source Data: [B-cell, left](source_data/fig2e_left_bcell_dynamic_recovery.csv), [atherosclerosis, right](source_data/fig2e_right_atherosclerosis_dynamic_recovery.csv)
  - Notebooks: [B-cell benchmark](benchmark_results/bcell/benchmark_bcell.ipynb), [atherosclerosis benchmark](benchmark_results/cad/benchmark_cad.ipynb)

### Figure 3 - B-cell test case

- Panel b
  - SVGs: [sampling days](data_visualization/figures/fig2b_fig3b_BCell_WT_projection_WT.svg), [cell types](data_visualization/figures/fig3b_BCell_cell_types.svg)
  - Source Data: none (UMAP).
  - Notebook: [data visualization](data_visualization/visualize_data_methods.ipynb)
- Panel c
  - SVG: [regulatory phases](testcase_analysis/figures/bcell/fig3c_bcell_regulatory_phases.svg)
  - Source Data: [regulatory phases](source_data/fig3c_bcell_regulatory_phases.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel d
  - SVG: [selected temporal subnetwork](testcase_analysis/figures/bcell/fig3d_bcell_temporal_subnetwork.svg)
  - Source Data: [temporal-subnetwork edges](source_data/fig3d_bcell_temporal_subnetwork.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel e
  - SVG: [trajectory Sankey](testcase_analysis/figures/bcell/fig3e_bcell_trajectory_sankey.svg)
  - Source Data: [trajectory flows](source_data/fig3e_bcell_trajectory_flows.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel f
  - SVG: [D3-D4 regulatory shift](testcase_analysis/figures/bcell/fig3f_bcell_d3_d4_regulatory_shift.svg)
  - Source Data: [regulatory shifts](source_data/fig3fg_bcell_regulatory_shift.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel g
  - SVG: [D5-D6 regulatory shift](testcase_analysis/figures/bcell/fig3g_bcell_d5_d6_regulatory_shift.svg)
  - Source Data: [regulatory shifts](source_data/fig3fg_bcell_regulatory_shift.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel h
  - SVGs: [IRF4 subnetwork](testcase_analysis/figures/bcell/fig3h_bcell_irf4_fate_subnetwork.svg), [BCL6 subnetwork](testcase_analysis/figures/bcell/fig3h_bcell_bcl6_fate_subnetwork.svg)
  - Source Data: [fate-specific subnetwork edges](source_data/fig3h_bcell_fate_specific_subnetworks.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel i
  - SVG: [selected shared programs](remap_shared_target_validation/figures/fig3i_shared_program_selected_pairs.svg)
  - Source Data: [selected shared programs](source_data/fig3i_selected_shared_programs.csv)
  - Notebook: [ReMap shared-target validation](remap_shared_target_validation/remap_shared_target_validation.ipynb)
- Panel j
  - Output: assembled manually.
  - Source Data: [selected ChIP-seq validation](source_data/fig3j_selected_shared_target_validation.csv)
  - Notebook: [ReMap shared-target validation](remap_shared_target_validation/remap_shared_target_validation.ipynb)

### Figure 4 - Atherosclerosis test case

- Panel b
  - SVGs: [sampling weeks](data_visualization/figures/fig2c_fig4b_CAD_WT_projection_WT.svg), [cell counts](data_visualization/figures/fig4b_CAD_cell_counts_by_week.svg)
  - Source Data: [cell counts](source_data/fig4b_atherosclerosis_cell_counts.csv); none (UMAP).
  - Notebook: [data visualization](data_visualization/visualize_data_methods.ipynb)
- Panel c
  - SVG: [regulatory phases](testcase_analysis/figures/cad/fig4c_cad_regulatory_phases.svg)
  - Source Data: [regulatory phases](source_data/fig4c_atherosclerosis_regulatory_phases.csv)
  - Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)
- Panel d
  - SVG: [selected temporal subnetwork](testcase_analysis/figures/cad/fig4d_cad_temporal_subnetwork.svg)
  - Source Data: [temporal-subnetwork edges](source_data/fig4d_atherosclerosis_temporal_subnetwork.csv)
  - Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)
- Panel e
  - SVG: [expression change versus target count](testcase_analysis/figures/cad/fig4e_cad_w12_w16_expression_change_vs_outdegree.svg)
  - Source Data: [expression change and target count](source_data/fig4e_expression_change_and_target_count.csv)
  - Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)
- Panel f
  - SVG: [FMC-CMC fate preference](testcase_analysis/figures/cad/fig4f_cad_fmc_cmc_fate_preference_effect.svg)
  - Source Data: [fate-preference scores](source_data/fig4f_atherosclerosis_fate_preference.csv)
  - Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)
- Panel g
  - SVGs: [TRPS1 subnetwork](testcase_analysis/figures/cad/fig4g_cad_trps1_fate_subnetwork.svg), [TSC22D1 subnetwork](testcase_analysis/figures/cad/fig4g_cad_tsc22d1_fate_subnetwork.svg)
  - Source Data: [fate-specific subnetwork edges](source_data/fig4g_atherosclerosis_fate_specific_subnetworks.csv)
  - Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)

### Figure 5 - Experimental validation

- Panel d
  - Output: manually assembled.
  - Source Data: [shared gene universe](source_data/fig5d_shared_gene_universe.csv)
  - Notebooks: [TRPS1/TSC22D1 validation](experimental_validation/trps1_tsc22d1_temporal_validation.ipynb), [selected global subnetwork](experimental_validation/select_global_subnetwork.ipynb)
- Panel e
  - SVGs: [TRPS1 target overlap](experimental_validation/figures/fig5e_trps1_unsigned_target_overlap.svg), [TSC22D1 target overlap](experimental_validation/figures/fig5e_tsc22d1_unsigned_target_overlap.svg)
  - Source Data: [target recovery](source_data/fig5e_knockdown_target_recovery.csv)
  - Notebook: [TRPS1/TSC22D1 validation](experimental_validation/trps1_tsc22d1_temporal_validation.ipynb)
- Panel f
  - Output: assembled from the selected interaction table.
  - Source Data: [selected validated subnetwork](source_data/fig5f_selected_validated_subnetwork.csv)
  - Notebook: [selected global subnetwork](experimental_validation/select_global_subnetwork.ipynb)

## Supplementary figures

### Supplementary Figure 1 - Real-data precision and recall

- Panel b
  - SVGs: [signed precision](benchmark_results/bcell/figures/supp_fig1b_signed_top_fraction_precision.svg), [signed recall](benchmark_results/bcell/figures/supp_fig1b_signed_top_fraction_recall.svg), [unsigned precision](benchmark_results/bcell/figures/supp_fig1b_unsigned_top_fraction_precision.svg), [unsigned recall](benchmark_results/bcell/figures/supp_fig1b_unsigned_top_fraction_recall.svg)
  - Source Data: [precision and recall](source_data/supp_fig1b_bcell_precision_and_recall.csv)
  - Notebook: [B-cell benchmark](benchmark_results/bcell/benchmark_bcell.ipynb)
- Panel c
  - SVGs: [signed precision](benchmark_results/cad/figures/supp_fig1c_signed_top_fraction_precision.svg), [signed recall](benchmark_results/cad/figures/supp_fig1c_signed_top_fraction_recall.svg), [unsigned precision](benchmark_results/cad/figures/supp_fig1c_unsigned_top_fraction_precision.svg), [unsigned recall](benchmark_results/cad/figures/supp_fig1c_unsigned_top_fraction_recall.svg)
  - Source Data: [precision and recall](source_data/supp_fig1c_atherosclerosis_precision_and_recall.csv)
  - Notebook: [atherosclerosis benchmark](benchmark_results/cad/benchmark_cad.ipynb)

### Supplementary Figure 2 - Per-TF interaction recovery

- Panel b
  - SVGs: [unsigned](benchmark_results/bcell/figures/supp_fig2b_per_tf_ap_all.svg), [repressive](benchmark_results/bcell/figures/supp_fig2b_per_tf_ap_negative.svg), [activating](benchmark_results/bcell/figures/supp_fig2b_per_tf_ap_positive.svg)
  - Source Data: [per-TF recovery](source_data/supp_fig2b_bcell_per_tf_recovery.csv)
  - Notebook: [B-cell benchmark](benchmark_results/bcell/benchmark_bcell.ipynb)
- Panel c
  - SVGs: [unsigned](benchmark_results/cad/figures/supp_fig2c_per_tf_ap_all.svg), [repressive](benchmark_results/cad/figures/supp_fig2c_per_tf_ap_negative.svg), [activating](benchmark_results/cad/figures/supp_fig2c_per_tf_ap_positive.svg)
  - Source Data: [per-TF recovery](source_data/supp_fig2c_atherosclerosis_per_tf_recovery.csv)
  - Notebook: [atherosclerosis benchmark](benchmark_results/cad/benchmark_cad.ipynb)

### Supplementary Figure 3 - B-cell TF contributions

- Panel a
  - SVG: [signed contributions](benchmark_results/bcell/figures/supp_fig3a_signed_tf_contributions.svg)
  - Source Data: [TF contributions](source_data/supp_fig3_bcell_tf_contributions.csv)
- Panel b
  - SVG: [unsigned contributions](benchmark_results/bcell/figures/supp_fig3b_unsigned_tf_contributions.svg)
  - Source Data: [TF contributions](source_data/supp_fig3_bcell_tf_contributions.csv)
- Notebook for panels a-b: [B-cell benchmark](benchmark_results/bcell/benchmark_bcell.ipynb)

### Supplementary Figure 4 - Atherosclerosis TF contributions

- Panel a
  - SVG: [signed contributions](benchmark_results/cad/figures/supp_fig4a_signed_tf_contributions.svg)
  - Source Data: [TF contributions](source_data/supp_fig4_atherosclerosis_tf_contributions.csv)
- Panel b
  - SVG: [unsigned contributions](benchmark_results/cad/figures/supp_fig4b_unsigned_tf_contributions.svg)
  - Source Data: [TF contributions](source_data/supp_fig4_atherosclerosis_tf_contributions.csv)
- Notebook for panels a-b: [atherosclerosis benchmark](benchmark_results/cad/benchmark_cad.ipynb)

### Supplementary Figure 5 - Early and late temporal recovery

Each CSV reports the mean and standard deviation across seeds of normalized AUPRC (AUPRC divided by random AUPRC). The horizontal reference line is 1.

- Panel a
  - SVG: [B-cell](benchmark_results/bcell/figures/supp_fig5a_temporal_ap_ratio_subnetwork.svg)
  - Source Data: [early and late recovery](source_data/supp_fig5a_bcell_temporal_recovery.csv)
  - Notebook: [B-cell benchmark](benchmark_results/bcell/benchmark_bcell.ipynb)
- Panel b
  - SVG: [atherosclerosis](benchmark_results/cad/figures/supp_fig5b_temporal_ap_ratio_subnetwork.svg)
  - Source Data: [early and late recovery](source_data/supp_fig5b_atherosclerosis_temporal_recovery.csv)
  - Notebook: [atherosclerosis benchmark](benchmark_results/cad/benchmark_cad.ipynb)

### Supplementary Figure 6 - BoolODE temporal recovery

- Panel a
  - SVG: [transition-level recovery](benchmark_results/boolODE/figures/supp_fig6a_average_precision_over_time.svg)
  - Source Data: [temporal recovery](source_data/supp_fig6_boolode_temporal_recovery.csv)
  - Notebook: [main BoolODE benchmark](benchmark_results/boolODE/main_benchmark.ipynb)

### Supplementary Figure 7 - BoolODE aggregate recovery

- Panel a
  - SVG: [unsigned recovery](benchmark_results/boolODE/figures/supp_fig7a_network_recovery_all.svg)
  - Source Data: [aggregate recovery](source_data/supp_fig7_boolode_network_recovery.csv)
  - Notebook: [main BoolODE benchmark](benchmark_results/boolODE/main_benchmark.ipynb)
- Panel b
  - SVG: [repressive recovery](benchmark_results/boolODE/figures/supp_fig7b_network_recovery_neg.svg)
  - Source Data: [aggregate recovery](source_data/supp_fig7_boolode_network_recovery.csv)
  - Notebook: [main BoolODE benchmark](benchmark_results/boolODE/main_benchmark.ipynb)
- Panel c
  - SVG: [activating recovery](benchmark_results/boolODE/figures/supp_fig7c_network_recovery_pos.svg)
  - Source Data: [aggregate recovery](source_data/supp_fig7_boolode_network_recovery.csv)
  - Notebook: [main BoolODE benchmark](benchmark_results/boolODE/main_benchmark.ipynb)

### Supplementary Figure 8 - BoolODE recovery by dataset

- Panel a
  - SVG: [VSC](benchmark_results/boolODE/figures/supp_fig8a_network_recovery_VSC.svg)
  - Source Data: [dataset-specific recovery](source_data/supp_fig8_boolode_recovery_by_dataset.csv)
- Panel b
  - SVG: [HSC](benchmark_results/boolODE/figures/supp_fig8b_network_recovery_HSC.svg)
  - Source Data: [dataset-specific recovery](source_data/supp_fig8_boolode_recovery_by_dataset.csv)
- Panel c
  - SVG: [GSD](benchmark_results/boolODE/figures/supp_fig8c_network_recovery_GSD.svg)
  - Source Data: [dataset-specific recovery](source_data/supp_fig8_boolode_recovery_by_dataset.csv)
- Panel d
  - SVG: [mCAD](benchmark_results/boolODE/figures/supp_fig8d_network_recovery_mCAD.svg)
  - Source Data: [dataset-specific recovery](source_data/supp_fig8_boolode_recovery_by_dataset.csv)
- Notebook for panels a-d: [main BoolODE benchmark](benchmark_results/boolODE/main_benchmark.ipynb)

### Supplementary Figure 9 - BoolODE robustness sweeps

- Panel b
  - SVGs: [mean over time](benchmark_results/boolODE/figures/supp_fig9b_sweep_dropout_mean_over_time.svg), [best inferred matrix](benchmark_results/boolODE/figures/supp_fig9b_sweep_dropout_best_inferred_matrix.svg), [global network](benchmark_results/boolODE/figures/supp_fig9b_sweep_dropout_global_network.svg)
  - Source Data: [dropout](source_data/supp_fig9b_dropout.csv)
  - Notebook: [dropout sweep](benchmark_results/boolODE/sweep_dropout.ipynb)
- Panel c
  - SVGs: [mean over time](benchmark_results/boolODE/figures/supp_fig9c_sweep_Nc_mean_over_time.svg), [best inferred matrix](benchmark_results/boolODE/figures/supp_fig9c_sweep_Nc_best_inferred_matrix.svg), [global network](benchmark_results/boolODE/figures/supp_fig9c_sweep_Nc_global_network.svg)
  - Source Data: [cell number](source_data/supp_fig9c_cell_number.csv)
  - Notebook: [cell-number sweep](benchmark_results/boolODE/sweep_Nc.ipynb)
- Panel d
  - SVGs: [mean over time](benchmark_results/boolODE/figures/supp_fig9d_sweep_Nt_mean_over_time.svg), [best inferred matrix](benchmark_results/boolODE/figures/supp_fig9d_sweep_Nt_best_inferred_matrix.svg), [global network](benchmark_results/boolODE/figures/supp_fig9d_sweep_Nt_global_network.svg)
  - Source Data: [number of timepoints](source_data/supp_fig9d_timepoints.csv)
  - Notebook: [timepoint-number sweep](benchmark_results/boolODE/sweep_Nt.ipynb)

### Supplementary Figure 10 - Extended B-cell analyses

- Panel a
  - SVG: [TF expression](testcase_analysis/figures/bcell/supp_fig10a_bcell_tf_expression.svg)
  - Source Data: [TF expression](source_data/supp_fig10a_bcell_tf_expression.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel b
  - SVG: [all temporal subnetworks](testcase_analysis/figures/bcell/supp_fig10b_bcell_temporal_subnetwork_all_transitions.svg)
  - Source Data: [all temporal-subnetwork edges](source_data/supp_fig10b_bcell_all_temporal_subnetworks.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel c
  - SVG: [D3-D4 fate preference](testcase_analysis/figures/bcell/supp_fig10c_bcell_d3_d4_fate_preference_effect.svg)
  - Source Data: [fate-preference scores](source_data/supp_fig10cd_bcell_fate_preference.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel d
  - SVG: [D5-D6 fate preference](testcase_analysis/figures/bcell/supp_fig10d_bcell_d5_d6_fate_preference_effect.svg)
  - Source Data: [fate-preference scores](source_data/supp_fig10cd_bcell_fate_preference.csv)
  - Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)
- Panel e
  - SVG: [all shared programs](remap_shared_target_validation/figures/supp_fig10e_shared_program_all_pairs.svg)
  - Source Data: [all shared programs](source_data/supp_fig10e_all_shared_programs.csv)
  - Notebook: [ReMap shared-target validation](remap_shared_target_validation/remap_shared_target_validation.ipynb)

### Supplementary Figure 11 - B-cell marker expression

- Panel a
  - SVG: [IRF4 and targets](data_visualization/figures/supp_fig11a_bcell_marker_expression_IRF4_PRDM1_JCHAIN_IGHM.svg)
  - Source Data: none (UMAP).
- Panel b
  - SVG: [BCL6 and targets](data_visualization/figures/supp_fig11b_bcell_marker_expression_BCL6_AFF3_PAX5_WDFY4.svg)
  - Source Data:  none (UMAP).
- Notebook for panels a-b: [data visualization](data_visualization/visualize_data_methods.ipynb)

### Supplementary Figure 12 - Extended atherosclerosis analyses

- Panel a
  - SVG: [TF expression](testcase_analysis/figures/cad/supp_fig12a_cad_tf_expression.svg)
  - Source Data: [TF expression](source_data/supp_fig12a_atherosclerosis_tf_expression.csv)
- Panel b
  - SVG: [regulatory reach versus expression](testcase_analysis/figures/cad/supp_fig12b_cad_maximum_regulatory_reach_vs_expression.svg)
  - Source Data: [regulatory reach and expression](source_data/supp_fig12b_regulatory_reach_and_expression.csv)
- Panel c
  - SVG: [all temporal subnetworks](testcase_analysis/figures/cad/supp_fig12c_cad_temporal_subnetwork_all_transitions.svg)
  - Source Data: [all temporal-subnetwork edges](source_data/supp_fig12c_atherosclerosis_all_temporal_subnetworks.csv)
- Panel d
  - SVG: [W12-W16 regulatory shift](testcase_analysis/figures/cad/supp_fig12d_cad_fmc_cmc_regulatory_shift.svg)
  - Source Data: [fate scores](source_data/supp_fig12def_atherosclerosis_fate_scores.csv)
- Panel e
  - SVG: [W7-W9 fate preference](testcase_analysis/figures/cad/supp_fig12e_cad_smc_fmc_fate_preference_effect.svg)
  - Source Data: [fate scores](source_data/supp_fig12def_atherosclerosis_fate_scores.csv)
- Panel f
  - SVG: [W7-W9 regulatory shift](testcase_analysis/figures/cad/supp_fig12f_cad_smc_fmc_regulatory_shift.svg)
  - Source Data: [fate scores](source_data/supp_fig12def_atherosclerosis_fate_scores.csv)
- Notebook for panels a-f: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)

### Supplementary Figure 13 - Atherosclerosis marker expression

- Panel a
  - SVG: [TRPS1 and targets](data_visualization/figures/supp_fig13a_CAD_marker_expression_Trps1_Col2a1_Ibsp_Sparc.svg)
  - Source Data: none (UMAP).
- Panel b
  - SVG: [TSC22D1 and targets](data_visualization/figures/supp_fig13b_CAD_marker_expression_Tsc22d1_Tpm2_Acta2_Cnn1.svg)
  - Source Data: none (UMAP).
- Notebook for panels a-b: [data visualization](data_visualization/visualize_data_methods.ipynb)

### Supplementary Figure 14 - ZEB2 cross-system comparison

- Panel a
  - SVG: [ortholog retention](experimental_validation/figures/supp_fig14a_zeb2_ortholog_retention.svg)
  - Source Data: [ortholog retention](source_data/supp_fig14a_zeb2_ortholog_retention.csv)
- Panel b
  - SVG: [baseline expression](experimental_validation/figures/supp_fig14b_zeb2_baseline_ortholog_expression.svg)
  - Source Data: [baseline expression](source_data/supp_fig14b_zeb2_baseline_expression.csv)
- Panel c
  - SVG: [unsigned overlap](experimental_validation/figures/supp_fig14c_zeb2_unsigned_response_overlap.svg)
  - Source Data: [unsigned overlap](source_data/supp_fig14c_zeb2_unsigned_overlap.csv)
- Panel d
  - Output: contingency table assembled from the statistical summary.
  - Source Data: [directional concordance](source_data/supp_fig14d_zeb2_directional_concordance.csv)
- Panel e
  - SVG: [threshold sensitivity](experimental_validation/figures/supp_fig14e_zeb2_threshold_sensitivity.svg)
  - Source Data: [threshold sensitivity](source_data/supp_fig14e_zeb2_threshold_sensitivity.csv)
- Notebook for panels a-e: [ZEB2 cross-species transferability](experimental_validation/zeb2_cross_species_transferability.ipynb)

### Supplementary Figure 15 - TRPS1/TSC22D1 cross-species recovery

- Panel a
  - SVG: [TRPS1 ortholog retention](experimental_validation/figures/supp_fig15a_trps1_ortholog_retention.svg)
  - Source Data: [ortholog retention](source_data/supp_fig15ab_knockdown_ortholog_retention.csv)
- Panel b
  - SVG: [TSC22D1 ortholog retention](experimental_validation/figures/supp_fig15b_tsc22d1_ortholog_retention.svg)
  - Source Data: [ortholog retention](source_data/supp_fig15ab_knockdown_ortholog_retention.csv)
- Panel c
  - SVG: [TRPS1 recovery curves](experimental_validation/figures/supp_fig15c_trps1_unsigned_recovery_curves.svg)
  - Source Data: [recovery curves](source_data/supp_fig15cd_knockdown_recovery_curves.csv)
- Panel d
  - SVG: [TSC22D1 recovery curves](experimental_validation/figures/supp_fig15d_tsc22d1_unsigned_recovery_curves.svg)
  - Source Data: [recovery curves](source_data/supp_fig15cd_knockdown_recovery_curves.csv)
- Notebook for panels a-d: [TRPS1/TSC22D1 validation](experimental_validation/trps1_tsc22d1_temporal_validation.ipynb)

### Supplementary Figure 16 - Epsilon/gamma recovery grids

- Panel a
  - SVGs: [B-cell](hyperparameter_sweeps/figures/supp_fig16a_hyperparameter_grid_BCellDonor1_geodesic.svg), [atherosclerosis](hyperparameter_sweeps/figures/supp_fig16a_hyperparameter_grid_CADstanford_geodesic.svg)
  - Source Data: [recovery grids](source_data/supp_fig16_hyperparameter_recovery_grids.csv)
- Panel b
  - SVGs: [B-cell](hyperparameter_sweeps/figures/supp_fig16b_hyperparameter_grid_BCellDonor1_geodesic_full.svg), [atherosclerosis](hyperparameter_sweeps/figures/supp_fig16b_hyperparameter_grid_CADstanford_geodesic_full.svg)
  - Source Data: [recovery grids](source_data/supp_fig16_hyperparameter_recovery_grids.csv)
- Panel c
  - SVGs: [B-cell](hyperparameter_sweeps/figures/supp_fig16c_hyperparameter_grid_BCellDonor1_euclidean.svg), [atherosclerosis](hyperparameter_sweeps/figures/supp_fig16c_hyperparameter_grid_CADstanford_euclidean.svg)
  - Source Data: [recovery grids](source_data/supp_fig16_hyperparameter_recovery_grids.csv)
- Notebook for panels a-c: [TRICOT hyperparameter sensitivity](hyperparameter_sweeps/TRICOT_hyperparam_sensitivity.ipynb)

### Supplementary Figure 17 - Temporal epsilon/gamma sensitivity

- Panel a
  - SVGs: [B-cell](hyperparameter_sweeps/figures/supp_fig17a_hyperparameter_temporal_BCellDonor1_geodesic.svg), [atherosclerosis](hyperparameter_sweeps/figures/supp_fig17a_hyperparameter_temporal_CADstanford_geodesic.svg)
  - Source Data: [temporal recovery](source_data/supp_fig17_hyperparameter_temporal_recovery.csv)
- Panel b
  - SVGs: [B-cell](hyperparameter_sweeps/figures/supp_fig17b_hyperparameter_temporal_BCellDonor1_geodesic_full.svg), [atherosclerosis](hyperparameter_sweeps/figures/supp_fig17b_hyperparameter_temporal_CADstanford_geodesic_full.svg)
  - Source Data: [temporal recovery](source_data/supp_fig17_hyperparameter_temporal_recovery.csv)
- Panel c
  - SVGs: [B-cell](hyperparameter_sweeps/figures/supp_fig17c_hyperparameter_temporal_BCellDonor1_euclidean.svg), [atherosclerosis](hyperparameter_sweeps/figures/supp_fig17c_hyperparameter_temporal_CADstanford_euclidean.svg)
  - Source Data: [temporal recovery](source_data/supp_fig17_hyperparameter_temporal_recovery.csv)
- Notebook for panels a-c: [TRICOT hyperparameter sensitivity](hyperparameter_sweeps/TRICOT_hyperparam_sensitivity.ipynb)

### Supplementary Figure 18 - Separate epsilon0, epsilon1 and gamma sensitivity

- Panel a
  - SVG: [B-cell](hyperparameter_sweeps/figures/supp_fig18a_eps0_eps1_recovery_BCellDonor1.svg)
  - Source Data: [separate entropy and ridge sensitivity](source_data/supp_fig18_separate_entropy_and_ridge_sensitivity.csv)
- Panel b
  - SVG: [atherosclerosis](hyperparameter_sweeps/figures/supp_fig18b_eps0_eps1_recovery_CADstanford.svg)
  - Source Data: [separate entropy and ridge sensitivity](source_data/supp_fig18_separate_entropy_and_ridge_sensitivity.csv)
- Notebook for panels a-b: [separate entropy and ridge sensitivity](hyperparameter_sweeps/TRICOT_eps0eps1_sensitivity.ipynb)

### Supplementary Figure 19 - Independent-pairing control

- Panel a
  - SVG: [B-cell](hyperparameter_sweeps/figures/supp_fig19a_zero_init_BCellDonor1.svg)
  - Source Data: [independent-pairing control](source_data/supp_fig19_independent_pairing_control.csv)
- Panel b
  - SVG: [atherosclerosis](hyperparameter_sweeps/figures/supp_fig19b_zero_init_CADstanford.svg)
  - Source Data: [independent-pairing control](source_data/supp_fig19_independent_pairing_control.csv)
- Notebook for panels a-b: [uniform zero-initialization controls](hyperparameter_sweeps/TRICOT_uniform_zero_init_controls.ipynb)

### Supplementary Figure 20 - Coefficient-magnitude distributions

- Panel a
  - SVG: [B-cell](sup_analyses/figures/supp_fig20a_top1pct_coefficient_magnitude_bcell.svg)
  - Source Data: [coefficient-magnitude curves](source_data/supp_fig20_coefficient_magnitude_curves.csv)
- Panel b
  - SVG: [atherosclerosis](sup_analyses/figures/supp_fig20b_top1pct_coefficient_magnitude_cad.svg)
  - Source Data: [coefficient-magnitude curves](source_data/supp_fig20_coefficient_magnitude_curves.csv)
- Notebook for panels a-b: [coefficient-magnitude analysis](sup_analyses/top1pct_coefficient_magnitude_distribution.ipynb)

### Supplementary Figure 21 - Atherosclerosis state preservation

- Panel a
  - SVG: [state abundance](sup_analyses/figures/supp_fig21a_cad_state_abundance.svg)
  - Source Data: [state abundance](source_data/supp_fig21a_atherosclerosis_state_abundance.csv)
- Panel b
  - SVG: [consecutive-interval correlations](sup_analyses/figures/supp_fig21b_cad_state_transition_correlations.svg)
  - Source Data: [state correlations](source_data/supp_fig21b_atherosclerosis_state_correlations.csv)
- Notebook for panels a-b: [atherosclerosis state preservation](sup_analyses/CAD_state_preservation.ipynb)

## Supplementary tables

### Supplementary Table 1 - TRICOT runtime and peak GPU memory use in the case studies

- From the case-study training records.

### Supplementary Table 2 - B-cell weighted density

- CSV: [weighted density](benchmark_results/bcell/tables/weighted_density.csv)
- Notebook: [B-cell benchmark](benchmark_results/bcell/benchmark_bcell.ipynb)

### Supplementary Table 3 - Atherosclerosis weighted density

- CSV: [weighted density](benchmark_results/cad/tables/weighted_density.csv)
- Notebook: [atherosclerosis benchmark](benchmark_results/cad/benchmark_cad.ipynb)

### Supplementary Table 4 - Ground-truth interactions

- CSVs: [B-cell](benchmark_results/bcell/tables/ground_truth_link_counts.csv), [atherosclerosis](benchmark_results/cad/tables/ground_truth_link_counts.csv)
- Notebooks: [B-cell benchmark](benchmark_results/bcell/benchmark_bcell.ipynb), [atherosclerosis benchmark](benchmark_results/cad/benchmark_cad.ipynb)

### Supplementary Table 5 - Expression of perturbed TFs in the benchmark datasets

- CSV: [mean log-normalized expression and temporal SD](benchmark_results/perturbed_tf_expression.csv)
- Script: [benchmark TF expression](scripts/benchmark_tf_expression.py)

### Supplementary Table 6 - Representative B-cell regulatory phases

- CSV: [complete regulatory clusters](testcase_analysis/tables/bcell/bcell_regulatory_clusters.csv)
- Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)

### Supplementary Table 7 - Selected ReMap datasets

- TSV: [selected datasets](remap_shared_target_validation/data/selected_remap_datasets.tsv)
- Analysis notebook: [ReMap shared-target validation](remap_shared_target_validation/remap_shared_target_validation.ipynb)
- The TSV is the frozen selected-dataset manifest rather than a notebook-generated result.

### Supplementary Table 8 - ChIP-seq validation of overlapping target programs

- CSV: [extended shared-target validation](remap_shared_target_validation/tables/shared_target_validation_extended.csv)
- Notebook: [ReMap shared-target validation](remap_shared_target_validation/remap_shared_target_validation.ipynb)

### Supplementary Table 9 - Representative atherosclerosis regulatory phases

- CSV: [complete regulatory clusters](testcase_analysis/tables/cad/cad_regulatory_clusters.csv)
- Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)

### Supplementary Table 10 - Enrichment among inferred TRPS1/TSC22D1 targets

- CSV: [complete target enrichment](testcase_analysis/tables/cad/cad_top1pct_pathway_enrichment.csv)
- Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)

### Supplementary Table 11 - Enrichment after TRPS1/TSC22D1 knockdown

- CSV: [selected knockdown terms](experimental_validation/tables/selected_knockdown_pathway_terms.csv)
- Notebook: [knockdown pathway enrichment](experimental_validation/knockdown_deg_pathway_enrichment.ipynb)

### Supplementary Table 12 - Unsigned target recovery

- CSV: [unsigned recovery](experimental_validation/tables/trps1_tsc22d1_unsigned_recovery.csv)
- Notebook: [TRPS1/TSC22D1 validation](experimental_validation/trps1_tsc22d1_temporal_validation.ipynb)

### Supplementary Table 13 - Predicted and observed sign association

- CSV: [sign association](experimental_validation/tables/trps1_tsc22d1_sign_association.csv)
- Notebook: [TRPS1/TSC22D1 validation](experimental_validation/trps1_tsc22d1_temporal_validation.ipynb)

## Supplementary data

### Supplementary Data 1 - Complete B-cell regulatory phases

- CSV: [regulatory clusters](testcase_analysis/tables/bcell/bcell_regulatory_clusters.csv)
- Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)

### Supplementary Data 2 - ChIP-supported overlapping targets

- CSV: [ChIP-supported targets](remap_shared_target_validation/tables/chip_supported_shared_targets.csv)
- Notebook: [ReMap shared-target validation](remap_shared_target_validation/remap_shared_target_validation.ipynb)
- Preparation script: [GENCODE TSS preparation](remap_shared_target_validation/prepare_gencode_tss.py)

### Supplementary Data 3 - Complete atherosclerosis regulatory phases

- CSV: [regulatory clusters](testcase_analysis/tables/cad/cad_regulatory_clusters.csv)
- Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)

### Supplementary Data 4 - Complete enrichment among inferred TRPS1/TSC22D1 targets

- CSV: [complete target enrichment](testcase_analysis/tables/cad/cad_top1pct_pathway_enrichment.csv)
- Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)

### Supplementary Data 5 - Human bulk differential-expression results

- CSVs: [TRPS1](experimental_validation/inputs/trps1_bulk_de.csv), [TSC22D1](experimental_validation/inputs/tsc22d1_bulk_de.csv), [ZEB2](experimental_validation/inputs/zeb2_bulk_de.csv)
- Script: [bulk differential expression](scripts/run_bulk_differential_expression.py)

### Supplementary Data 6 - Complete knockdown pathway enrichment

- CSVs: [TRPS1 down](experimental_validation/tables/trps1_down_after_knockdown_pathway_enrichment.csv), [TRPS1 up](experimental_validation/tables/trps1_up_after_knockdown_pathway_enrichment.csv), [TSC22D1 down](experimental_validation/tables/tsc22d1_down_after_knockdown_pathway_enrichment.csv), [TSC22D1 up](experimental_validation/tables/tsc22d1_up_after_knockdown_pathway_enrichment.csv)
- Notebook: [knockdown pathway enrichment](experimental_validation/knockdown_deg_pathway_enrichment.ipynb)

### Supplementary Data 7 - Gene-level target validation

- CSVs: [TRPS1](experimental_validation/tables/trps1_target_validation.csv), [TSC22D1](experimental_validation/tables/tsc22d1_target_validation.csv)
- Notebook: [TRPS1/TSC22D1 validation](experimental_validation/trps1_tsc22d1_temporal_validation.ipynb)

### Supplementary Data 8 - Complete and selected validation subnetworks

- CSVs: [complete candidate table](experimental_validation/tables/trps1_tsc22d1_full_subnetwork.csv), [selected subnetwork](experimental_validation/tables/trps1_tsc22d1_final_subnetwork.csv)
- Notebook: [selected global subnetwork](experimental_validation/select_global_subnetwork.ipynb)

### Supplementary Data 9 - B-cell fate scores and differential-expression comparisons

- CSVs: [D3-D4 comparison](testcase_analysis/tables/bcell/bcell_d3_d4_tf_fate_de_comparison.csv), [D5-D6 comparison](testcase_analysis/tables/bcell/bcell_d5_d6_tf_fate_de_comparison.csv), [D3-D4 regulatory shift](testcase_analysis/tables/bcell/bcell_d3_d4_regulatory_shift_tf_ranking.csv), [D3-D4 fate preference](testcase_analysis/tables/bcell/bcell_d3_d4_fate_preference_effect_tf_ranking.csv), [D5-D6 regulatory shift](testcase_analysis/tables/bcell/bcell_d5_d6_regulatory_shift_tf_ranking.csv), [D5-D6 fate preference](testcase_analysis/tables/bcell/bcell_d5_d6_fate_preference_effect_tf_ranking.csv)
- Notebook: [B-cell test case](testcase_analysis/BCell_testcase_analysis.ipynb)

### Supplementary Data 10 - Atherosclerosis fate scores and differential-expression comparisons

- CSVs: [W7-W9 comparison](testcase_analysis/tables/cad/cad_smc_fmc_tf_fate_de_comparison.csv), [W12-W16 comparison](testcase_analysis/tables/cad/cad_fmc_cmc_tf_fate_de_comparison.csv), [W7-W9 regulatory shift](testcase_analysis/tables/cad/cad_smc_fmc_regulatory_shift_tf_ranking.csv), [W7-W9 fate preference](testcase_analysis/tables/cad/cad_smc_fmc_fate_preference_effect_tf_ranking.csv), [W12-W16 regulatory shift](testcase_analysis/tables/cad/cad_fmc_cmc_regulatory_shift_tf_ranking.csv), [W12-W16 fate preference](testcase_analysis/tables/cad/cad_fmc_cmc_fate_preference_effect_tf_ranking.csv)
- Notebook: [atherosclerosis test case](testcase_analysis/CAD_testcase_analysis.ipynb)

### Supplementary Data 11 - Curated B-cell gene panel

- CSV: [B-cell gene panel](data/bcell/gene_references/bcell_gene_panel.csv)

### Supplementary Data 12 - Atherosclerosis test-case gene lists

- Files: [CAD-GWAS-proximal genes](data/cad/gene_references/GWAS_proximity_filtered.csv), [timepoint-variable TFs](data/cad/gene_references/timepoint_var_tf.txt)
