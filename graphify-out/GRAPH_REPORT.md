# Graph Report - crunch-cube  (2026-12-30)

## Corpus Check
- Large corpus: 460 files · ~554,836 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 5400 nodes · 10553 edges · 352 communities (57 shown, 295 thin omitted)
- Extraction: 80% EXTRACTED · 20% INFERRED · 0% AMBIGUOUS · INFERRED: 2098 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Slice Partition API
- Strand Partition API
- Lazyproperty and Second-Order Measures
- Matrix Cube Measures
- Legacy Slice Integration Tests
- Assembler Sort and Hidden Tests
- Slice Sorting Integration Tests
- Matrix Cube Measure Tests
- Enums and Dimension Types
- Stripe Cube Measure Tests
- Cube and MR Tests
- Headers and Subtotals Tests
- Sort Helper Unit Tests
- Stripe Cube Measures
- Matrix and Stripe Measure Tests
- Smoothing and Residual Tests
- Dimension Model
- Matrix Subtotals and Pairwise
- Matrix Proportion Measures
- Marginal Measures
- Cube Partition Unit Tests
- Stripe Measures
- Dimensions Construction
- Sum Subtotals
- Strand Assembler Tests
- Project Docs and Release Process
- Assembler Unit Tests
- Scale Mean and Median
- Dimension Tests
- Numeric Array Tests
- Dimension Elements
- Sort Column Tests
- Strand Integration Tests
- MR Cube Count Classes
- Disaggregated Missings
- Scale Means Tests
- Partition API Docs
- Pairwise Significance
- Cat-by-Cat Cube Counts
- Sort-by-Value Helpers
- Stripe Scaled Counts
- Subtotal Tests
- _BaseAnchoredCollator
- Element
- Test_BaseOrderHelper
- _BaseCubeCounts
- _ColumnProportions
- _SmoothedMeasure
- _Zscores
- _BaseSubtotals
- cube.py
- CubeSet
- _ArrXCatCubeCounts
- _CatXMrCubeCounts
- _MrXCatCubeCounts
- _MrXMrCubeCounts
- _BaseTableValue
- _PairwiseSigTstats
- _Nub
- with
- _CatXArrCubeCounts
- _MrXArrCubeCounts
- parametrize
- _Subtotals
- _ArrXArrCubeCounts
- CubeMeasures
- _ScaleMeanStderr
- test_scale_additional_measures.py
- _OrderSpec
- _BaseOrderHelper
- _TableUnweightedBases
- _TableWeightedBases
- initializer_mock()
- TestSortByValueCollator
- .__init__()
- _Subtotal
- Test_SortRowsByBaseColumnHelper
- _ColumnUnweightedBases
- _ColumnWeightedBases
- Test_MarginWeightedBase
- fixture
- _RowUnweightedBases
- _RowWeightedBases
- _ScaleMeanStddev
- Test_BaseSubtotals
- WaveDiffSubtotals
- SortByValueCollator
- ORDER_FORMAT
- TestCubeSet
- _ElementIdShim
- _MarginTableProportion
- collator.py
- _BaseCubeOverlaps
- _BaseSortByValueHelper
- _DisaggregatedMissings
- Test_PairwiseSigTstats
- PairwiseSignificance
- Test_ElementIdShim
- _TableProportionVariances
- _UnweightedBases
- Test_OrderSpec
- TestWaveDiffSubtotals
- _CatCubeCounts
- TestIntegrated_SubtotalDifferences
- Test_SortRowsByInsertedColumnHelper
- .__init__()
- NegativeTermSubtotals
- _WeightedBases
- TestIntegratedCube
- fixture
- _OverlapMeasure
- _BaseSortColumnsByValueHelper
- Test_SortRowsByMarginalHelper
- _ColumnProportionsDiff
- _MarginUnweightedBase
- WaveDiffSubtotal
- _CatCubeSums
- CubeMeasures
- _MrCubeCounts
- _NumArrCubeCounts
- TestCube
- PayloadOrderCollator
- _BaseSortRowsByValueHelper
- Test_BaseMarginal
- _PopulationProportions
- _PopulationProportionStderrs
- _TableProportionStderrs
- TestOverlapsPairwiseSignificance
- TestLazyPropertyDecorator
- .readthedocs.yaml
- ExplicitOrderCollator
- _Measures
- Test_MarginTableBase
- PositiveTermSubtotals
- _BaseOrderHelper
- _Means
- _TableProportionStddevs
- parametrize
- _DimensionType
- _ColumnComparableCounts
- _RowComparableCounts
- TestSumSubtotals
- env
- test_headers_and_subtotals.py
- _CovarianceMeasure
- TestStripeMeasures
- _ProportionVariances
- StripeMeasures
- LazyCubeResponseLoader
- workflows/release.yml
- CUBE_MEASURE
- MinBaseSizeMask
- matrix/assembler.py
- _SortColumnsByBaseRowHelper
- _CatCubeMeans
- _CatCubeMedians
- test_index_table.py
- TestMeanDifferenceSignificance
- dimension.py
- _UnweightedValidCountsMeasure
- _SortRowsByLabelHelper
- _Pvalues
- Test_BaseCollator
- _MeanMeasure
- _ColumnOrderHelper
- _SortColumnsByLabelHelper
- changelog
- build
- tag
- with
- _MediansMeasure
- _UnweightedCountMeasure
- _WeightedCountMeasure
- _ElementTransforms
- _SingleSidedMovingAvgSmoother
- Test_BaseSecondOrderMeasure
- _TableProportions
- repos
- .__init__()
- Test_Nub
- Test_CatXCatCubeMeans
- Test_MrXCatCubeMeans
- Test_CatXCatCubeStdDev
- Test_CatXMrCubeStdDev
- Test_CatXCatCubeSums
- Test_CatXMrCubeSum
- Test_MrXCatCubeSum
- Documentation index
- pypi
- Read the Docs requirements
- TestStrandMeansSmoothing
- TestIntegrated_MeanMeasure
- Test_RowStandardError
- Test_TableProportions
- Test_TableStandardError
- Test_BaseScaledCountMarginal
- Test_ColumnStandardError
- Test_PairwiseMeansSigPvals
- setup-worktree.sh
- function_mock()
- Crunch Logo (segmented C mark in blue, green and p

## God Nodes (most connected - your core abstractions)
1. `lazyproperty` - 1199 edges
2. `instance_mock()` - 328 edges
3. `property_mock()` - 247 edges
4. `Cube` - 244 edges
5. `_Slice` - 165 edges
6. `Dimension` - 120 edges
7. `SecondOrderMeasures` - 108 edges
8. `Test_LegacySlice` - 90 edges
9. `DIMENSION_TYPE` - 88 edges
10. `Test_Slice` - 85 edges

## Surprising Connections (you probably didn't know these)
- `CubeSet and dimension inflation` --conceptually_related_to--> `CubeSet`  [INFERRED]
  HISTORY.md → src/cr/cube/cube.py
- `Cube` --conceptually_related_to--> `Crunch cube JSON response`  [INFERRED]
  src/cr/cube/cube.py → README.md
- `Dimension objects API reference` --references--> `Dimension`  [EXTRACTED]
  docs/source/dimension.rst → src/cr/cube/dimension.py
- `Cube objects API reference` --references--> `CubeSet`  [EXTRACTED]
  docs/source/cube.rst → src/cr/cube/cube.py
- `Cube objects API reference` --references--> `Cube`  [EXTRACTED]
  docs/source/cube.rst → src/cr/cube/cube.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Release pipeline: build, PyPI, Nexus** — releasing_ci_gate, releasing_build_job, releasing_pypi_job, releasing_nexus_job [EXTRACTED 1.00]
- **PR title and label drive release notes** — github_pull_request_template, agents, readme, releasing_generated_release_notes [EXTRACTED 1.00]
- **Column/row pairwise significance expectation fixtures** — tests_expectations_cat_x_cat_hirotsu_chi_squared, tests_expectations_cat_x_cat_hirotsu_pvals, tests_expectations_cat_x_cat_with_hs_hirotsu_pvals, tests_expectations_mr_x_cat_chi_squared_rows, tests_expectations_mr_x_cat_pairwise_pvals [INFERRED 0.75]

## Communities (352 total, 295 thin omitted)

### Community 2 - "Lazyproperty and Second-Order Measures"
Cohesion: 0.02
Nodes (7): _ColumnSquaredBases, _ColumnStandardError, _RowProportions, SecondOrderMeasures, _TableStandardError, _ColumnPairwiseSignificance, lazyproperty

### Community 3 - "Matrix Cube Measures"
Cohesion: 0.02
Nodes (26): _BaseCubeMeans, _BaseCubeMeasure, _BaseCubeMedians, _BaseCubeStdDev, _BaseCubeSums, _BaseUnconditionalCubeCounts, _CatXCatCubeMeans, _CatXCatCubeMedians (+18 more)

### Community 7 - "Matrix Cube Measure Tests"
Cohesion: 0.03
Nodes (14): Test_BaseCubeCounts, Test_BaseCubeMeasure, Test_BaseCubeStdDev, Test_BaseUnconditionalCubeCounts, Test_CatXCatCubeMedians, Test_CatXMrCubeMeans, Test_CatXMrCubeMedians, Test_MrXCatCubeMedians (+6 more)

### Community 8 - "Enums and Dimension Types"
Cohesion: 0.04
Nodes (9): DIMENSION_TYPE, MeansScalar, Smoother, _BaseSubtotals, NanSubtotals, NegativeTermSubtotals, SumSubtotals, _SmoothedMeasure (+1 more)

### Community 9 - "Stripe Cube Measure Tests"
Cohesion: 0.04
Nodes (16): Test_BaseCubeMeans, Test_BaseCubeMedians, Test_BaseCubeSum, Test_AudienceRatio, Test_ColumnProportions, Test_ColumnShareSum, Test_RowProportions, Test_RowShareSum (+8 more)

### Community 10 - "Cube and MR Tests"
Cohesion: 0.05
Nodes (68): Cube, test_1D_mr_with_means(), test_3D_with_means(), test_array_x_mr_by_cell(), test_array_x_mr_by_col(), test_array_x_mr_by_row(), test_as_array_cat_x_mr(), test_as_array_cat_x_mr_pruned_col() (+60 more)

### Community 13 - "Sort Helper Unit Tests"
Cohesion: 0.05
Nodes (7): Test_SortColumnsByBaseRowHelper, Test_SortRowsByDerivedColumnHelper, Test_UnweightedCounts, Test_WeightedCounts, Test_Means, Test_Median, instance_mock()

### Community 14 - "Stripe Cube Measures"
Cohesion: 0.04
Nodes (10): _BaseCubeCounts, _BaseCubeMeans, _BaseCubeMeasure, _BaseCubeMedians, _BaseCubeStdDev, _BaseCubeSums, _CatCubeStdDev, _MrCubeMeans (+2 more)

### Community 16 - "Smoothing and Residual Tests"
Cohesion: 0.05
Nodes (4): Test_Slice, TestStandardizedResiduals, TestSliceSmoothing, load_python_expression()

### Community 18 - "Matrix Subtotals and Pairwise"
Cohesion: 0.04
Nodes (8): _ColumnIndex, _ColumnIndexSmoothed, _Medians, _PairwiseMeansSigPVals, _PairwiseMeansSigTStats, _StdDev, NanSubtotals, TestNanSubtotals

### Community 19 - "Matrix Proportion Measures"
Cohesion: 0.04
Nodes (8): _BaseSecondOrderMeasure, _PopulationProportions, _PopulationStandardError, _RowStandardError, _Sums, _TableProportions, Test_PopulationProportions, Test_PopulationStandardError

### Community 20 - "Marginal Measures"
Cohesion: 0.04
Nodes (6): MARGINAL_ORIENTATION, _BaseMarginal, _BaseScaledCountMarginal, _MarginSquaredBase, _MarginTableBase, TestSecondOrderMeasures

### Community 22 - "Stripe Measures"
Cohesion: 0.04
Nodes (6): _BaseSecondOrderMeasure, _Medians, _ShareSum, _Sums, _UnweightedCounts, _WeightedCounts

### Community 23 - "Dimensions Construction"
Cohesion: 0.07
Nodes (5): Dimensions, TestIntegrated_Measures, TestIntegratedDimensions, TestCubemeasure, TestMeasures

### Community 24 - "Sum Subtotals"
Cohesion: 0.04
Nodes (7): _ColumnShareSum, _RowShareSum, _TotalShareSum, _UnweightedCounts, _WeightedCounts, OverlapSubtotals, SumSubtotals

### Community 25 - "Strand Assembler Tests"
Cohesion: 0.07
Nodes (4): TestStripeAssembler, Test_BaseOrderHelper, TestStripeAssembler, Test_Strand

### Community 26 - "Project Docs and Release Process"
Cohesion: 0.06
Nodes (32): AGENTS.md contributor and agent guide, CI checks (black, flake8, check-manifest, mypy, pytest), crunch-release skill, Cube: dimensions and measures, Pull request template, HISTORY.md (frozen at 3.3.12), CubeSet and dimension inflation, Measure consolidation (+24 more)

### Community 28 - "Scale Mean and Median"
Cohesion: 0.05
Nodes (4): _ScaleMean, _ScaleMedian, Test_ScaleMean, Test_ScaleMedian

### Community 29 - "Dimension Tests"
Cohesion: 0.08
Nodes (3): TestDimension, TestIntegratedDimension, TestDimension

### Community 32 - "Dimension Elements"
Cohesion: 0.07
Nodes (5): Elements, TestIntegrated_Subtotals, TestIntegratedElements, Test_ValidElements, TestElements

### Community 33 - "Sort Column Tests"
Cohesion: 0.07
Nodes (6): Test_BaseSortColumnsByValueHelper, TestNanSubtotals, Test_UnweightedCounts, Test_WeightedCounts, Test_BaseMeasure, property_mock()

### Community 35 - "MR Cube Count Classes"
Cohesion: 0.07
Nodes (4): _ArrXMrCubeCounts, _NumArrXMrCubeCounts, Test_ArrXMrCubeCounts, Test_NumArrXMrCubeCounts

### Community 37 - "Scale Means Tests"
Cohesion: 0.06
Nodes (34): test_ca_cat_x_items(), test_ca_items_x_cat(), test_ca_itmes_x_cat_var_scale_means(), test_ca_x_mr(), test_ca_x_mr_with_hs_and_pruning(), test_cat_hs_x_cat_hs_var_scale_means(), test_cat_nps_numval_x_cat_var_scale_means(), test_cat_single_element_x_cat() (+26 more)

### Community 38 - "Partition API Docs"
Cohesion: 0.06
Nodes (4): Partition objects API reference, Quick Start guide, Cube partitions, CubePartition

### Community 39 - "Pairwise Significance"
Cohesion: 0.06
Nodes (3): _PairwiseSignificaneBetweenSubvariablesHelper, _PairwiseSigPValsForSubvar, _PairwiseSigTStatsForSubvar

### Community 42 - "Sort-by-Value Helpers"
Cohesion: 0.08
Nodes (3): _SortByMeasureHelper, Test_BaseSortByValueHelper, Test_SortByMeasureHelper

### Community 47 - "Test_BaseOrderHelper"
Cohesion: 0.09
Nodes (5): MEASURE, _RowOrderHelper, Test_BaseOrderHelper, Test_ColumnOrderHelper, Test_RowOrderHelper

### Community 50 - "_SmoothedMeasure"
Cohesion: 0.07
Nodes (5): _ColumnProportionsSmoothed, _Means, _MeansSmoothed, _ScaleMeanSmoothed, _SmoothedMeasure

### Community 53 - "cube.py"
Cohesion: 0.08
Nodes (4): _BaseMeasure, _StdDevMeasure, _WeightedSquaredCountsMeasure, _WeightedValidCountsMeasure

### Community 59 - "_BaseTableValue"
Cohesion: 0.08
Nodes (5): _BaseTableValue, _TableBase, _TableBasesRange, Test_TableBase, Test_TableBasesRange

### Community 61 - "_Nub"
Cohesion: 0.08
Nodes (3): _Nub, Test_Nub, Test_MeansScalar

### Community 62 - "with"
Cohesion: 0.07
Nodes (26): env, runs-on, steps, strategy, COVERALLS_REPO_TOKEN, GITHUB_TOKEN, jobs, build (+18 more)

### Community 70 - "test_scale_additional_measures.py"
Cohesion: 0.08
Nodes (23): test_bivariate_cat(), test_ca_cat_x_items(), test_ca_items_x_cat(), test_ca_x_mr(), test_ca_x_mr_with_hs_and_pruning(), test_cat_array_cat_dim_first(), test_cat_array_subvar_dim_first(), test_cat_single_element_x_cat() (+15 more)

### Community 75 - "initializer_mock()"
Cohesion: 0.13
Nodes (4): Test_BaseSubtotals, Test_SingleSideMovingAvgSmoother, TestSmoother, initializer_mock()

### Community 79 - "Test_SortRowsByBaseColumnHelper"
Cohesion: 0.10
Nodes (3): _SortRowsByBaseColumnHelper, _SortRowsByDerivedColumnHelper, Test_SortRowsByBaseColumnHelper

### Community 88 - "WaveDiffSubtotals"
Cohesion: 0.09
Nodes (3): WaveDiffSubtotals, TestNegativeTermSubtotals, TestSumSubtotals

### Community 90 - "ORDER_FORMAT"
Cohesion: 0.11
Nodes (4): ORDER_FORMAT, TestExplicitOrderCollator, TestPayloadOrderCollator, TestSortByValueCollator

### Community 95 - "_BaseCubeOverlaps"
Cohesion: 0.10
Nodes (3): _BaseCubeOverlaps, _CatXMrOverlaps, _MrXMrOverlaps

### Community 96 - "_BaseSortByValueHelper"
Cohesion: 0.10
Nodes (3): _BaseSortByValueHelper, _SortByLabelHelper, Test_SortByLabelHelper

### Community 101 - "_TableProportionVariances"
Cohesion: 0.12
Nodes (4): PositiveTermSubtotals, _TableProportionVariances, TestPositiveTermSubtotals, Test_TableProportionVariances

### Community 119 - "_CatCubeSums"
Cohesion: 0.13
Nodes (4): _CatCubeSums, _MrCubeSums, Test_CatCubeSums, Test_MrCubeSums

### Community 132 - ".readthedocs.yaml"
Cohesion: 0.14
Nodes (13): build, os, tools, formats, method, path, requirements, python (+5 more)

### Community 142 - "parametrize"
Cohesion: 0.15
Nodes (3): Test_BaseOrderHelper, Test_SortRowsByColumnValueHelper, Test_SortRowsByInsertedColumnHelper

### Community 147 - "env"
Cohesion: 0.26
Nodes (12): steps, GH_REPO, GH_TOKEN, UV_PUBLISH_PASSWORD, UV_PUBLISH_TOKEN, UV_PUBLISH_USERNAME, steps, steps (+4 more)

### Community 154 - "workflows/release.yml"
Cohesion: 0.18
Nodes (10): permissions, concurrency, cancel-in-progress, group, env, RELEASE_TAG, name, permissions (+2 more)

### Community 159 - "_CatCubeMeans"
Cohesion: 0.20
Nodes (3): _CatCubeMeans, Test_CatCubeMeans, Test_MrCubeMeans

### Community 160 - "_CatCubeMedians"
Cohesion: 0.20
Nodes (3): _CatCubeMedians, Test_CatCubeMedians, Test_MrCubeMedians

### Community 161 - "test_index_table.py"
Cohesion: 0.18
Nodes (9): test_cat_x_cat_slice_column_index(), test_cat_x_mr_slice_column_index(), test_mr_single_cat_x_mr(), test_mr_x_3vl_index_tables_parity_with_nssat(), test_mr_x_cat_slice_column_index(), test_mr_x_mr_index_tables_parity_with_nssat(), test_mr_x_mr_index_tables_parity_with_whaam_and_r(), test_mr_x_mr_single_cat() (+1 more)

### Community 163 - "dimension.py"
Cohesion: 0.24
Nodes (3): _formatter(), format(), format_datetime()

### Community 171 - "changelog"
Cohesion: 0.25
Nodes (7): labels, title, changelog, categories, exclude, authors, labels

### Community 172 - "build"
Cohesion: 0.25
Nodes (8): name, runs-on, jobs, build, nexus, name, needs, runs-on

### Community 173 - "tag"
Cohesion: 0.25
Nodes (8): tag, on, release, workflow_dispatch, types, description, required, inputs

### Community 174 - "with"
Cohesion: 0.25
Nodes (8): with, fetch-depth, if-no-files-found, name, path, python-version, ref, version

### Community 182 - "repos"
Cohesion: 0.29
Nodes (6): args, id, repos, hooks, repo, rev

### Community 194 - "Documentation index"
Cohesion: 0.50
Nodes (4): Cube objects API reference, Dimension objects API reference, Documentation index, Travis CI and Coveralls (docs mention)

### Community 195 - "pypi"
Cohesion: 0.50
Nodes (4): pypi, name, needs, runs-on

### Community 196 - "Read the Docs requirements"
Cohesion: 0.50
Nodes (4): Read the Docs requirements, scipy, sphinx-rtd-theme, tabulate

## Knowledge Gaps
- **14 isolated node(s):** `Sort-by-value ordering`, `Pruning of empty rows and columns`, `Scale mean, median and std measures`, `Population counts and fraction`, `Numeric array measures` (+9 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 1879 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **295 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `lazyproperty` connect `Lazyproperty and Second-Order Measures` to `Slice Partition API`, `Strand Partition API`, `Matrix Cube Measures`, `Enums and Dimension Types`, `Stripe Cube Measure Tests`, `Cube and MR Tests`, `Slice Public Measures`, `Stripe Cube Measures`, `Dimension Model`, `Matrix Subtotals and Pairwise`, `Matrix Proportion Measures`, `Marginal Measures`, `Stripe Measures`, `Dimensions Construction`, `Sum Subtotals`, `Scale Mean and Median`, `Slice Marginal Assembly`, `Dimension Elements`, `MR Cube Count Classes`, `Disaggregated Missings`, `Partition API Docs`, `Pairwise Significance`, `Array Stripe Counts`, `Cat-by-Cat Cube Counts`, `Sort-by-Value Helpers`, `Stripe Scaled Counts`, `Subtotal Tests`, `_BaseAnchoredCollator`, `Element`, `Test_BaseOrderHelper`, `_BaseCubeCounts`, `_ColumnProportions`, `_SmoothedMeasure`, `_Zscores`, `_BaseSubtotals`, `cube.py`, `CubeSet`, `_ArrXCatCubeCounts`, `_CatXMrCubeCounts`, `_MrXCatCubeCounts`, `_MrXMrCubeCounts`, `_BaseTableValue`, `_PairwiseSigTstats`, `_Nub`, `_CatXArrCubeCounts`, `_MrXArrCubeCounts`, `_Subtotals`, `_ArrXArrCubeCounts`, `CubeMeasures`, `_ScaleMeanStderr`, `_OrderSpec`, `_BaseOrderHelper`, `_TableUnweightedBases`, `_TableWeightedBases`, `_Subtotal`, `Test_SortRowsByBaseColumnHelper`, `_ColumnUnweightedBases`, `_ColumnWeightedBases`, `Test_MarginWeightedBase`, `_RowUnweightedBases`, `_RowWeightedBases`, `_ScaleMeanStddev`, `WaveDiffSubtotals`, `SortByValueCollator`, `ORDER_FORMAT`, `_ElementIdShim`, `_MarginTableProportion`, `collator.py`, `_BaseCubeOverlaps`, `_BaseSortByValueHelper`, `_DisaggregatedMissings`, `PairwiseSignificance`, `_TableProportionVariances`, `_UnweightedBases`, `TestWaveDiffSubtotals`, `_CatCubeCounts`, `Test_SortRowsByInsertedColumnHelper`, `NegativeTermSubtotals`, `_WeightedBases`, `_OverlapMeasure`, `_BaseSortColumnsByValueHelper`, `Test_SortRowsByMarginalHelper`, `_ColumnProportionsDiff`, `_MarginUnweightedBase`, `WaveDiffSubtotal`, `_CatCubeSums`, `CubeMeasures`, `_MrCubeCounts`, `_NumArrCubeCounts`, `PayloadOrderCollator`, `_BaseSortRowsByValueHelper`, `_PopulationProportions`, `_PopulationProportionStderrs`, `_TableProportionStderrs`, `TestLazyPropertyDecorator`, `ExplicitOrderCollator`, `_Measures`, `._pairwise_means_indices()`, `.pairwise_indices()`, `_BaseOrderHelper`, `_Means`, `_TableProportionStddevs`, `_DimensionType`, `_ColumnComparableCounts`, `_RowComparableCounts`, `_CovarianceMeasure`, `TestStripeMeasures`, `_ProportionVariances`, `StripeMeasures`, `CUBE_MEASURE`, `MinBaseSizeMask`, `matrix/assembler.py`, `_SortColumnsByBaseRowHelper`, `_CatCubeMeans`, `_CatCubeMedians`, `dimension.py`, `_UnweightedValidCountsMeasure`, `_SortRowsByLabelHelper`, `_Pvalues`, `_MeanMeasure`, `_ColumnOrderHelper`, `_SortColumnsByLabelHelper`, `_MediansMeasure`, `_UnweightedCountMeasure`, `_WeightedCountMeasure`, `_ElementTransforms`, `_SingleSidedMovingAvgSmoother`, `_TableProportions`, `.derived_column_idxs()`, `.diff_column_idxs()`, `._slice_idxs()`, `._ca_as_0th()`, `.cube_index()`, `._cube_response()`, `.description()`, `.dimensions()`, `.has_weighted_counts()`, `.is_single_filter_col_cube()`, `.missing()`, `.n_responses()`, `.name()`, `.ndim()`, `._numeric_array_dimension()`, `._numeric_measure_references()`, `._numeric_measure_subvariables()`, `.partitions()`, `.population_fraction()`, `.title()`, `.valid_counts_summary_range()`?**
  _High betweenness centrality (0.661) - this node is a cross-community bridge._
- **Are the 205 inferred relationships involving `lazyproperty` (e.g. with `_BaseAnchoredCollator` and `_BaseCollator`) actually correct?**
  _`lazyproperty` has 205 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Sort-by-value ordering`, `Pruning of empty rows and columns`, `Scale mean, median and std measures` to the rest of the system?**
  _14 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Slice Partition API` be split into smaller, more focused modules?**
  _Cohesion score 0.015384615384615385 - nodes in this community are weakly interconnected._
- **Why does `Cube` connect `Cube and MR Tests` to `Lazyproperty and Second-Order Measures`, `Legacy Slice Integration Tests`, `Assembler Sort and Hidden Tests`, `Slice Sorting Integration Tests`, `Matrix Cube Measure Tests`, `Enums and Dimension Types`, `Stripe Cube Measure Tests`, `Headers and Subtotals Tests`, `Smoothing and Residual Tests`, `Marginal Measures`, `Cube Partition Unit Tests`, `Dimensions Construction`, `Strand Assembler Tests`, `Project Docs and Release Process`, `Assembler Unit Tests`, `Dimension Tests`, `Numeric Array Tests`, `Dimension Elements`, `Strand Integration Tests`, `Scale Means Tests`, `Partition API Docs`, `Array Stripe Counts`, `cube.py`, `test_scale_additional_measures.py`, `.__init__()`, `TestCubeSet`, `TestIntegrated_SubtotalDifferences`, `TestIntegratedCube`, `_CatCubeSums`, `TestCube`, `TestOverlapsPairwiseSignificance`, `parametrize`, `TestStripeMeasures`, `CUBE_MEASURE`, `_CatCubeMeans`, `_CatCubeMedians`, `test_index_table.py`, `TestMeanDifferenceSignificance`, `_UnweightedCountMeasure`, `_WeightedCountMeasure`, `Test_Nub`, `Documentation index`, `TestStrandMeansSmoothing`, `._slice_idxs()`, `TestIntegrated_MeanMeasure`, `.augment_response()`, `._ca_as_0th()`, `.cube_index()`, `._cube_response()`, `.description()`, `.dimensions()`, `.has_weighted_counts()`, `.inflate()`, `.is_single_filter_col_cube()`, `.missing()`, `.n_responses()`, `.name()`, `.ndim()`, `._numeric_array_dimension()`, `._numeric_measure_references()`, `._numeric_measure_subvariables()`, `.partitions()`, `.population_fraction()`, `.__repr__()`, `.title()`, `.valid_counts_summary_range()`?**
  _High betweenness centrality (0.176) - this node is a cross-community bridge._
- **Are the 193 inferred relationships involving `Cube` (e.g. with `Crunch cube JSON response` and `CubePartition`) actually correct?**
  _`Cube` has 193 INFERRED edges - model-reasoned connections that need verification._
- **Should `Strand Partition API` be split into smaller, more focused modules?**
  _Cohesion score 0.017470472440944882 - nodes in this community are weakly interconnected._
