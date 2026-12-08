# Reproducing the registered geography of weaving heritage in China

Start with the provincial recount to compare registration records with unique project code–province links. Obtain `Supplementary_Data.zip` from the study’s supplementary materials. This single archive supplies all inputs for the recount and the Moran’s I tests.

## Quick start

1. Clone this repository or download it from GitHub. Open a terminal in the directory containing this README.
2. Create a folder called `data` **beside** the repository and put `Supplementary_Data.zip` there. Leave the ZIP intact. The examples write to a separate sibling folder called `results`.
3. Use Python 3.12. To create a virtual environment, run `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash or Zsh. Then run the following commands from the repository root.

```sh
python -m pip install numpy==1.26.4 pyproj==3.7.2 shapely==2.1.2
python weaving/recount_supplement.py --source ../data/Supplementary_Data.zip --out ../results/recount
```

Open `../results/recount/weaving_spatial_metrics.csv`. Its six rows cover three phases (`initial`, `combined`, `added`) on two province sets (`all_31`, `represented_26`). Compare `subitems` with `links` on the same row. The `added` rows count extension records and code–province pairs first appearing in those extensions. Multiply `share_tv` by 100 to express the difference between the two province-share distributions as a percentage.

## Moran’s I and the record-to-link audit

Use the same ZIP. Run the commands in order and pass the **same output directory** to both.

```sh
python spatial_inference/moran_randomization.py --source ../data/Supplementary_Data.zip --out ../results/moran
python spatial_inference/verify_audit.py --source ../data/Supplementary_Data.zip --out ../results/moran
```

The first command writes the observed statistics and permutation p-values to `moran_permutation_tests.csv`. The second independently checks the 30 tests using 99,999 permutations per province set and writes the record-level assignments to `extension_link_audit.csv`.

## Full registry analysis

Use this route if you have the study’s separately curated `01_raw_data` directory. It contains the original register extracts, reviewed classifications, comparison tables and boundary geometry. The quick start above works with the coded rows supplied in the supplement.

```sh
python weaving/run_registry.py --raw ../data/01_raw_data --out ../results/registry
```

For province counts, open `counting_units_by_province.csv`. For the effect of omitting each project code in turn, open `leave_one_code_out.csv`.

## Analyses that use applicant locations

Add the packages below to the quick-start environment. Put `IhChina_2006-2021.shp` and its matching `.shx`, `.dbf`, `.prj` and `.cpg` files in `../data/points/`. Obtain the five files from the original release. [Guo et al. point dataset, version 1, DOI 10.3974/geodb.2021.12.01.V1](https://www.geodoi.ac.cn/WebEn/doi.aspx?Id=1925)

```sh
python -m pip install pandas==2.3.3 scipy==1.17.1 geopandas==1.1.4 pyogrio==0.13.0 rasterio==1.4.3 affine==2.4.0 requests==2.32.5 lxml==6.1.0 beautifulsoup4==4.14.3
```

### Kernel-density bandwidths

This analysis also uses QGIS 3.44.15. If `qgis_process` is outside your PATH, replace it with the quoted path to your QGIS processing executable or Windows launcher (for example, `qgis_process-qgis-ltr.bat`).

```sh
python weaving/kde_sensitivity.py --source ../data/Supplementary_Data.zip --points ../data/points/IhChina_2006-2021.shp --qgis qgis_process --out ../results/kde
```

The output, `kde_bandwidth_sensitivity.csv`, compares the two weighting rules at each of three bandwidths.

### Province-boundary sensitivity

Run the full registry analysis first. Save the full-resolution `geoBoundaries-CHN-ADM1.geojson` from the pinned release in `../data/`. [geoBoundaries gbOpen CHN ADM1, revision 9469f09](https://github.com/wmgeolab/geoBoundaries/tree/9469f09/releaseData/gbOpen/CHN/ADM1)

```sh
python weaving/boundary_sensitivity.py --raw ../data/01_raw_data --counts ../results/registry --boundaries ../data/geoBoundaries-CHN-ADM1.geojson --points ../data/points/IhChina_2006-2021.shp --out ../results/boundary
```

Open `licensed_boundary_moran_summary.csv` for the comparison across boundaries. If you also have the original masked extension-row raster, append `--mask-raster ../data/extension_rows.tif` to write the grid-cell comparison to `mask_support.json`.

### Province rankings and hotspots in published study populations

Put the second study supplement, `External_Reanalysis_Data.zip`, in `../data/`. The commands below use local copies of the pinned register (`subitems.json`) and four reference documents (`national.xml`, `fine.xml`, `central.xml` and `guo.html` in `../data/sources/`). If you have internet access to the upstream sources, omit `--register` and `--sources` with their values to let the script fetch them. The script checks the register and all five point files against the fingerprints in the supplement.

```sh
python -m zipfile -e ../data/External_Reanalysis_Data.zip ../data/external
python cross_study/replay.py --inputs ../data/external/inputs --points ../data/points/IhChina_2006-2021.shp --register ../data/subitems.json --sources ../data/sources --out ../results/cross_study
```

Compare the CSVs in `../results/cross_study/` with their counterparts in `../data/external/results/`. Start with `province_rankings.csv` for rank changes and `named_hotspot_peaks.csv` for peak locations by bandwidth.

## 中文快速上手

先将 `Supplementary_Data.zip` 放在仓库旁边的 `data` 文件夹，在仓库根目录运行上方 Quick start 的两条命令。打开 `../results/recount/weaving_spatial_metrics.csv`，在同一行比较 `subitems`（登记记录数）与 `links`（项目—省份关系数）。复算 Moran’s I 时，按顺序运行紧接其后的两条命令，并使用同一个输出文件夹。
