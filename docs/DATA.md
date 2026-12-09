# Data guide

## Released tables

| File | Records | Meaning |
|---|---:|---|
| `experiment_county_years.csv` | 8,053 | Main-experiment county-years with names, provinces and role flags; covers 822 historical county codes. |
| `county_labels_main_experiment.csv` | 8,053 | 7,988 standardized total-wheat label records plus 65 supplementary historical records. |
| `evaluation_yields.csv` | 1,247 | Reference yields: 426 counties in 2022, 429 in 2023, and 392 in 2024. |
| `county_predictions_60d.csv` | 7,482 | Six models × 1,247 scored county-years. |
| `grid_fragments_2022_2023_60d.csv` | 23,032 | Fragment-level combined wheat predictions for the two main years. |
| `grid_fragments_2024_60d.csv` | 11,334 | Fragment-level combined and seasonal predictions for all 437 forecast counties. |
| `annual_grid_yield_2022_2024.csv` | 21,955 | 7,816 physical grids in 2022, 7,011 in 2023 and 7,128 in 2024, with geographic representative coordinates. |
| `common_grid_mean_2022_2023.csv` | 6,770 | Two-year mean over comparable physical-grid coverage used in the manuscript map. |

`county_code` is a historical six-digit administrative identifier and should be read as text. `yield_year` is the harvest year. Repeated physical grid IDs across counties can represent distinct grid–county fragments. Do not treat fragment-level and physical-grid tables as interchangeable.

Yields are in kg ha⁻¹; area fields are in hectares; production fields are in metric tons. `intersection_area_ha` is the land area of the grid–county intersection. Predicted wheat area is a different quantity. Longitude and latitude use WGS84 and describe representative positions of the predicted footprints; they are not field measurement locations.

`target_yield_kg_ha` and `target_production_t` preserve standardized statistical values. `county_area_ha_implied` retains the original label-table field name; for the 65 supplementary records it stores the admitted historical wheat area. `label_origin` identifies these sources. Missing yields are left blank, not replaced with zero.

The 2024 fragment file covers 437 predicted counties, whereas the principal county score uses 392 counties with eligible labels. Do not score the other counties as zeros or silently discard fragment records.

## Model names

`soil_head_gain`: complete SQSC-Net; `original_informer`: Informer-based reference; `transformer_full`: Transformer encoder comparison; `lstm_attention`: LSTM encoder comparison; `random_forest` and `xgboost`: direct county-level predictors.

The neural comparisons share the gridded prediction/aggregation framework. The tree comparisons use county-aggregated features and direct county-yield regression. They are whole-system comparisons, not simple encoder replacements.

## Provenance and data acquisition

- County statistics: `county_statistics_provenance.csv`, `yearbook_source_index.csv`, and `supplementary_history_sources.csv` contain recorded source titles, URLs, table/page locations and historical publication information. URLs are historical source records, not a guarantee that every external website remains online.
- Variables: `scientific_variable_dictionary.csv` and `quality_variable_dictionary.csv` describe the retained science and quality fields.
- MODIS Collection 6.1: MOD13Q1, MCD15A3H, and MOD11A2, obtained using the original providers or Google Earth Engine.
- Meteorology: ERA5-Land hourly/daily products through the Copernicus Climate Data Store.
- Static environment: SoilGrids 2.0 and Copernicus DEM GLO-30.
- Seasonal calendars and wheat types: SAGE Crop Calendar, ChinaCropArea1km V2, and CN_Wheat10 v2.

Third-party products retain their original access and reuse conditions. Obtain original products from their providers; this release does not bundle whole statistical yearbooks, published papers, basemaps or boundary products.

## Required for a complete training dataset

County-year labels alone are not model inputs. Full training also requires the original 12-period remote-sensing and meteorological arrays, masks, calendar features, fragment-to-county membership, fold definitions, historical-label admission rules, source-only scaling statistics, and auxiliary wheat-type predictions. The additional inputs for the 60-day SQSC-Net workflow are supplied in the versioned training archive described in [TRAINING.md](TRAINING.md). They include the original processed observations, masks, county membership, fold definitions, historical admission records, scalers and fixed auxiliary models. The lightweight metric-reproduction script still operates directly on the frozen prediction tables and does not require that archive.

## Separate 2024 statistics

`county_labels_main_experiment.csv` covers 2003–2023. The 392 evaluation counties in 2024 are supplied separately in `county_labels_2024_evaluation.csv`, with matching statistical source records in `county_statistics_provenance_2024.csv`. Their reference yields agree with the frozen evaluation table. The 2024 source export retains source titles, source URLs, raw units, converted values, page locations, and the recorded verification status; it does not assert that all historical external links are still live.

## Original product access records

These are the product or publication records cited in the manuscript. Follow the provider's access instructions to obtain original files.

| Product | Provider record |
|---|---|
| MOD13Q1 Collection 6.1 | https://doi.org/10.5067/MODIS/MOD13Q1.061 |
| MCD15A3H Collection 6.1 | https://doi.org/10.5067/MODIS/MCD15A3H.061 |
| MOD11A2 Collection 6.1 | https://doi.org/10.5067/MODIS/MOD11A2.061 |
| ERA5-Land hourly | https://doi.org/10.24381/cds.e2161bac |
| ERA5-Land daily statistics | https://doi.org/10.24381/cds.e9c9c792 |
| SoilGrids 2.0, product description | https://doi.org/10.5194/soil-7-217-2021 |
| Copernicus DEM GLO-30 | https://doi.org/10.5270/ESA-c5d3d65 |
| ChinaCropArea1km V2 | https://doi.org/10.57760/sciencedb.j00001.00720 |
| CN_Wheat10 Version 2 | https://doi.org/10.6084/m9.figshare.28852220.v2 |
| SAGE Crop Calendar, publication | https://doi.org/10.1111/j.1466-8238.2010.00551.x |
| CTAmap 1.30, repository | https://github.com/ruiduobao/shengshixian.com |

County statistics have record-specific source URLs in the two provenance tables and the supplementary-history source table. Some historical links may have moved; source titles and table/page references are retained for lookup.
