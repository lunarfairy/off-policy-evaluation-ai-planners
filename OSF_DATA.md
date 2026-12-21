# Input data

The analyses use six files from the public OSF repository of McKee et al. (2023), https://osf.io/8ahkg
(licence CC-BY 4.0). Download the repository archive, unzip it into a directory named `osf/` next to this code,
and check the SHA-256 checksums below before running the pipelines. The raw data are not redistributed here.

| File | Bytes | SHA-256 |
|---|---|---|
| baseline_cooperation_data.csv | 395,201 | `0f37df0b399b68c26040a87934af358e8b6baccb46f6178addbc2051c196df85` |
| baseline_graph_struct_data.csv | 2,380,989 | `96202bd110e6be780642b5a33d9ebf77ec091dd49a739575baf6d8c9640f4ab0` |
| evaluation_cooperation_data.csv | 114,628 | `25cb1d934b60e1f03c476fff674a3066d0d89fbafdcb18e701585a6bda5ca6b8` |
| evaluation_graph_struct_data.csv | 785,542 | `fd25e5f1b63714424d988d34748addf980ad971fc6f9229aec463ab95248fa07` |
| validation_cooperation_data.csv | 349,171 | `33cc6e254882246286effb7c36603f695c1cf741e5fd28992f1ff725d1a19e97` |
| validation_graph_struct_data.csv | 2,356,511 | `6add53314d27325f8f7e8a2acd53905391f413848412db63c25b6f4200386d51` |

`ope_core.load_panel('osf')` reads the `*_cooperation_data.csv` and `*_graph_struct_data.csv` files of the baseline
(static, random, cooperative clustering), evaluation (GraphNet) and validation (encouragement, neutral, maximum
connectivity) studies. The released files label 13 neutral and 12 maximum-connectivity groups (whereas McKee et al. (2023)
report the reversed counts of 12 and 13 in text); Supplementary Note 1 reports the behavioural fingerprints that confirm
these labels.
