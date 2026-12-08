# Heart Disease data

The four CSV files are the UCI Heart Disease datasets, as curated in the Penn Machine Learning Benchmarks (PMLB)
collection (`heart_disease_cleveland`, `heart_disease_hungarian`, `heart_disease_va_long_beach`,
`heart_disease_zurich`).

| File | Site | Principal investigator |
|---|---|---|
| heart_cleveland.csv | Cleveland Clinic Foundation, USA | Robert Detrano |
| heart_budapest.csv | Hungarian Institute of Cardiology, Budapest | Andras Janosi |
| heart_long_beach.csv | V.A. Medical Center, Long Beach, USA | Robert Detrano |
| heart_switzerland.csv | University Hospitals of Zurich and Basel | William Steinbrunn, Matthias Pfisterer |

Licence: Creative Commons Attribution 4.0 (CC BY 4.0).

Sources:
- Janosi A, Steinbrunn W, Pfisterer M, Detrano R. Heart Disease [dataset]. UCI Machine Learning Repository, 1989.
  https://doi.org/10.24432/C52P4X
- Romano JD, Le TT, La Cava W, et al. PMLB v1.0: an open-source dataset collection for benchmarking machine
  learning methods. Bioinformatics 2022;38(3):878-880. https://doi.org/10.1093/bioinformatics/btab727
- Original study: Detrano R, Janosi A, Steinbrunn W, et al. International application of a new probability
  algorithm for the diagnosis of coronary artery disease. American Journal of Cardiology, 1989.

The files are unchanged from PMLB. TrustCard's loader treats fluoroscopy vessel counts above 3 and blood
pressure or cholesterol values of 0 as missing.
