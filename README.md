# Certifying Remaining AUC with Selective Verification

This repository accompanies Peida Li’s paper *Certifying Remaining AUC with Selective Verification*. It computes an upper confidence bound on the AUC gain available above a frozen score for rankings that use the same declared inputs. It also implements fixed and sequential verification designs and paired comparisons with additional measurements.

[Read the paper on arXiv (2612.01729)](https://arxiv.org/abs/2612.01729)

## Reproduce the results

The reported environment uses Python 3.14.3 and the pinned packages in `requirements.txt`.

```console
python -m pip install -r requirements.txt
python reproduce.py --fetch --output reproduced
```

The evaluation downloads five public NHANES 2017–2018 files from the CDC with `--fetch`. To use files you already have, pass `--source /path/to/nhanes_2017_2018`. Add `--census /path/to/census-income-kdd.zip` to regenerate the masked Census analyses. The repository includes the synthetic counts, frozen scoring definitions, and aggregate reference outputs used for replay. Obtain the survey source files from their original providers.

[Reproduction guide](REPRODUCIBILITY.md) · [CDC NHANES 2017–2018](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017) · [UCI Census-Income (KDD)](https://archive.ics.uci.edu/dataset/117/census+income+kdd)

## Code entry points

- `audit/clean_bounds.py` computes bounds for independent samples of cases and controls.
- `audit/registry.py` computes bounds for a fixed registry with stratified selective verification.
- `audit/external_realized_gain.py` freezes an independent cohort, locks its verification draw, computes the certificate from the verified labels, and checks the result after full reveal.

The [MIT license](LICENSE) applies to the original repository code and accompanying documentation. Data obtained from the CDC and UCI remain subject to their providers’ terms.
