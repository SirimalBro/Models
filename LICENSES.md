# Licence register

Every package and pretrained checkpoint, recorded before it is used (CLAUDE.md, rule 1).

| Name | Version | Licence | Used for | Checked |
|---|---|---|---|---|
| PyYAML | 6.0.2 | MIT | reading config | 2027-01-01 |
| pytest | 8.4.2 | MIT | tests only | 2027-01-01 |
| iniconfig, pluggy | pulled in by pytest | MIT | tests only | 2027-01-01 |
| packaging | pulled in by pytest | Apache-2.0 or BSD-2-Clause | tests only | 2027-01-01 |
| Pygments | pulled in by pytest | BSD-2-Clause | tests only | 2027-01-01 |

## Needs a decision

numpy is BSD-3-Clause, but its Linux wheel bundles GCC runtime libraries: libgfortran
(GPL-3.0 with the GCC runtime exception) and libquadmath (LGPL-2.1). The policy allows
these only as a named exception added by a person. The evaluation harness does not use
numpy. Training, export and the inference service will need it.
