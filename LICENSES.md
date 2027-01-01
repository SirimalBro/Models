# Licence register

Every package and pretrained checkpoint, recorded before it is used (CLAUDE.md, rule 1).

| Name | Version | Licence | Used for | Checked |
|---|---|---|---|---|
| PyYAML | 6.0.2 | MIT | reading config | 2027-01-01 |
| pytest | 8.4.2 | MIT | tests only | 2027-01-01 |
| iniconfig, pluggy | pulled in by pytest | MIT | tests only | 2027-01-01 |
| packaging | pulled in by pytest | Apache-2.0 or BSD-2-Clause | tests only | 2027-01-01 |
| Pygments | pulled in by pytest | BSD-2-Clause | tests only | 2027-01-01 |

## Approved exceptions

**numpy** (BSD-3-Clause). Its Linux wheel bundles two GCC runtime libraries: libgfortran
(GPL-3.0 with the GCC runtime exception) and libquadmath (LGPL-2.1 or later). The repository
owner approved it on 2027-01-01, for use unmodified. See `licence_policy.yaml`.

Nothing in the repository uses numpy yet. Add it to the table above, with its version, when
something does. If we ever ship the wheel to others, such as inside a container image, check
what notices and source offers those two licences ask for.
