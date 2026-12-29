# Alanine dipeptide: reference data status

**Status 2026-12-29: an experimental reference exists**, `ala2_populations.yml`
(Grdadolnik et al. 2011, doi:10.1073/pnas.1017317108, Table 1). It covers the C7eq_beta and
alphaR populations. The DOI resolves to the paper, and the numbers were read in its full text.
It is not attached to `results/c.parquet` yet: every `ala2.*` row still has a null `reference`.

## What it can and cannot score

- It scores the **force field**. It cannot say which sampling method is right: every level
  uses ff14SB, so a converged method inherits the force field's error.
- Measured alphaR is 0.11 (infrared) or 0.09 (Raman). Other spectroscopies on the same
  molecule give 0.04 to 0.18. Unbiased MD, metadynamics and the MSM here give 0.30-0.31, so
  they agree with each other and overpopulate alphaR compared with every measurement found.
- **Trap:** the phi-only umbrella row (0.113 +- 0.087) matches the experiment only because it
  is not converged in psi. Scoring rows against this reference would rank it first. Exclude
  or flag that row before scoring, and keep convergence as a separate check.
- alphaL_C7ax has no reference: the paper resolves only three phi < 0 conformers.

## Still missing: a simulation reference

No source was found that reports ala2 basin populations for ff14SB + TIP3P at 300 K, which is
what a check of the machinery would need. So intent C "done when" 1 (match a published
surface) is not met by the experimental entry. Checked on 2026-12-29:

| source | read | why it does not serve |
|---|---|---|
| Toal et al. 2013, doi:10.1021/jp310466b, Table 5 | full text | ala2 fractions for OPLS, Amber 03 (Amber 10 in the caption) and several water models, not ff14SB; its experimental values are in `other_measurements` |
| Vymetal & Vondrasek 2013, doi:10.1021/ct300794a | title only | force-field comparison on short peptides, not open access; predates ff14SB |
| J. Phys. Chem. B 2024, doi:10.1021/acs.jpcb.4c02278 | keyword search of the full text | no ala2 + ff14SB + TIP3P passage found; not read in full |
| Zhang, Schweitzer-Stenner & Urbanc, JCTC 2020 | search summary only | ff14SB, but GAG/AAA tripeptides, not ala2 |

The search was Europe PMC plus a few web queries, not an exhaustive review.
