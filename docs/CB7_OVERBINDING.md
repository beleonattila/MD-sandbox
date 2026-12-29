# CB7 overbinding: is the amantadine error known behaviour?

Literature check for decision 4 in `docs/DECISIONS.md`, done 2026-12-29. No simulation was run.

**Answer.** Yes. Fixed-charge force fields in explicit water are known to overbind CB7 guests,
usually by more than we do. The buffer accounts for part of our error, at most about
2 kcal/mol. **The CB7 L3 campaign should go ahead unchanged**, scored on ranking first, with
its RMSE read as a mostly systematic offset.

All energies are standard binding free energies in kcal/mol. Error = computed − measured, so a
negative error is overbinding.

## Our number against two measurements

Our converged L3 value for amantadine (`cb7_s1_g23`; Sage 2.3.0, NAGL charges, TIP3P, 50 mM
NaCl) is −20.6 ± 0.6.

| Measured in | Measured | Our error |
|---|---|---|
| 50 mM sodium acetate, D2O, pH 4.74 (the benchmark value) [1] | −17.19 ± 0.08 | −3.4 ± 0.6 |
| essentially pure water [2] | −19.4 ± 0.1 | −1.2 ± 0.6 |

Neither row is a clean comparison. Our box has NaCl, which the pure-water measurement lacks, and
has no acetic acid, which the benchmark buffer contains. Salt weakens cationic guests, so a
salt-free run would be expected to come out more negative than −20.6, and its error against −19.4
to be larger than 1.2. The solution-matched error therefore probably lies between about 1.2 and 3.4.

The ± is the MBAR error only. The two halves of our complex leg still differ by 1.7 kT
(1.0 kcal/mol), so some of the offset could be sampling.

## What published calculations found

| Study | Force field, water | Guests | Result |
|---|---|---|---|
| Yin 2015 [3] | GAFF, AM1-BCC, TIP3P, counterions only | **amantadine** | −27.4 vs −19.4 in water: error **−8.0** |
| same | same | 11 (alcohols and ammoniums) | mean error −8.2, sd of the errors 1.8, Spearman 0.95 (our arithmetic on their Table 1) |
| HYDROPHOBE 2017 [4] | GAFF, AM1-BCC, TIP3P | 22 neutral hydrocarbons, blind | mean error −4.7, RMSE 5.6, R² 0.75 |
| same | GAFF2, RESP, OPC | same | mean error −3.9, RMSE 5.1, R² 0.84 |
| same | both | adamantane (neutral) | −24.6 and −24.9 vs −12.7: error about −12 |
| Bell 2016 [5] | AMOEBA (polarisable) | 14 SAMPL4 guests | RMSE 1.9 (OSRW) and 2.3 (BAR); mean error +0.4 for BAR (our arithmetic) |
| Hsiao 2014 [6] | two common fixed-charge fields | SAMPL4 guests | results differ by up to 11 between the fields |
| Monroe 2014 [7] | fixed charge, expanded ensemble | CB7 and octa-acid | errors "almost entirely" from force field and modelled conditions, not sampling |

What this says about the cause:

- **It is not only the cation.** Neutral adamantane and 1-adamantanol (error −9.6 in [3]) overbind as
  much as amantadine or more. The intent file calls this "the known direction for fixed-charge
  cationic CB7 guests"; the published pattern is wider than that.
- **It is not guest hydration.** In [4] hydration errors are typically under 1 kcal/mol, and the
  authors point to host–guest or host–water interactions in the cavity instead.
- **Polarisation is suggestive, not shown.** AMOEBA has no systematic overbinding in [5], but on
  different guests, in different conditions and with other parameters changed too.
- **The water model matters.** Refitting TIP3P to host–guest data (Bind3P) reduced the CB7
  hydrocarbon mean error only from −5.3 to −4.4 [8].

**Our error is smaller than the closest published one** (−1.2 against −8.0, both against the
pure-water value). Sage and NAGL differ from GAFF and AM1-BCC, and we include salt, but nothing
found here shows which of these is responsible. We found no published explicit-solvent CB7
benchmark for Sage, so our value has no direct precedent to check against.

## How much is the buffer?

- Amantadine binds **2.2** more weakly in 50 mM sodium acetate than in water (−17.19 against
  −19.4). The authors attribute this at least partly to salt, and suggest acetic acid may also
  compete for the cavity [2].
- For two SAMPL4 guests, 50 mM acetate against 100 mM sodium phosphate moved the measured value by
  2.5 and 2.8 [9], so a shift of this size is not special to amantadine.
- We model the Na⁺ but not the acetic acid. At pH 4.74 about half of the 50 mM is neutral
  acid (~25 mM). For acid competition alone to explain 2.2 kcal/mol it would need a CB7 binding
  constant near 1.6 × 10³ M⁻¹, and for all of 3.4, near 1.2 × 10⁴ M⁻¹. We found no measured value for
  CB7, so the split between salt and acid stays open.
- Computed salt effects depend on the water model: across four models the change in a CB7
  binding *enthalpy* with NaCl varied by 7 kcal/mol [10]. Our TIP3P salt correction is itself uncertain.

## Consequences for the L3 campaign

1. **Run the 14 remaining guests as configured.** Changing the force field or water model now would
   break the fixed-parameter ladder, and choosing one to fit CB7 would be tuning on the test set.
2. **Lead with ranking.** A constant offset does not change Spearman ρ. In [3] the errors scatter by
   1.8 around their mean and the ranking survives. Our power simulation (truth plus random error)
   had a method with an error sd of 2 beating the null in 99 % of trials at n = 15.
3. **Expect the offset to grow with affinity.** Computed-against-measured slopes in [4] are above
   2, so report the slope and the mean signed error next to RMSE.
4. **Do not correct the predictions.** Subtracting the amantadine offset, or 2.2 for the buffer,
   would use the reference to improve the score. The buffer shift is also guest-dependent.
5. **Watch guests that break the pattern.** An error far from the common offset is more likely a pose,
   protonation or sampling problem than this effect. Memantine (g1), the bis-trimethylammonium guest
   (g3, sits at the portal in L2) and the acid (g18, about half ionised at pH 4.74) are the likely ones.

Optional check, not needed before the campaign: amantadine without NaCl (one run, ~2.7 h,
~0.5 GB VRAM), which compares directly with −19.4 in water and with the −27.4 in [3].

## Sources

What was read is stated for each one.

1. Mobley & Gilson 2017, *Annu. Rev. Biophys.* 46:531, doi:10.1146/annurev-biophys-070816-033654.
   Full text and LaTeX source. It takes the value from Liu 2005, doi:10.1021/ja055013x (not read).
2. Moghaddam 2011, *JACS*, doi:10.1021/ja109904u (PMC3065999). Full text; guest A2, Table 2. The
   text there gives the earlier acetate value as −17.4, not −17.19. The paper shows A2 only as a drawing;
   it was identified as 1-adamantylamine from the Gilson-lab "taproom" benchmark files, which
   cite this DOI with the same ΔG (−81.17 kJ/mol).
3. Yin 2015, *J. Phys. Chem. B*, doi:10.1021/acs.jpcb.5b04262 (PMC4664157). Full text; Table 1, "Initial".
   Ref. 8 quotes the same −8.2 mean error.
4. Assaf 2017, *J. Phys. Chem. B*, doi:10.1021/acs.jpcb.7b09175 (PMC6247792). Full text; Table 1. Its
   body text quotes slightly different error statistics from the table; the table is used here.
   Adamantane is an extra guest outside the 22.
5. Bell 2016, *PCCP*, doi:10.1039/c6cp02509a (PMC5102783). Full text; Tables 1–2.
6. Hsiao & Söderhjelm 2014, *JCAMD*, doi:10.1007/s10822-014-9724-4. Abstract only.
7. Monroe & Shirts 2014, *JCAMD*, doi:10.1007/s10822-014-9716-4. Abstract only.
8. Yin 2018, *JCTC*, doi:10.1021/acs.jctc.8b00318 (PMC6039243). Full text; Table 7.
9. Muddana 2014, *JCAMD*, doi:10.1007/s10822-014-9726-2 (PMC4053532). Full text.
10. Yin 2015 (a second paper), *JCTC*, doi:10.1021/acs.jctc.5b00676 (PMC4668924). Full text.
