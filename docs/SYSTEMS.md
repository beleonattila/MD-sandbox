# Systems

Chosen for overlap: a system that serves several branches is worth more than a
system that serves one, because the preparation is reused and the comparison
across branches is controlled.

| System | A | B | C | D | E | Size | Why |
|---|:-:|:-:|:-:|:-:|:-:|---|---|
| TEM-1 β-lactamase | ✓ | ✓ | ✓ | ✓ | — | ~260 res | Serves all four. Inhibitor binding, Ω-loop distal variants, acylation chemistry, a very large published mutational record |
| T4 lysozyme L99A | ✓ | ✓ | ✓ | — | — | 164 res | The ABFE benchmark. The engineered cavity also breathes, giving a B/C system for free |
| Adenylate kinase | — | ✓ | ✓ | ~ | — | 214 res | The domain-motion reference. Its rate-limiting step *is* the conformational change — the cleanest demonstration that an enzymatic property need not be chemistry |
| Alanine dipeptide | — | — | ✓ | — | — | 22 atoms | Correctness check. If the Ramachandran FES is wrong, everything above it is wrong |
| CB7 host–guest | ✓ | — | — | — | — | ~3k atoms | ABFE that finishes in hours, so the alchemy machinery can be debugged before it costs days |
| FreeSolv subset | — | — | — | — | ✓ | 16 molecules, 4–16 heavy atoms | Hydration free energy, the one observable force fields are fitted to directly. Small enough that sampling is not the excuse, so it isolates force-field error for every other branch |

## Structures

Verify every PDB ID against the PDB before use — the ones marked VERIFY are from
memory and must be checked:

- **TEM-1**: 1BTL (apo, 1.8 Å).
- **Adenylate kinase**: 4AKE (open, apo), 1AKE (closed, with Ap5A).
- **T4 lysozyme L99A**: 181L (with benzene). Apo L99A — VERIFY.
- **Ketosteroid isomerase** (branch D): 5KP4, *P. putida* KSI (pKSI) bound to
  19-nortestosterone, 1.71 A (verified 2026-12-29 against the RCSB entry;
  doi:10.1021/jacs.6b06843). This is the complex the vibrational Stark measurements probe.
  1OH0 (pKSI + equilenin, 1.1 A) is committed as well but not used. The ligand is in
  chain B only, and the active site has Tyr16, Asp103, Asp40 and Tyr57 as expected.
- **Chorismate mutase** (branch D): 2CHT confirmed (verified 2026-12-29), *B. subtilis*
  monofunctional CM with a transition-state analogue, 2.2 A, doi:10.1073/pnas.90.18.8600 —
  four trimers in the asymmetric unit, TSA in all twelve sites. 1DBF is the same enzyme at
  1.30 A as a single trimer with no ligand. **The active site is interfacial** (confirmed
  from the coordinates: every TSA site is lined by two chains), so a monomer is not a
  usable model and the repo's single-chain preparation cannot build this system yet.
- **Alanine dipeptide**: built, not downloaded.
- **CB7**: from the SAMPL challenge inputs, not the PDB.

## Preparation

Preparation is a method choice and must be recorded, not buried. Every system's
`prep.yml` states protonation assignment and pH, the protonation tool and version,
which crystallographic waters were kept, box padding and ion concentration, and any
missing loop that was modelled and how.

Two that bite in this set specifically:

- **TEM-1 E166 and the Ω-loop** — protonation of the catalytic glutamate changes the
  mechanism you are simulating. Choose explicitly and document the choice.
- **T4L L99A cavity waters** — whether the engineered cavity is treated as dry or
  hydrated changes binding free energies materially. State it; consider running both.

## Scope limit on TEM-1

TEM-1 stays in the repo, and its scope is **reproduction of published variant
effects and inhibitor binding**. The repo does not build forward prediction or
ranking of novel resistance mutations against clinical inhibitors. The scientific
value here is method validation against a well-characterised system, and that value
is entirely retrospective. Intent files and configs should reflect that in their
wording, because the wording is what a reader — human or model — goes on.
