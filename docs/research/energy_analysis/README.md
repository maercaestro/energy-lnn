# EB-LNN energy-landscape paper

The primary manuscript in this directory is now:

**Energy-Landscape Analysis for Inspectable Furnace Control and Monitoring Using an Energy-Based Liquid Neural Network**

Sources:

- [manuscript.tex](manuscript.tex): LaTeX entry point.
- [manuscript_references.bib](manuscript_references.bib): verified references.
- [manuscript.pdf](manuscript.pdf): compiled preview.
- [manuscript.docx](manuscript.docx): editable Word export; the LaTeX source is authoritative.

All manuscript text and tables are contained directly in `manuscript.tex`.
It uses the IEEE conference two-column `IEEEtran` class and the `IEEEtran` BibTeX
style. Acknowledgments, funding, conflict-of-interest text, archival links, and
the final IEEE journal-specific disclosures remain placeholders.

The paper combines two linked analyses:

1. Retrospective characterization of three contrastively trained EB-LNNs under fourteen sensor-disturbance conditions.
2. Energy-landscape analysis after explicit ranking of six COP-informed engineering scenarios.

The COP experiment contributes:

- 470,676 historical rows;
- 150,000 accepted analytical scenario rows;
- six scenario families with explicit engineering acceptance rules;
- PINN reachability audit over 200,000 fringe candidates;
- dual energy objective using contrastive divergence and COP margin ranking;
- 79 training epochs with epoch 59 retained;
- complete scenario-level prediction and energy evaluation.

The disturbance-analysis files and figures remain part of the primary manuscript. The COP results extend that analysis by testing whether explicit engineering supervision can place selected safety-violation families in high-energy regions.

## Generate final paper figures

From the repository root:

```bash
python scripts/research/plot_final_cop_paper.py \
  /path/to/eblnn/results/final_cop_retrain_cuda_v1
```

The result directory must contain:

- `history.npz`
- `scenario_energies.npz`

The script writes:

- `figures/fig1_final_cop_training.png`
- `figures/fig1_final_cop_training.svg`
- `figures/fig2_final_cop_energy.png`
- `figures/fig2_final_cop_energy.svg`

## Build

```bash
cd docs/research/energy_analysis
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript.tex
```

## Interpretation boundary

The unsupervised contrastive landscape is directional and incomplete, while the COP-ranked model demonstrates supervised alignment with the supplied scenario-generating distributions. Neither result establishes calibrated risk, comprehensive unseen-incident detection, future-state forecasting, or closed-loop safety.

Before journal submission, replace all author/declaration placeholders, select the journal template, obtain industrial-domain review, and archive a release containing the approved non-confidential artifacts.
