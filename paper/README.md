# Final paper (LaTeX, IEEE conference format)

- `main.tex`: the paper. Every section has notes (lines starting with `%`) saying how much
  space it gets and what goes in it. Red `[TODO: ...]` text marks what is still unwritten.
- `references.bib`: references from our proposals, plus DAgger and HG-DAgger. Cite with
  `\cite{key}`, for example `\cite{zhang2018agil}`.
- `figures/`: put figure images here, then swap each grey `\figbox{...}` for
  `\includegraphics[width=\columnwidth]{figures/name.png}`.

## Putting it on Overleaf

1. Overleaf → **New Project** → **Upload Project** → choose `paper_overleaf.zip`
   (in the repo's top folder).
2. Click **Recompile**. The IEEE class (`IEEEtran`) is built into Overleaf.
3. **Share** → add Muktaka and Adrian as editors so everyone writes in one place.

Rules from the instructor: 8 pages max; sections abstract, introduction, related work,
methods, results, discussion, conclusion; results must include a benchmark; no font smaller
than 10pt, single spacing.
