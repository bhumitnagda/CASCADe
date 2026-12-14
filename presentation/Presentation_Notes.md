# CASCADe presentation – notes (Group 28)

Files: `CASCADe_Presentation.pptx` (editable, 11 slides) · `CASCADe_Presentation.pdf` (export).
Built from `28-Presentation.pdf` as the design reference: same white background, red/bright-red left strips, red bottom bar, Somaiya Vidyavihar / KJSIT / Somaiya Trust logos (cropped from your PDF, not redrawn), navy Times New Roman headings with shadow, blue-header grey tables, caption style ("Figure n – …").
All diagrams are native PowerPoint shapes (no pictures), so they can be edited.

## 1. Slide-by-slide changes

| # | Slide | What changed |
|---|---|---|
| 1 | Title | Layout/branding/team/guide unchanged. Title set to the registered title. Added one small line naming the system (CASCADe – Confidence-Adaptive Soft-Constraint Algorithmic Decoding for Polyphonic Music). |
| 2 | Problem Statement | Old 8–10-voice / combinatorial-explosion text replaced by the SATB style-vs-constraints problem (rules vs flexibility, neural models without guarantees, fixed penalties ignoring confidence, need for a balancing decoder). One paragraph, same format. |
| 3 | Objectives | Six bullets: causal Transformer, hard + soft rules, five policies in one pipeline, uncertainty-adaptive penalties, evaluation (NLL, violations, uncertainty measures), dashboard. Same ❑ bullet layout. |
| 4 | Literature Review (1/2) | Same blue-header table. Section A: direct SATB/chorale work – CHORAL, DeepBach, Coconet, Diatony. |
| 5 | Literature Review (2/2) | Section B: general symbolic generation 2023–2025 and uncertainty-aware decoding – Zhang, Wang et al., MMT-BERT, MIDI-GPT, Daheim et al. Ends with the research-gap statement (worded as requested; no "first/never done" claim). |
| 6 | Architecture Diagram | New layered, colour-grouped diagram: Musician → React/Vite UI → FastAPI → score & data → harmony generation (SATBTransformer, Top-K, uncertainty, hard invariants, rule evaluator, soft rules, beam decoder) → output & inspection → back to the dashboard. |
| 7 | UML (class / component) | Replaced by FastAPI service, SATBTransformer, candidate generation, uncertainty estimation, beam-search decoder (StepInput, BeamNode), rule evaluator (EvalResult), state rules, transition rules. |
| 8 | UML (use case) | Actor + system boundary with the 8 requested use cases; `«include»` (Generate→Select policy, Compare→Generate) and `«extend»` (inspect / play / ask → Generate). |
| 9 | UML (sequence) | 7 lifelines, your 11 steps, `loop` fragment for hard filter / soft penalties, return messages, and a note on teacher-forced vs continuation mode. |
| 10 | References | 12 IEEE references (see §2). |
| 11 | Thank You | Unchanged design. (Fixed the bottom bar to run under the bright strip like the original.) |

Removed everywhere: FPT, tangling parameter k, voice displacement, 8–10 voices, exponential-pruning claims, Input Handler / Constraint Formalizer / Parameterized Algorithm / Validator / Output Generator modules, the old UML diagrams, the old references.

## 2. References added (verified online; IEEE style)

[1] K. Ebcioğlu, "An expert system for harmonizing four-part chorales," *Comput. Music J.*, vol. 12, no. 3, pp. 43–51, 1988, doi: 10.2307/3680335. (citation from your paper; title/volume/pages confirmed via an MIT course reading list; CMJ full text not accessed)
[2] G. Hadjeres, F. Pachet, F. Nielsen, "DeepBach…," *Proc. 34th ICML*, PMLR 70, 2017, pp. 1362–1371. (PMLR record)
[3] C.-Z. A. Huang, T. Cooijmans, A. Roberts, A. Courville, D. Eck, "Counterpoint by convolution," *Proc. 18th ISMIR*, Suzhou, 2017, pp. 211–218. (ISMIR/Zenodo record)
[4] D. Sprockeels, P. Van Roy, "Expressing musical ideas with constraint programming using a model of tonal harmony," *Proc. 33rd IJCAI*, Jeju, 2024, pp. 7753–7761, doi: 10.24963/ijcai.2024/858. (ijcai.org)
[5] N. Zhang, "Learning adversarial transformer for symbolic music generation," *IEEE TNNLS*, vol. 34, no. 4, pp. 1754–1763, Apr. 2023, doi: 10.1109/TNNLS.2020.2990746. (IEEE record; online 2020, issue April 2023)
[6] Z. Wang, L. Min, G. Xia, "Whole-song hierarchical generation of symbolic music using cascaded diffusion models," *ICLR*, 2024. (ICLR/arXiv 2405.09901)
[7] J. Zhu, K. Sakurai, R. Togo, T. Ogawa, M. Haseyama, "MMT-BERT…," *Proc. 25th ISMIR*, San Francisco, 2024. (ISMIR program / arXiv 2409.00919)
[8] P. Pasquier et al. (J. Ens, N. Fradet, P. Triana, D. Rizzotti, J.-B. Rolland, M. Safi), "MIDI-GPT…," *Proc. AAAI*, vol. 39, no. 2, pp. 1474–1482, 2025, doi: 10.1609/aaai.v39i2.32138. (AAAI OJS / DBLP)
[9] N. Daheim, C. Meister, T. Möllenhoff, I. Gurevych, "Uncertainty-aware decoding with minimum Bayes risk," *ICLR*, 2025. (ICLR proceedings / arXiv 2503.05318)
[10]–[12] Vaswani et al. (NeurIPS 2017), Gal & Ghahramani (ICML 2016), Cuthbert & Ariza (ISMIR 2010): taken from the reference list of your final paper.

Verified but **not placed** on slides (spare): Variation Transformer – C. Gao, F. Reuben, T. Collins, ISMIR 2024; Nested Music Transformer – J. Ryu, H.-W. Dong, J. Jung, D. Jeong, ISMIR 2024 (arXiv 2408.01180); BandCondiNet – J. Luo, X. Yang, D. Herremans, *Expert Syst. Appl.*, 2025 (art. 130059; volume/date conflict between sources); Uncertainty-aware contrastive decoding – H. Lee et al., Findings of ACL 2025, pp. 26376–26391.

Please double-check on the publisher pages: (a) [5] was confirmed for first author "Ning Zhang" only – I cited it as sole-author; (b) no page numbers were available for [6] and [7], so none are given.

## 3. Technical consistency checklist

| Item | Source of truth | In deck |
|---|---|---|
| Registered title | your brief | Slide 1 ("Multi-voice") |
| Team, roll nos., guide, group 28 | old slide 1 / brief | Slide 1 |
| Two-layer causal SATBTransformer, 497,480 params | paper §IV-A | Slides 6, 7 |
| 200 / 25 / 50 train/val/test chorales | paper §III-A | Slide 6 (data node) |
| K = 48 (M = 4 per voice), B = 16 | paper §III-B, §IV-D | Slides 6, 7, 9 |
| Five policies (Always-Relaxed, Strict, Fixed Soft, Scheduled, Adaptive) | paper Table II | Slides 3, 6 |
| U_t = entropy + top-2 margin + attention entropy (0.5/0.3/0.2) | paper Eq. 4 | Slides 6, 7 |
| τ = 0.6455, ρ = 0.12 | paper §V-A | Slides 6, 7, 9 |
| Hard: voice range, voice crossing | paper Table I | Slides 3, 6, 7 |
| Soft: parallel 5ths/8ves, exposed 5ths/8ves, leap limit, upper spacing (weights 10/10/6/5/4) | paper Table I | Slides 3, 7 |
| chord_membership / dissonance_resolution optional & inactive | paper §VI / blackbook Table 4.1 | Slide 7 marks them "optional" |
| 6.62 % soft-exception rate (100 chorales) | paper Table III | Slide 2 |
| FastAPI backend, React + Vite frontend, Tone.js audio | blackbook Table 5.1 | Slide 6 |
| Module/function names | checked against `backend/` and `frontend/src/` | Slides 6, 7 |
| Use-case set and message order | blackbook Figs. 4.5 / 4.7 + your list | Slides 8, 9 |
| No result tables/NLL values added | — | none on slides |

Judgement calls to be aware of
- `general_rules.py` is **not** in the generation pipeline in the code (only the upload audit/repair path uses it), so it is left out of the architecture; `evaluator.py` is shown.
- The upload / audit-repair / Harmony Coach studio features exist in the code but not in the paper or blackbook, so they are not in the use-case diagram. "Score adapter" and "Score notation" appear as data-layer nodes only (supported by the code).
- Diagram text is 7.5–9.5 pt (architecture and UML need it); everything else is ≥ 11 pt.
- Rendered/checked with LibreOffice (Liberation fonts stand in for Times New Roman / Arial, metric-compatible). Please open the .pptx once in PowerPoint to confirm.
