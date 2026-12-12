# Reference log

How to manage references for this thesis:

1. **One master file:** `references.bib`. Import it into **Zotero** (free). Install the Zotero Word plugin and pick the style
   *London Metropolitan University – Cite Them Right (Harvard)*. The CSL file is already in `Thesis/london-metropolitan-university-harvard`.
2. **Never type a citation by hand** in Word. Insert it from Zotero so the in-text citation and the reference list cannot disagree.
3. **Verify every entry against the publisher's page**, not Google Scholar or memory, then update the status column below.
4. **Keep the PDF** of every cited source in `Thesis/papers/`, named `Author_Year_ShortTitle.pdf`.
5. **For every claim you cite, note the page or section** it comes from in the "Used for" column. Examiners do spot-check this.

Checked on 2026-12-12 against official pages (arXiv, MDPI, JMLR, DeepLearning.AI).
Nature, Springer and ScienceDirect blocked automated access, so check those three by hand.

| # | Key | Status | Problem found / action | Used for |
|---|---|---|---|---|
| 1 | ng2021datacentric | ✅ verified (The Batch #84, 24 Mar 2021) | Talk, not a paper. Cite as a video or event. | Data-centric framing (Ch. 1, 2) |
| 2 | majeed2024datacentric | ⚠️ TO VERIFY | Your reference doc lists "Majeed & Hwang" but the in-text citation is "(Bhatt et al., 2024)". One of them is wrong. Check the Nature page. | Data-centric empirical support |
| 3 | hamid2023twin | ✅ verified | DOI 10.3390/app13052753 | Complementary-views argument |
| 4 | mohammed2025dataquality | ✅ verified, **must fix** | First author is **Mohammed**, not Budach. Published version: *Information Systems* 132 (2025) 102549. The title ends "...on Tabular Data". Replace "Budach et al. (2022)" everywhere with "Mohammed et al. (2025)". | Closest methodological precedent |
| 5 | li2021cleanml | ✅ verified (ICDE 2021) | Add the IEEE DOI and page range | Organic vs synthetic defects |
| 6 | brigato2021closelook | ✅ verified (ICPR 2020) | The reference doc says 2021 but the in-text citation says 2020. Choose one year and use it throughout. | Complexity vs small data |
| 7 | sajith2025quality | ✅ verified, **must fix** | Published 2025 (CCIS 2665, pp. 75–87). The proposal says 2024. | Quality vs quantity analogy |
| 8 | (TweetNLP, Camacho-Collados 2023) | ❌ remove | Never cited in your text, and its in-text label copies Sajith. Delete it. | — |
| 9 | eberlein2024complexity | ⚠️ TO VERIFY | Confirm the authors on the Springer page | Data complexity varies by model |
| 10 | colavito2024issue | ⚠️ TO VERIFY | The journal is probably *Journal of Systems and Software* (ISSN 0164-1212 in the PII), not IST. The year is given as both 2023 and 2024. | Quality gains are model-dependent |
| 11 | demsar2006statistical | ✅ verified (JMLR 7:1–30) | — | Friedman/Nemenyi framework |
| 12 | pedregosa2011sklearn, chen2016xgboost | standard | Add these to Methodology: you must cite the software you used | Tools |
| 13 | UCI datasets ×6 | TO ADD | Copy each dataset's "Cite" box from its UCI page (URLs are in references.bib) | Datasets |

## Still-missing literature (gaps an examiner will notice)

Search for these, read them, then add them to `references.bib`:

- **Label noise:** Frénay & Verleysen (2014), *Classification in the presence of label noise: a survey*, IEEE TNNLS.
- **Class imbalance:** He & Garcia (2009), *Learning from imbalanced data*, IEEE TKDE.
- **Tabular models:** Grinsztajn, Oyallon & Varoquaux (2022), *Why do tree-based models still outperform deep learning on tabular data?*, NeurIPS. This directly supports your RQ1/RQ2 framing.
- **MCC vs F1:** Chicco & Jurman (2020), BMC Genomics. Justifies your metric choice.
- **Effect size for Friedman:** a source for Kendall's W (e.g. Tomczak & Tomczak, 2014). See DECISION_LOG D-06.

Check every one of these on the publisher's page before citing. Don't cite them from this list alone.


---

## Update 2026-12-12: verification through Crossref and DataCite

Each DOI was looked up in the public Crossref API (DataCite for the UCI datasets), and the details in `07_references.md` and `references.bib` were corrected to match the records.

| Status | References |
|---|---|
| ✅ Verified, details corrected | Eberlein et al. (**2025**, not 2024; 30(1), 16). Colavito, Lanubile, Novielli and Quaranta (2024), *J. Systems and Software* 210, 111838. Brigato and Iocchi, ICPR pp. 2490–2497. Frénay and Verleysen (2014). He and Garcia (2009). Chen and Guestrin (2016). |
| ✅ Verified, new (literature review expansion) | Geman et al. (1992); Hastie et al. (2009); Zhang et al. (2021); Zhu and Wu (2004); Nettleton et al. (2010); Whang et al. (2023); Sambasivan et al. (2021); Shwartz-Ziv and Armon (2022); Japkowicz and Stephen (2002); Dietterich (2000); Breiman (2001); Chawla et al. (2002); Northcutt et al. (2021); Friedman (1937); Kendall and Babington Smith (1939, the source for Kendall's W) |
| ✅ Verified datasets (DataCite) | Spambase, Wine Quality, Mushroom, Adult, MAGIC Gamma. The DataCite creator fields were garbled, so the full creator lists for Spambase and Wine use *et al.*; check them on the UCI pages. |
| ⚠️ Still TO VERIFY | Majeed and Hwang (2024) vs "Bhatt et al." (the lookup was not completed). Pima (Smith et al., 1988): no UCI DOI, and the source of `diabetes.csv` needs stating. Grinsztajn et al. (2022): no DOI. Li et al. (2021) CleanML: pages and DOI. Ng (2021): accessed date. |
| ❌ Removed | TweetNLP (never cited) |

### Update 2026-12-12 — literature review extension (§2.2.4, §2.3.5)
| Key | Verified via | Note |
|---|---|---|
| raudys1991small | Crossref 10.1109/34.75512 | ✅ |
| perlich2003tree | JMLR page v4/perlich03a | ✅ (Crossref DOI 10.1162/153244304322972694 is deleted, so no DOI is cited) |
| figueroa2012samplesize | Crossref 10.1186/1472-6947-12-8 | ✅ article number 8 |
| varoquaux2018cv | Crossref | ✅ |
| dietterich1998tests | Crossref | ✅ |
| olejnik2003generalized | Crossref | ✅ |
| lakens2013effect | Crossref | ✅ article 863 |
| sokolova2009measures | Crossref | ✅ |
