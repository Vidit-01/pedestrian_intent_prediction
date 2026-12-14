# Journal venues (rolling submission) for a VLM pedestrian-intention audit paper (PIE/JAAD)

Research date: 12 Dec 2026. About 16 tool calls. Elsevier (sciencedirect.com) pages returned HTTP 403, so the Elsevier metrics below come from third-party aggregators that disagree with each other. Treat all IF/CiteScore numbers as approximate until checked in JCR or Scopus.

## Q1. IEEE ITS-society journals (T-ITS, T-IV, OJ-ITS): fit, limits, fees, extension policy, past PIE/JAAD papers

### Takeaway
T-ITS is where the most PIE/JAAD crossing-intention journal papers have appeared (8 of 61 OpenAlex hits since 2019, the most of any journal). It allows 10 pages plus up to 6 overlength pages at $175 each, and publishing non-OA costs nothing. It accepts extended conference papers if overlap stays under 30–40%. T-IV has the same page and fee structure. Neither ITSS journal had an open special issue on VLMs or pedestrians that I could find.

### Cited Findings
- T-ITS scope: "fundamental and applied research on all scientific and technical aspects of modern transportation systems". Papers need "a clear application to transportation systems", and single-vehicle papers qualify only if they connect with other vehicles or infrastructure. — [T-ITS page, IEEE ITSS](https://ieee-itss.org/pub/t-its/)
- T-ITS suggested lengths: Regular 10 pp, Short 6, Practitioner 6, Survey 18. Authors may go "no more than 6 additional pages" over, at "$175.00 (US dollars) for each extra page", charged after acceptance. — [T-ITS page](https://ieee-itss.org/pub/t-its/)
- T-ITS limits review to "a maximum of 3 rounds of reviews", with at least two reviewers. The page publishes no time-to-decision statistic. — [T-ITS page](https://ieee-itss.org/pub/t-its/)
- T-ITS is hybrid. The OA fee is $2,495, rising to $2,995 for papers submitted in 2027. Non-OA publication is free apart from overlength pages. — [T-ITS page](https://ieee-itss.org/pub/t-its/)
- T-ITS conference-extension policy: allowed, but "cannot be identical or have more than 40% overlap". Under 30% overlap passes automatically, 30–40% is checked by hand, and over 40% is automatically rejected. The journal version needs "substantively novel aspects" (new experiments, analysis or theory). — [T-ITS page](https://ieee-itss.org/pub/t-its/)
- T-ITS special-issues page: the "Current and Upcoming Special Issues" section had no entries when fetched. Proposals are reviewed once a year, in September. — [T-ITS special issues](https://ieee-itss.org/pub/t-its/special-issues/)
- T-IV: Regular 10 pp, Short 6, Practitioner 6, Survey 18, with up to 6 extra pages at $175/page. Review is single-blind with at least 2 reviewers. Hybrid, OA fee $2,045. The page states no review time and no preprint or extension policy. — [T-IV author info](https://ieee-itss.org/pub/t-iv/author/)
- No T-IV special issue on large models or VLMs with a 2026–27 deadline turned up. The ones found were closed (e.g. digital twins / parallel intelligence, deadline 1 Oct 2022). — [T-IV CFP PDF (old)](https://iot-in-its.github.io/TIV_DTPI_CFP_final.pdf); [T-IV page](https://ieee-itss.org/pub/t-iv/)
- OJ-ITS (fully OA) charges an APC of $2,195 and targets "a publication time frame of 10 weeks" for most accepted papers. — [T-ITS page (lists OJ-ITS)](https://ieee-itss.org/pub/t-its/); search snippet from [ieee-itss.org](https://ieee-itss.org/?p=213)
- OpenAlex count of works since 2019 matching "pedestrian crossing intention prediction JAAD PIE" (61 total), by venue: T-ITS 8, arXiv 5, LNCS 3, Communications in Transportation Research 2, IEEE IV Symposium 2, **T-IV 2**, IJCAI 2, ITSC 2. Pattern Recognition, IEEE Signal Processing Letters, Expert Systems with Applications, Machine Vision and Applications, IEEE Sensors J, IEEE IoT J, T-ASE, IEEE Access, ICRA and IET ITS have 1 each. — [OpenAlex query](https://api.openalex.org/?oql=get%20the%20count%20of%20works%20since%202019%20about%20(pedestrian%20crossing%20intention%20prediction%20JAAD%20PIE)%20by%20source)
- Unofficial blogs give conflicting T-ITS page limits (8 vs 10 pp). The official ITSS page says 10. — [Manusights guide](https://manusights.com/blog/ieee-transactions-on-intelligent-transportation-systems-submission-guide)

### Inferences
- T-ITS is the closest topical fit and has the most PIE/JAAD precedent. Its reviewers will know the PIE/JAAD benchmark culture, which helps a "the benchmark has a shortcut" claim land with the right audience. The risk is that some reviewers will be the authors of the shortcut-exploiting methods.
- 10 + 6 pages (16 total) is enough room for a cue pipeline, probes, soft-cue repair, benchmark audit and transfer. Each page past 10 costs $175 (up to $1,050 for 6 pages).
- An extension of a January 2027 conference paper could go to T-ITS later if overlap stays under 30% and the new parts add real content, such as more models or the full JAAD transfer.
- OJ-ITS is a fast OA option at about $2.2k.

### Gaps
- No official T-ITS or T-IV time to first decision or impact factor. ieee-itss.org does not publish them, and I did not check JCR. Typical figures need to come from the IEEE Author Center "journal metrics" or JCR.
- T-ITS and T-IV preprint policy is not stated on the ITSS pages. IEEE's general policy allows arXiv preprints (not verified in this session).
- The T-IV special-issues listing could not be fetched.

## Q2. RA-L (with ICRA/IROS presentation option)

### Takeaway
RA-L is a 6+2 page letter journal. It promises a first decision within 3 months and publication or rejection within 6 months, and review is double-anonymous. Submission is open all year. To present at IROS 2027, RAS lists a window of 1 Aug 2026 – 30 Apr 2027, so a submission between now and the end of April 2027 can still target IROS 2027. Eight pages is tight for this paper's five contributions, and RA-L discourages evolved conference papers.

### Cited Findings
- Six pages in two-column IEEE format, plus up to 2 extra pages (maximum 8) at $175 per page. Figures, tables and appendices count toward the limit, and multimedia cannot be used to add text or figures. — [RA-L info for authors](https://www.ieee-ras.org/publications/ra-l/ra-l-information-for-authors/)
- Timeline: first decision within three months (Accept / Reject / Revise and Resubmit). Revisions are due within 30 days with no extensions. Final decision within five months. Papers are published within six months of submission or rejected. — [RA-L info for authors](https://www.ieee-ras.org/publications/ra-l/ra-l-information-for-authors/)
- Double-anonymous review: no author information in the initial submission. — [RA-L info for authors](https://www.ieee-ras.org/publications/ra-l/ra-l-information-for-authors/)
- Hybrid OA. APC is US$2,645 for 2025 submissions and US$2,800 for 2026, with 5% off for IEEE members or 20% for society members. Authors commit to OA only after acceptance. — [RA-L info for authors](https://www.ieee-ras.org/publications/ra-l/ra-l-information-for-authors/)
- Conference papers: RA-L will not consider papers under review at a conference. It may take papers already published in IEEE proceedings under the "evolutionary paradigm", but says this is difficult for Letters and that Transactions are the more natural venue. — [RA-L info for authors](https://www.ieee-ras.org/publications/ra-l/ra-l-information-for-authors/)
- arXiv: the page points to the IEEE Author Center policy on posting to arXiv.org and gives no specifics. — [RA-L info for authors](https://www.ieee-ras.org/publications/ra-l/ra-l-information-for-authors/)
- RA-L submissions are open all year. RAS lists the IROS 2027 window for RA-L papers as **1 Aug 2026 – 30 Apr 2027**, and the regular IROS 2027 paper deadline as **1 Mar 2027**. — search summary of [IEEE RAS deadlines](https://www.ieee-ras.org/events/category/important-dates/deadlines/) and [RA-L page](https://www.ieee-ras.org/publications/ra-l) (seen only as search snippets, not fetched; verify)

### Inferences
- Choosing the IROS option at submission (by about 30 Apr 2027) gives a journal paper plus an IROS 2027 talk. With a 3-month first decision, a February 2027 submission would get a decision around May 2027.
- RA-L's robotics audience is a weaker match for an evaluation/benchmark-audit paper than T-ITS, and the 8-page cap would force the paper to cut contributions.

### Gaps
- The exact ICRA 2028 RA-L window and the IROS 2027 window on the IROS 2027 site itself were not verified.

## Q3. ML journals: TMLR, DMLR, Machine Learning journal

### Takeaway
TMLR is free, has no page limit, aims for a decision about 9 weeks after submission (longer if the main body is over 12 pages), and accepts papers on correctness and audience interest rather than novelty. That suits an audit paper. A J2C certification can lead to a NeurIPS/ICLR/ICML presentation. TMLR does **not** accept expanded versions of archival conference papers, so it is a replacement for a January conference submission, not an add-on. DMLR (data-centric, benchmarks) fits the benchmark-audit part and targets about a month of review for papers under 25 pages.

### Cited Findings
- TMLR acceptance criteria: "Are the claims made in the submission supported by accurate, convincing and clear evidence?" and "Would at least some individuals in TMLR's audience be interested in knowing the findings of this paper?" — [TMLR editorial policies](https://jmlr.org/tmlr/editorial-policies.html)
- TMLR certifications: Outstanding, Featured, Reproducibility, Survey, J2C and Expert. J2C, Outstanding or Featured certification opens the NeurIPS/ICLR/ICML Journal-to-Conference Track. — [TMLR editorial policies](https://jmlr.org/tmlr/editorial-policies.html)
- TMLR "does not accept expanded versions of conference papers" and forbids reusing content from work published, accepted or submitted in parallel to an archival venue. Non-archival workshops and arXiv/bioRxiv preprints are fine. — [TMLR editorial policies](https://jmlr.org/tmlr/editorial-policies.html)
- TMLR charges no fees. — [TMLR editorial policies](https://jmlr.org/tmlr/editorial-policies.html)
- TMLR process: action editor assigned within about 1 week, at least 3 reviewers, and a final decision targeted about 9 weeks after submission (no guarantee). Papers whose main body exceeds 12 pages get longer timescales. Review is double-blind and the template is mandatory. — [TMLR FAQ](https://jmlr.org/tmlr/faq.html); [TMLR author guide](https://jmlr.org/tmlr/author-guide.html)
- DMLR is a JMLR-family journal on the data side of ML, covering datasets, benchmarks and benchmarking methods. Submissions should "primarily emphasize the data-related aspects"; dual-focus papers qualify if the data contribution gives broadly applicable insight. Review is single-blind and open, with 3 reviewers and an expected review period of about one month for papers under 25 pages. A Special Conference Track gives expedited review to papers rejected at major ML conferences. — [DMLR submissions](https://data.mlr.press/submissions); [DMLR acceptance criteria](https://data.mlr.press/acceptance-criteria); [DMLR special track](https://data.mlr.press/special-track.html)

### Inferences
- TMLR is the strongest ML-side journal option if the authors want an archival venue without the conference lottery. The paper's claims (a box-only AUC of 0.935 that falls to 0.571, probing, perception as the bottleneck) are exactly the evidence-based kind TMLR reviews for. A J2C certification could give conference visibility later.
- DMLR suits a paper framed around the PIE window-sampling shortcut and phase-matched evaluation protocol. Its Special Conference Track is a fallback if a January 2027 conference submission (e.g. ICML or NeurIPS D&B) is rejected.

### Gaps
- No metrics (h5-index) were gathered for TMLR or DMLR. Neither has a JCR impact factor, as far as I know (not verified).
- Machine Learning (Springer) journal: no data gathered on scope, timing or policies. I ran out of tool budget.

## Q4. Elsevier and Springer CV/PR and transportation journals (Pattern Recognition, PRL, CVIU, IJCV, T-PAMI, TR-C, AAP)

### Takeaway
Elsevier pages blocked automated fetching, and the aggregator metrics conflict. Rough figures: PRL IF about 3.5–3.8 with about 7–8 months to acceptance; TR-C IF somewhere between 5.8 and 9 (CiteScore about 15) with about 8–12 months review; AAP IF about 6.2 (CiteScore about 8.9) with an indicative APC of about $4,150 OA (hybrid, so non-OA is free). Pattern Recognition has one PIE/JAAD paper in the OpenAlex sample. TR-C and AAP have none. For T-PAMI, IJCV and CVIU I gathered no metrics or timing.

### Cited Findings
- PRL impact factor: aggregators report 3.5 (2025), 3.83 (2025) or 4.54 (Scopus-based 2024). Peer review averages about 7.2 months, or about 8 months to accept. CiteScore is listed as 8.6 or 9.5 depending on source. — [bioxbio](https://www.bioxbio.com/journal/PATTERN-RECOGN-LETT); [scijournal](https://www.scijournal.org/impact-factor-of-PATTERN-RECOGN-LETT.shtml); [LetPub](https://www.letpub.com/journal-selector/journal/6516); [researcher.life](https://researcher.life/journal/pattern-recognition-letters/1363)
- TR-C: CiteScore 14.7–15.9. IF reports vary (5.775, 7.9, 9.0–9.1 for 2022 JCR). Peer review about 12 months (LetPub), or about 8 months to accept (researcher.life). Hybrid. — [LetPub](https://www.letpub.com/journal-selector/journal/7903); [researcher.life](https://researcher.life/amp/journal/transportation-research-part-c-emerging-technologies/5645); [exaly](https://exaly.com/journal/16943/transportation-research-part-c-emerging-technologies/impact-factor); [scijournal](https://www.scijournal.org/transport-res-c-emer)
- AAP: IF 6.2 for 2025 (5-year 6.9, Q1) per journalmetrics.org, but 8.31 per scijournal. CiteScore 8.9. Hybrid, with an indicative APC of $4,150 (via OpenAlex). — [journalmetrics](https://www.journalmetrics.org/journal/accident-analysis-and-prevention-3); [scijournal](https://www.scijournal.org/accident-analysis-and-prevention); [researcher.life](https://researcher.life/journal/accident-analysis-and-prevention/10460)
- Pattern Recognition has 1 PIE/JAAD crossing-intention paper in the OpenAlex sample. TR-C, AAP, CVIU, IJCV and T-PAMI have none. — [OpenAlex query](https://api.openalex.org/?oql=get%20the%20count%20of%20works%20since%202019%20about%20(pedestrian%20crossing%20intention%20prediction%20JAAD%20PIE)%20by%20source)

### Inferences
- TR-C and AAP readers care about transport and safety outcomes. A VLM-probing paper would need to be reframed around safety implications, such as overestimated readiness of perception for crossing prediction, to fit there. PIE/JAAD papers have not appeared in either.
- Pattern Recognition and PRL are plausible CV homes. PRL's short-letter format (traditionally about 7 pp; not verified) is too tight for this paper.
- T-PAMI and IJCV are high-prestige but slow (from general knowledge, not verified here). An application-specific audit has a lower chance there unless it is framed as a general lesson about VLM evaluation and benchmark shortcuts.

### Gaps
- No verified official IF, CiteScore, h5-index, first-decision time or APC for Pattern Recognition, PRL, CVIU, IJCV, T-PAMI, TR-C or AAP (Elsevier 403s, and no JCR or Google Scholar Metrics check). Check each journal's Elsevier "Journal insights" page, JCR and scholar.google.com/citations?view_op=top_venues.
- Elsevier preprint policy (generally arXiv-friendly) and IJCV/T-PAMI conference-extension rules were not verified in this session.

## Q5. Open special issues (deadlines Dec 2026 – Mar 2027)

### Takeaway
I found no special issue dedicated to VLMs or foundation models for pedestrian behaviour or driving with a deadline from December 2026 to March 2027 in the target IEEE or Elsevier journals. The candidates with deadlines are broader. Pattern Recognition's call on vision foundation models and multimodal representation learning closes 31 Mar 2027. IJCV's multimodal-LLM special issue is listed with a 1 Jan 2027 deadline on Springer but 1 Nov 2026 on its own site (conflict). Several MDPI calls are open into 2027. The IEEE TVT driving-intelligence special issue closed on 1 Aug 2026.

### Cited Findings
- **Pattern Recognition**: special issue on vision foundation models and multimodal representation learning, submission deadline **31 Mar 2027**. — search summary of [Pattern Recognition call for papers](https://www.sciencedirect.com/journal/pattern-recognition/about/call-for-papers) (the page itself returned 403; verify)
- **IJCV**: special issue "Multimodal Unified Comprehension and Generation (MUCG)". Springer lists the deadline as **1 Jan 2027**; the issue site says 1 Nov 2026 (conflict). — [IJCV journal page](https://link.springer.com/journal/11263); [MUCG SI site](https://mllm-mucg.github.io/IJCV2026-SI/)
- **IJCV**: special issue on social, emotional and cognitive visual intelligence, deadline **15 Dec 2026**. A post-training for CV issue (large pretrained backbones incl. VLMs) lists **15 Feb 2027**, but that is a revised-submission date. — [IJCV journal page](https://link.springer.com/journal/11263); [IJCV SI site](https://ijcvsi25pt.github.io/)
- **IEEE TVT**: "Advanced Driving Intelligence for Autonomous Vehicles" (topics include VLMs/LLMs for interpretable driving). Manuscripts were due **1 Aug 2026** and revisions are due 15 Jan 2027, so it is closed to new submissions. — [VTS CFP PDF](https://vtsociety.org/files/ieeevts/2026-06/cfp_tvt-special-issue_adiav-1.pdf); [VTS announcement](https://vtsociety.org/post/announcement/tvt-call-papers-special-issue-advanced-driving-intelligence-autonomous-vehicles)
- **Robotics and Autonomous Systems (Elsevier)**: foundation models for robotic skill generalization (not driving), deadline **31 Jan 2027**. — [RAS call for papers](https://www.sciencedirect.com/journal/robotics-and-autonomous-systems/about/call-for-papers)
- **MDPI Machines**: "Computer Vision for Autonomous Systems and Smart Detection" (incl. VLMs), deadline **28 Feb 2027**. — [MDPI Machines SI](https://www.mdpi.com/journal/machines/special_issues/Y875Q6STNG)
- **MDPI Electronics**: AI-powered mobility for smart, connected and autonomous vehicles (foundation models, VLA), deadline **15 Apr 2027**. — [MDPI Electronics SI](https://www.mdpi.com/journal/electronics/special_issues/DGS772SSGG)
- **MDPI J. Imaging**: "Grounding LLMs in Vision and Action", deadline 6 Aug 2027. — [MDPI J. Imaging SI](https://www.mdpi.com/journal/jimaging/special_issues/6KSS72QF0Z)
- A TUP (Tsinghua University Press) special issue on foundation models for intelligent control/driving closed on 1 Jun 2026. — [TUP news](https://www.tup.com.cn/en/journals/news?id=14740)
- T-ITS special-issues page: no current listings. — [T-ITS special issues](https://ieee-itss.org/pub/t-its/special-issues/)

### Inferences
- **Closing in January 2027:** the IJCV MUCG issue (1 Jan 2027, if the Springer date holds; it is about unified comprehension and generation, a weak fit) and the Elsevier RAS foundation-models issue (31 Jan 2027, robotics, weak fit). Neither is a good match. The 15 Dec 2026 IJCV issue is effectively too soon.
- The best special-issue fit is the **Pattern Recognition foundation-models issue (31 Mar 2027)**, which accepts multimodal and VLM analysis papers, if the date is confirmed.
- MDPI issues are fast and fully OA, but the APCs are high and they carry less prestige. They are a last resort.

### Gaps
- No special issue in T-ITS, T-IV, OJ-ITS, TR-C, AAP, CVIU, PRL or T-PAMI could be confirmed. Several of those listing pages were not fetchable (Elsevier 403) or were empty. Check each "call for papers" page by hand.
- SciRev review-time data was not consulted.
