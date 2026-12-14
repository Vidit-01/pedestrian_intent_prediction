# Main-track CV/ML conferences with 2027 deadlines (late Dec 2026 to Mar 2027) for a VLM pedestrian-intention audit paper

Notes compiled 12 Dec 2026. CONFIRMED = an official 2027 page states the date. ESTIMATED = projected from the previous cycle, with that cycle's dates given. Some facts were not checked this session (acceptance rates, CORE ranks, h5-index). They are listed under Gaps, not given as findings.

## Q1. Which venues have open deadlines in January 2027? (priority window)

### Takeaway
Two main-track venues have confirmed January 2027 deadlines: **IJCAI-27** (abstract 4 Jan, paper 11 Jan 2027) and **ICML 2027** (abstract 14 Jan, paper 22 Jan 2027). ICML 2027 is the stronger fit because it added an explicit "Evaluations and Benchmarks" contribution type. No major CV venue (ICCV, BMVC, ECCV, WACV) has a deadline in January.

### Cited Findings

**ICML 2027 (44th International Conference on Machine Learning). Deadlines CONFIRMED.**
- Dates and place: 31 Jul to 6 Aug 2027, Rio de Janeiro, Brazil, in person — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- Suggested date to have an OpenReview account: 31 Dec 2026 AoE. Accounts without an institutional email "can take up to two weeks" to activate. Submission site opens 8 Jan 2027 — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- **Abstract: 14 Jan 2027, 23:59 AoE. Full paper: 22 Jan 2027, 23:59 AoE.** Deadlines are strict. The author list cannot change after the abstract deadline (reordering is allowed) — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- First-stage (desk/summary) rejections by 23 Feb 2027. Final decisions 3 May 2027 — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- New two-stage review: an AC can propose a first-stage rejection, a senior AC must confirm it, and "when in doubt, papers go to full review" — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- Format: 8-page main text. References, impact statement and appendices are unlimited, all in a single file, using the icml2027 style files. Camera-ready gets one extra page. An Impact Statement and an AI Disclosure Statement are required and do not count toward the page limit. The CfP says further policy updates come by 15 Dec 2026 and the format will not change — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- Review: double-blind on OpenReview. Indexed in PMLR — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- **Contribution types (new):** General, Theory, Application-driven, Concept and Feasibility, Negative Results, Datasets, **Evaluations and Benchmarks**, Position. The chosen type guides reviewing and AC matching — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- Reciprocal reviewing: each submission names one author as reciprocal reviewer. Authors with 3 or more submissions must serve on the PC. Limit of 20 submissions per author. Non-compliant papers are desk-rejected — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- arXiv: allowed. The paper must not be advertised as an ICML submission during review and must not cite a non-anonymous version. Dual submission: papers "identical, or substantially similar" to published, accepted or parallel submissions are forbidden. Workshops without proceedings are fine — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- Third-party trackers such as OpenCurious still call the ICML 2027 call unpublished. They are out of date — [OpenCurious ICML 2027](https://www.opencurious.com/ai-conference-deadlines/icml-2027); [mldeadlines](https://mldeadlines.com/conference/icml-2027/)

**IJCAI-27 (36th International Joint Conference on Artificial Intelligence). Deadlines CONFIRMED on the official site.**
- Dates and place: 7–13 Aug 2027 in Kyoto, Japan, plus a satellite event 15–17 Aug 2027 in Hengqin, China — [ijcai.org](https://www.ijcai.org/); [IJCAI 2027 site](https://2027.ijcai.org)
- **Abstract: 4 Jan 2027 AoE. Full paper: 11 Jan 2027 AoE. Notification: 21 Apr 2027 AoE** — [IJCAI 2027 site](https://2027.ijcai.org)
- Tracks: Main Track plus special tracks on AI4Science, AI and Health, AI/Arts and Creativity, and AI for Social Good. There is no evaluation/benchmark track and no survey track was listed — [IJCAI 2027 site](https://2027.ijcai.org)
- Sources conflict: OpenCurious projected 15 Jan 2027 and "location not announced" (last reviewed 28 Aug 2026). That is out of date. The official site gives 4/11 Jan — [OpenCurious IJCAI 2027](https://www.opencurious.com/ai-conference-deadlines/ijcai-2027)
- Not found on the pages fetched: the 2027 page limit, the summary-reject or rebuttal dates, and the dual-submission and arXiv rules. The main CfP is linked from 2027.ijcai.org but was not fetched — [IJCAI 2027 site](https://2027.ijcai.org)

### Inferences
- ICML 2027 is the best January target. The "Evaluations and Benchmarks" or "Negative Results" contribution type fits a paper with no new SOTA method, built around a benchmark shortcut (box-only AUC 0.935 falls to 0.571 under phase-matched sampling) and perception-bottleneck probes. Risk: ICML reviewers are ML generalists. The pedestrian-intention task is niche, so the paper has to present the shortcut and the probing as general lessons about VLM evaluation, not as a driving-application paper. The new first-stage rejection makes a clear framing in the abstract and intro more important.
- IJCAI-27 is the earliest deadline, 11 Jan (abstract 4 Jan, about 3 weeks away). It is a general-AI venue with no evaluation track and has historically been less central for CV/VLM analysis work. It is a reasonable fallback, but its deadline comes before ICML's. If the same paper went to both at once, the dual-submission rules would almost certainly forbid it. Pick one.
- IJCAI notifies on 21 Apr 2027 and ICML on 3 May 2027. A rejection from either still leaves time for NeurIPS 2027 (expected May) or ICCV 2027 (expected early March, which only an IJCAI first-stage outcome could reach, and only if IJCAI has early summary rejects).

### Gaps
- The IJCAI-27 page limit (IJCAI-ECAI 2026 used 7 pages plus 2 for references, from memory, not verified), its summary-reject phase, and its arXiv policy were not checked.
- ICML 2027 acceptance rate: not checked. From memory, ICML 2025 was about 26–27%, not confirmed this session.

## Q2. Late-Dec 2026 and Feb–Mar 2027 backups: ICCV 2027 and others

### Takeaway
ICCV 2027 (Hong Kong, October 2027) is the best CV-venue backup. It has no paper call yet, and the deadline is ESTIMATED for early March 2027 based on ICCV 2025's 7 Mar 2025. No other venue in scope has a confirmed deadline in late December 2026 or February 2027.

### Cited Findings

**ICCV 2027 (IEEE/CVF International Conference on Computer Vision, biennial). Deadline ESTIMATED.**
- Location: Hong Kong Convention and Exhibition Centre. The official homepage disagrees with itself on the dates: the header says "October 3–7, 2027" and the Venue section says "October 2–8, 2027". The CVF list says 2–8 Oct 2027, Hong Kong. No paper CfP or deadlines yet; only the workshop call (posted 30 Nov) and demo call (5 Dec) are out — [ICCV homepage](https://iccv.thecvf.com/); [CVF upcoming conferences](https://www.thecvf.com/?cat=2)
- Basis for the estimate: the ICCV 2025 submission deadline was 7 Mar 2025 — [ICCV 2025 dates](https://iccv.thecvf.com/Conferences/2025/Dates). OpenCurious projects abstract registration around 1 Mar 2027 and the paper deadline around 8 Mar 2027, explicitly as projections — [OpenCurious ICCV 2027](https://www.opencurious.com/ai-conference-deadlines/iccv-2027); PaperPilot lists TBD — [PaperPilot](https://www.getpaperpilot.com/deadlines/iccv-2027.html)
- Format, review and policies (from ICCV 2025, still to be confirmed for 2027): CVF format with an 8-page limit excluding references, double-blind on OpenReview, arXiv allowed — [ICCV 2025 CfP](https://iccv.thecvf.com/Conferences/2025/CallForPapers); [ICCV 2025 Author Guidelines](https://iccv.thecvf.com/Conferences/2025/AuthorGuidelines). (Details beyond these links were not re-fetched.)

### Inferences
- ICCV 2027 suits a VLM driving-perception audit well. CV reviewers will value the PIE/JAAD benchmark audit and the cue-perception analysis. A March 2027 deadline also leaves room to add experiments, for example more VLMs or a second shortcut control, after an ICML or IJCAI submission. But ICML runs until 3 May. A paper still under ICML review cannot go to ICCV in March, since CVF and ICML dual-submission rules almost certainly forbid it, and stage-1 ICML rejections (23 Feb) are the only ICML outcome that arrives before ICCV. **The sequence is: ICML (22 Jan) → if rejected at stage 1 on 23 Feb, ICCV (~early Mar). Otherwise wait for 3 May → NeurIPS 2027 or BMVC 2027.**
- ICCV usually has no dedicated benchmark or evaluation track, so the paper would be reviewed as a main-track analysis paper.

### Gaps
- Exact ICCV 2027 deadline, page limit, and whether ICCV 2027 will add any evaluation/benchmark track: not published as of 12 Dec 2026.
- ICCV 2025 acceptance rate: not checked this session.

## Q3. Venues whose 2026/27 deadlines have already passed (state of each cycle)

### Takeaway
ICLR 2027, AAAI-27, WACV 2027 (both rounds), ECCV 2026, ACCV 2026, CoRL 2026 and NeurIPS 2026 (main and E&D) are all closed. ECCV and ACCV are biennial, so their next editions are in 2028.

### Cited Findings
- **ICLR 2027:** abstract 18 Sep 2026, paper 25 Sep 2026 (AoE), decisions 16 Dec 2026. Conference 26–28 Apr 2027, location TBA. **Passed (confirmed)** — [ICLR 2027 Dates](https://www.iclr.cc/Conferences/2027/Dates)
- **AAAI-27:** main-track abstract 21 Jul 2026, full paper 28 Jul 2026 (AoE), supplementary 3 days later. Conference 16–23 Feb 2027, Montréal. **Passed (confirmed).** Its deadline was late July, not August as the brief assumed — [AAAI-27](https://aaai.org/conference/aaai/aaai-27/); [AAAI-27 review process](https://aaai.org/conference/aaai/aaai-27/review-process/)
- **WACV 2027:** Round 1 enrollment 19 Jun 2026, submission 26 Jun 2026, decisions 9 Oct 2026. Round 2 enrollment 21 Aug 2026, submission 28 Aug 2026. Conference 5–9 Jan 2027, Orlando (Disney Springs). **Passed** — [WACV 2027 Author Guides](https://wacv.thecvf.com/Conferences/2027/AuthorGuides); [WACV 2027 Dates](https://wacv.thecvf.com/Conferences/2027/Dates)
- **WACV 2028: ESTIMATED** from WACV 2027 at Round 1 about late June 2027 and Round 2 about late August 2027 (2027 dates above). No 2028 call found.
- **ECCV 2026 (biennial):** registration 26 Feb 2026, submission 5 Mar 2026, decisions 17 Jun 2026. Held 8–12 Sep 2026 in Malmö. 2,883 of 10,473 papers accepted (about 27.5%, per a WASP news item, secondary source). The next ECCV is 2028, so there is no 2027 edition — [ECCV 2026 Dates](https://eccv2024.ecva.net/Conferences/2026/Dates); [ECCV 2026 CfP](https://eccv2024.ecva.net/Conferences/2026/CallForPapers); [WASP](https://wasp-sweden.org/wasp-researchers-contribute-to-eccv-2026/)
- **ACCV 2026 (biennial):** registration 3 Jul 2026, paper 5 Jul 2026, decisions 20 Sep 2026. Conference 14–18 Dec 2026, Osaka. Passed. The next edition is 2028 — [ACCV 2026 CfP repost](https://groups.google.com/g/ibisml/c/EcacUME7IP0); [PaperPilot ACCV 2026](https://www.getpaperpilot.com/deadlines/accv-2026.html)
- **CoRL 2026:** paper deadline 28 May 2026 AoE (aggregators list an abstract deadline of 25 May), notification 4 Sep 2026, conference November 2026. **CoRL 2027: ESTIMATED** at late May 2027 — [CoRL 2026 CfP](https://sites.google.com/corl.org/corl2026/contributions/call-for-papers); [CoRL 2026 author instructions](https://2026.corl.org/contributions/instruction-for-authors)
- **CVPR 2027:** the CfP pages exist ([CVPR 2027 CfP](https://cvpr.thecvf.com/Conferences/2027/CallForPapers)), but the deadline was not checked this session. It is likely in November 2026 and therefore passed. See Gaps.

### Inferences
- ECCV and ACCV have no 2027 edition. WACV 2028 (Round 1 about late June 2027) is a reasonable later fallback for an applied-CV audit. WACV has historically had an "Applications" track, which suits driving work, but that was not checked for 2027/28.
- CoRL fits poorly. It wants robot-learning contributions, and an offline VLM audit on PIE/JAAD with no closed-loop or robotics part would probably be out of scope.

### Gaps
- CVPR 2027 deadline: not verified.
- WACV 2027/28 track structure (Algorithms vs Applications): not verified this session.

## Q4. May 2027 backups: NeurIPS 2027 main and Evaluations & Datasets track; BMVC 2027

### Takeaway
The NeurIPS Datasets & Benchmarks track was renamed and broadened into the **Evaluations & Datasets (E&D) track** for 2026. Its call explicitly invites audits of benchmark failure modes and shortcuts, and does not require a new model. That makes it the best scope match of any venue here. The 2027 deadline is ESTIMATED for early May 2027. BMVC 2027 is ESTIMATED for late May 2027.

### Cited Findings
- NeurIPS 2026 E&D scope quotes: "evaluation becomes an object of scientific study in its own right"; topics include "Analyze strengths, limitations, or failure modes of existing benchmarks or evaluation practices", "Provide rigorous reproduction, auditing, and stress-testing of prior evaluations", "Study benchmark saturation or overfitting"; "Submissions need not introduce a new model or outperform prior work" — [NeurIPS 2026 E&D CfP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- E&D logistics in 2026: separate OpenReview portal. Double-blind by default, with single-blind allowed when datasets cannot be anonymized. Uses the main-track format and page limit. New datasets must be hosted and come with a Croissant file including RAI fields. Code is required at submission if the main contribution is an executable artifact. Non-compliance can lead to desk rejection — [NeurIPS 2026 E&D CfP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets); [E&D FAQ](https://neurips.cc/Conferences/2026/EvaluationsDatasetsFAQ); [blog intro](https://blog.neurips.cc/2026/03/23/introducing-the-evaluations-datasets-track-at-neurips-2026/)
- 2026 dates (basis for the 2027 estimate): portal opened 15 Apr 2026, abstract 4 May 2026, full paper 6 May 2026 (AoE), notification 24 Sep 2026. Same dates as the main track — [NeurIPS 2026 E&D CfP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets); [NeurIPS 2026 Dates](https://nips.cc/Conferences/2026/Dates)
- NeurIPS 2027: the future-meetings page lists "Europe". No city, dates or CfP yet. NeurIPS 2026 was held 6–12 Dec 2026 in Sydney with satellites in Atlanta and Paris — [NeurIPS Future Meetings](https://neurips.cc/Conferences/FutureMeetings); [OpenCurious NeurIPS 2027](https://www.opencurious.com/ai-conference-deadlines/neurips-2027)
- The NeurIPS blog published "Reflections on the NeurIPS 2026 Evaluations & Datasets Track" on 4 Dec 2026, which suggests changes for 2027. Not read in this session — [NeurIPS blog](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)
- **BMVC 2027: ESTIMATED** at about late May 2027. BMVC 2026 (Lancaster, 23–26 Nov 2026) had its paper deadline on 22 May 2026, with no extensions, and camera-ready on 28 Aug 2026. No 2027 site found — [BMVC 2026 CfP](https://bmvc2026.bmva.org/calls/call-for-papers/); [mldeadlines BMVC](https://mldeadlines.com/conference/bmvc/)

### Inferences
- If ICML 2027 rejects on 3 May 2027, the NeurIPS 2027 E&D track (expected early May) is the natural next step, but the deadlines could fall within days of each other. Plan for a fast turnaround or a parallel prepared version. E&D works best if the paper releases an artifact, for example the phase-matched PIE splits or sampling protocol as a hosted dataset/split with a Croissant file, plus evaluation code.
- BMVC (late May) is a solid, lower-pressure CV fallback for a perception-focused audit.

### Gaps
- NeurIPS 2027 deadlines, city and any E&D changes: not announced. The 4 Dec 2026 reflections post was not read.
- BMVC 2027 location, page limit and review model: not published. BMVC 2026 author guidelines exist at [bmvc2026 author guidelines](https://bmvc2026.bmva.org/authors/author-guidelines/) but were not fetched.

## Q5. Rankings, acceptance rates, and explicit evaluation/benchmark tracks

### Takeaway
Explicit evaluation/benchmark routes exist only at **ICML 2027** (the "Evaluations and Benchmarks" and "Negative Results" contribution types) and **NeurIPS** (the E&D track). IJCAI-27's special tracks do not cover evaluation. No ICCV/BMVC/WACV benchmark track was found. CORE ranks and h5-index values could not be verified in this session.

### Cited Findings
- ICML 2027 contribution types include "Evaluations and Benchmarks" and "Negative Results" — [ICML 2027 CfP](https://icml.cc/Conferences/2027/CallForPapers)
- The NeurIPS E&D track explicitly covers auditing of benchmarks and evaluations — [NeurIPS 2026 E&D CfP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- IJCAI-27 special tracks are AI4Science, AI and Health, AI/Arts and Creativity, and AI for Social Good. None is for evaluation — [IJCAI 2027 site](https://2027.ijcai.org)
- ECCV 2026 acceptance was about 27.5% (2,883 of 10,473) — [WASP](https://wasp-sweden.org/wasp-researchers-contribute-to-eccv-2026/)
- Google Scholar Metrics (2025 release) cover 2020–2024 articles indexed as of July 2025. The per-venue values were not retrieved — [Scholar Metrics help](https://scholar.google.com/intl/it/scholar/metrics.html)

### Inferences
- **Suggested priority order:** (1) ICML 2027, 22 Jan, "Evaluations and Benchmarks" type; (2) IJCAI-27, 11 Jan, only if a general-AI venue is acceptable and ICML is not chosen; (3) ICCV 2027, about early March, estimated; (4) NeurIPS 2027 E&D, about early May, estimated; (5) BMVC 2027, about late May, estimated; (6) WACV 2028 Round 1, about late June 2027, estimated.

### Gaps
- CORE ranks (CORE2023 portal) for each venue: not checked this session. General knowledge, not verified: ICML, NeurIPS, ICLR, ICCV, ECCV, AAAI and IJCAI are usually A*; BMVC, WACV, ACCV and CoRL are usually A or lower. Check at portal.core.edu.au before quoting.
- Google Scholar h5-index values: not retrieved. Check at scholar.google.com/citations?view_op=top_venues.
- Acceptance rates for ICML, IJCAI, ICCV, BMVC, WACV and NeurIPS E&D: not verified this session.
