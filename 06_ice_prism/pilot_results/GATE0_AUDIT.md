# Gate 0: data, intervention and ethics audit

*Audited 9 Nov 2026. Machine-generated counts are in [`gate0_audit.json`](gate0_audit.json).*

## 1. Observational data

| Requirement | PIE | JAAD | Usable? |
|---|---|---|---|
| Pedestrian tracks | Per-frame boxes | Per-frame boxes | Yes |
| Ego-vehicle signal | GPS speed, OBD speed, derived acceleration | Categorical actions only | PIE: yes. JAAD: coarse |
| Crossing labels | Per-frame `cross`, per-pedestrian crossing attribute | Same | Yes |
| Scene context | `signalized`, `intersection`, `num_lanes`, crosswalk tracks | Same plus traffic annotations | Partly used |
| Frame rate | 30 fps | 30 fps | Yes |
| Participant identifiers | **None** | **None** | No participant-grouped evaluation possible |
| Event-state labels | **None** | **None** | Proxy only ([`EVENT_HANDBOOK.md`](EVENT_HANDBOOK.md)) |
| Pose or body orientation | Not in these annotations | Not in these annotations | Not used |
| Reliable TTC or gap | Not directly: no vehicle-to-pedestrian metric distance | Same | A noisy looming-based proxy was used |

Splits are by video, using each dataset's official split: PIE sets, and JAAD's default list of 323 of 346 clips.

## 2. Controlled-intervention data

A search on 9 Nov 2026 **did not confirm any open, trial-level controlled-yielding dataset.** Leads, none of which I have verified as downloadable or suitable:

| Source | Why it might fit | To check |
|---|---|---|
| Tian et al. 2023, *Accident Analysis & Prevention* | Simulator crossing tasks with controlled TTC, speed and deceleration | Data-availability statement; event-state coverage |
| Tian et al. 2025, *IEEE T-ITS* | Empirical pedestrian-simulator data validates a crossing model | Data-availability statement |
| Kalantari et al., distributed simulator data | Reused for crossing prediction in a 2023 paper | Where it's hosted; licence |

Sources: [Tian 2023](https://eprints.whiterose.ac.uk/210253/1/1-s2.0-S0001457523002208-main.pdf) · [Tian 2025](https://eprints.whiterose.ac.uk/id/eprint/228459/1/Kai%202025%20Accepted%20IEEE%201.pdf) · [paper reusing Kalantari data](https://arxiv.org/pdf/2304.08260v1)

## 3. Ethics

**No ethics approval or submission exists.** A VR or pedestrian-in-the-loop study needs institutional approval, consent procedures, motion-sickness screening and a withdrawal plan. This is yours to initiate.

## 4. Gate 0 decision

Observational variables can be extracted, with the limits above. Controlled intervention outcomes are not currently obtainable, and ethics status is unknown. So the Gate 0 condition for GO isn't met.

Under `pilot.md`, the project can still study conditional scenario prediction on observational data, but it would have to drop strong causal-response claims and would be a lower-novelty formulation.
