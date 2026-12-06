# Evaluation on the bundled data

| image | parts judged | GT absent | predicted absent | GT displaced | predicted displaced | presence accuracy |
|---|---|---|---|---|---|---|
| BG_00 | 14 | - | - | - | - | 14/14 |
| BG_00_TestImage | 14 | [10, 24] | [10, 24] | - | - | 14/14 |
| BG_00_TestImage2 | 14 | - | - | [10, 24] | [10, 24] | 14/14 |
| BG_00_TestImage3 | 14 | [25] | [25] | - | - | 14/14 |

**Presence (absent vs. present) accuracy:** 56/56 = 100.0%  
**Absent-part F1:** 1.00  (TP 3, FP 0, FN 0)  
**Displaced-assembly F1 (needs golden photo):** 1.00  (TP 2, FP 0, FN 0)

_Caveat: 4 images, thresholds hand-set on the original photo - this is a feasibility demo, not a benchmark._