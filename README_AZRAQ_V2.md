# Azraq Predictive Drilling Model v2

This rebuild replaces the original synthetic/random-split demonstration logic with a field-specific Azraq workflow.

## Core models
- ROP regression
- Lost-circulation warning for the next 20 m
- Tight-hole/drag warning for the next 20 m
- Bit-dysfunction warning for the next 20 m

Formation change is represented explicitly by formation labels and distance-to-next-formation-change; it can be expanded into a dedicated classification target when synchronized formation-transition labels/prognosis are available.

## Controls
- Real Azraq K-1, K-2, K-3 merged data
- Leave-one-well-out validation
- Causal historical rolling features (shifted before rolling)
- Explicit missing-data imputation
- No synthetic target generation
- No random row train/test split
- No automatic rig-control actions
- Threshold tables are exported instead of assuming 0.5 is operationally optimal

## Run
```bash
pip install -r requirements.txt
python azraq_predictive_drilling_v2.py
```

The default script expects `Azraq_Three_Well_Report_Event_Model_Dataset.csv` in the working directory.

## Important limitation
The current merged dataset contains report-average operational variables, and K-3 is coarser than a true synchronized real-time drilling stream. Treat results as retrospective/shadow-mode evidence, not as proof of live rig performance.
