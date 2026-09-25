"""Path configuration for the AugmentedRegistration release.

No data are distributed with this repository. Download the public datasets
(NLST via Learn2Reg, DIR-Lab 4DCT, DIR-Lab COPDgene) and point the environment
variables below at their roots. The CHRU Brest 4DCT cohort is private and is
not distributed; its use is documented in the paper but not required to
reproduce the released models.

Environment variables (all optional; defaults are relative to ./data):
  AUGREG_DATA       root holding the datasets               (default: data)
  AUGREG_NLST       NLST inhale/exhale training pairs       (default: $AUGREG_DATA/NLST)
  AUGREG_NLST_KP    NLST landmark keypoints (keypointsTr)   (default: $AUGREG_DATA/NLST_keypoints)
  AUGREG_D4CT       DIR-Lab 4DCT NIFTI/LANDMARKS/DVFs       (default: $AUGREG_DATA/dirlab_4DCT)
  AUGREG_COPD       DIR-Lab COPDgene NIFTI/LANDMARKS        (default: $AUGREG_DATA/dirlab_COPDgene)
  AUGREG_CHRU       CHRU Brest 4DCT cohort (private)        (default: $AUGREG_DATA/CHRU)
  AUGREG_OUT        output root for evals/logs/figures      (default: runs)
  DYNAGAN_ROOT      clone of github.com/cyiheng/Dynagan     (default: external/Dynagan)
"""

import os
from pathlib import Path

DATA = Path(os.environ.get("AUGREG_DATA", "data"))
NLST = Path(os.environ.get("AUGREG_NLST", DATA / "NLST"))
NLST_KEYPOINTS = Path(os.environ.get("AUGREG_NLST_KP", DATA / "NLST_keypoints"))
D4CT = Path(os.environ.get("AUGREG_D4CT", DATA / "dirlab_4DCT"))
COPD = Path(os.environ.get("AUGREG_COPD", DATA / "dirlab_COPDgene"))
CHRU = Path(os.environ.get("AUGREG_CHRU", DATA / "CHRU"))
OUT = Path(os.environ.get("AUGREG_OUT", "runs"))
DYNAGAN = Path(os.environ.get("DYNAGAN_ROOT", "external/Dynagan"))
