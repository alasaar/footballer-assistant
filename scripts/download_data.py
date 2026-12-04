"""Download 3DSP (always) and CrowdPose (only needed for training).

    python scripts/download_data.py            # 3DSP only (~35 MB)
    python scripts/download_data.py --crowdpose  # + CrowdPose (~2.4 GB)
"""
import argparse

import _bootstrap  # noqa: F401
from footballer import config as C
from footballer.data import download_3dsp, download_crowdpose, list_shots

p = argparse.ArgumentParser()
p.add_argument("--crowdpose", action="store_true")
args = p.parse_args()

download_3dsp(C.DSP_ROOT)
print(f"3DSP ready at {C.DSP_ROOT}: {len(list_shots())} train shots, {len(list_shots(split='test'))} test shots")
if args.crowdpose:
    download_crowdpose(C.CROWD_ROOT)
    print(f"CrowdPose ready at {C.CROWD_ROOT}")
