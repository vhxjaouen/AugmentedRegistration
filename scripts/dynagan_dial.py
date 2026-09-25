"""Measure the DynaGAN amplitude dial: mean |D| (128^3-grid voxels) vs requested
amplitude alpha, averaged over the prepared NLST inputs. Used for Fig. 7(c)
of the paper.

The generator is the pretrained DynaGAN model (Cao et al.), loaded exactly as in
scripts/dynagan_pipeline.py stage_generate.
"""

import glob
import sys

import numpy as np
import torch

from scripts.config import DYNAGAN  # noqa: E402
DGAN = str(DYNAGAN)
sys.path.insert(0, DGAN)
from models.networks import define_G  # noqa: E402
from util.spatialTransform import SpatialTransformer  # noqa: E402

ALPHAS = [1, 2, 3, 5, 10, 20, 40, 80, 160]


def main():
    net = define_G(input_nc=1, output_nc=3, ngf=64, netG="dvf", norm="instance",
                   use_dropout=False, init_type="normal", init_gain=0.02, gpu_ids=[])
    sd = torch.load(f"{DGAN}/checkpoints/pretrained_model/latest_net_G.pth", map_location="cpu")
    net.load_state_dict(sd, strict=True)
    net = net.cuda().eval()
    SpatialTransformer([128, 128, 128]).cuda()
    files = sorted(glob.glob("data/dynagan/prep/*_input.npy"))
    means = {a: [] for a in ALPHAS}
    with torch.no_grad():
        for n, f in enumerate(files):
            x = np.load(f)
            x = np.clip(x, -1000, 1000)
            x = (x - x.min()) / (x.max() - x.min()) * 2 - 1
            t = torch.from_numpy(x.astype(np.float32))[None, None].cuda()
            for a in ALPHAS:
                dvf = net(t, torch.tensor([[float(a)]]).cuda())
                means[a].append(float(dvf.norm(dim=1).mean()))
            if n % 20 == 0:
                print(f"  {n}/{len(files)}", flush=True)
    print(f"n_cases={len(files)}")
    for a in ALPHAS:
        print(f"  alpha={a:>3}: mean|D| = {np.mean(means[a]):.4f} (128-vox)")


if __name__ == "__main__":
    main()
