# DynaGAN (generative pseudo-4DCT mechanism)

The generative mechanism of the paper uses the pretrained DynaGAN generator
from the authors' public repository:

    https://github.com/cyiheng/Dynagan

Cao et al., "CT respiratory motion synthesis using joint supervised and
adversarial learning", Physics in Medicine and Biology, 2024.

## Setup

```bash
git clone https://github.com/cyiheng/Dynagan external/Dynagan
export DYNAGAN_ROOT=$PWD/external/Dynagan
```

`scripts/dynagan_pipeline.py` expects the pretrained generator checkpoint at

    $DYNAGAN_ROOT/checkpoints/pretrained_model/latest_net_G.pth

which is distributed inside the DynaGAN repository. The generator itself is
evaluated once per case and amplitude during pool construction; it is not used
at training time. No DynaGAN weights are redistributed here; obtain them from
the upstream repository.

## Pipeline

```bash
python -m scripts.dynagan_pipeline --stage prep        # 128^3 preprocessing
python -m scripts.dynagan_pipeline --stage generate --alphas 5 10 15 20
python -m scripts.dynagan_pipeline --stage triplets    # QC gates + manifest
```

The three gates (render reproduction >= 0.95 inside the crop, end-to-end warp
reproduction >= 0.90, folding <= 2%) are applied in the `triplets` stage. The
amplitude dial diagnostic (Fig. 7c) is reproduced by `scripts/dynagan_dial.py`.
