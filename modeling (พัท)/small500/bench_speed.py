"""Inference speed of each candidate on this Mac: CoreML (Neural Engine + CPU) and PyTorch MPS, batch 64, 224 px.
Speed does not depend on the weights, so randomly initialised models are fine. Run from the repo root.
    python "modeling (พัท)/small500/bench_speed.py" mobilenetv4_conv_small efficientnet_b0 ...
Writes small500/speed.csv.
"""
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import pandas as pd
import timm
import torch

HERE = Path(__file__).parent
BS, SIZE = 64, 224


def coreml_speed(m):
    ex = torch.randn(1, 3, SIZE, SIZE)
    tr = torch.jit.trace(m.eval().cpu(), ex)
    ml = ct.convert(tr, inputs=[ct.TensorType(shape=(BS, 3, SIZE, SIZE))], compute_units=ct.ComputeUnit.CPU_AND_NE,
                    minimum_deployment_target=ct.target.macOS14, compute_precision=ct.precision.FLOAT16)
    x = {ml.get_spec().description.input[0].name: np.random.rand(BS, 3, SIZE, SIZE).astype(np.float32)}
    for _ in range(3):
        ml.predict(x)
    t = time.time()
    for _ in range(10):
        ml.predict(x)
    return BS * 10 / (time.time() - t)


def mps_speed(m):
    m = m.eval().to("mps")
    x = torch.randn(BS, 3, SIZE, SIZE, device="mps")
    with torch.no_grad():
        for _ in range(3):
            m(x)
        torch.mps.synchronize()
        t = time.time()
        for _ in range(10):
            m(x)
        torch.mps.synchronize()
    return BS * 10 / (time.time() - t)


rows = []
for name in sys.argv[1:]:
    m = timm.create_model(name, pretrained=False, num_classes=4, **({"img_size": 224} if "dinov2" in name else {}))
    params = sum(p.numel() for p in m.parameters()) / 1e6
    try:
        ane = coreml_speed(m)
    except Exception as e:                      # some ops do not convert; report and go on
        print(name, "CoreML failed:", str(e)[:120])
        ane = float("nan")
    mps = mps_speed(timm.create_model(name, pretrained=False, num_classes=4, **({"img_size": 224} if "dinov2" in name else {})))
    rows.append({"model": name, "params_M": round(params, 1), "coreml_ane_img_s": round(ane), "mps_img_s": round(mps)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(HERE / "speed.csv", index=False)
