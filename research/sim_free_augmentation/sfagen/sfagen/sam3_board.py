"""R39 (PROTOCOL 2026-12-08): SAM 3 concept instances for the text "object" in every demo's frame 0, computed once per task
by one process and read by the reconstruction workers (Recon._mask0). Usage: python -m sfagen.sam3_board BOARD_DIR DEVICE CFG..."""
import re, os, sys
from pathlib import Path
import numpy as np, torch

MODEL3 = "facebook/sam3"


def board_tag(work, e):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(work))[-60:] + f"_ep{e}"


def instances(frame, model, proc, device, thr=0.3, prompts=("object",)):
    """union over generic prompts (R57); a duplicate (IoU > 0.7) keeps the higher-scoring mask."""
    got = []
    for text in prompts:
        inp = proc(images=frame, text=text, return_tensors="pt").to(device); inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode():
            out = model(**inp)
        r = proc.post_process_instance_segmentation(out, threshold=thr, mask_threshold=0.5, target_sizes=[list(frame.shape[:2])])[0]
        got += [(float(sc), m) for sc, m in zip(r["scores"].float().cpu().numpy(), r["masks"].cpu().numpy() > 0)]
    keep = []
    for sc, m in sorted(got, key=lambda x: -x[0]):
        if all((m & k).sum() <= 0.7 * (m | k).sum() for _, k in keep):
            keep.append((sc, m))
    return np.array([m for _, m in keep]) if keep else np.zeros((0, *frame.shape[:2]), bool)


def main(argv):
    from transformers import Sam3Model, Sam3Processor
    from .context import Context
    d, dev, cfgs = Path(argv[0]), argv[1], argv[2:]; d.mkdir(parents=True, exist_ok=True)
    model = Sam3Model.from_pretrained(MODEL3).to(dev, dtype=torch.bfloat16).eval(); proc = Sam3Processor.from_pretrained(MODEL3)
    for c in cfgs:
        ctx = Context(c)
        for e in ctx.episodes():
            F = ctx.src.load(e, cams=[ctx.src.body]).frames[ctx.src.body][0]
            M = instances(F, model, proc, dev, prompts=tuple(ctx.cfg.get("reconstruction", {}).get("sam3_prompts", ["object"])))
            tag = board_tag(ctx.work, e); tmp = d / f".{tag}.npz"
            np.savez_compressed(tmp, shape=np.array(F.shape[:2]), masks=np.array([np.packbits(m) for m in M]) if len(M) else np.zeros((0, 1), np.uint8))
            os.replace(tmp, d / f"{tag}.npz")


if __name__ == "__main__":
    main(sys.argv[1:])
