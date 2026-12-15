"""Optional smoke test for an installed release. Supply one non-sensitive image."""
import argparse
from pathlib import Path
import tempfile
from assets import verified
from studio import MODELS, load_model, run_batch
from PIL import Image

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("image",type=Path)
    args=parser.parse_args()
    if not verified(fast=False):
        raise RuntimeError("Run assets.py before testing.")
    decisions=[]
    with tempfile.TemporaryDirectory() as folder:
        for name in MODELS:
            root=Path(folder)/name
            with load_model(name) as model:
                row=run_batch(model,[(args.image,args.image.name)],root)[0]
            del model
            assert row["model"]==name and row["folds"]==[1]*4
            decisions.append(row["decision"])
            for filename in ["input.png","overlay.png","heat.png",*[v["mask"] for v in row["items"]]]:
                with Image.open(root/"0001"/filename) as f:
                    assert list(f.size)==row["size"]
                    f.verify()
            print(MODELS[name],row["status"],len(row["items"]),"instances",row["total_ms"],"ms")
    if decisions[0]!=decisions[1]:
        raise ValueError("Stage 1 mismatch")
    print("Both engines passed.")

if __name__=="__main__":
    main()
