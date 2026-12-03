# 盤點掛載的 Drive 中可讀的 D15 上游來源和復原資產。
"""Locate the approved, read-only D15 inputs in the mounted Colab session."""

import json
import os
from pathlib import Path
import subprocess


DRIVE = Path('/content/drive')
STAGE1 = DRIVE / '.shortcut-targets-by-id/18hi2Dsqu5ISvYuKYbg2qfWfAnVQ3tMl5/Dinoyolo_stage1'
STAGE2 = DRIVE / '.shortcut-targets-by-id/1iyJ2xNINmz2viZu4V3_Jo1MrXC06T_fx/Dinoyolo_stage2'
SNAPSHOTS = DRIVE / 'MyDrive/Dinoyolo GCE snapshots 2026-11-22'
DATA = 'datasets/MVTec-AD-FS-MultiTask'
EXPERIMENTS = STAGE1 / 'experiments'
ROOTS = (STAGE1, STAGE2, EXPERIMENTS / 'm2_d11_image/inputs')


def has(root, files):
    return {name: (root / name).stat().st_size if (root / name).is_file() else None for name in files}


# 依來源是否齊備列出可用路徑，供後續唯讀取用。
def inventory():
    assert os.path.ismount(DRIVE), 'Google Drive is not mounted'
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip()
    assert len(gpu.splitlines()) == 1 and gpu.startswith('NVIDIA L4,')
    required = (
        'm2_d13_image/provenance/final_readback.json',
        'm2_d14_calibration/provenance/final_readback.json',
        'm2_d11_image/provenance/d11-development-images.zip',
    )
    upstream = has(EXPERIMENTS, required)
    assert all(upstream.values()), upstream
    names = ('weights/yolo26m-seg.pt',
             f'{DATA}/annotations/bottle/bottle__broken_large__000.json',
             'experiments/m2_d10/provenance/source_lock.json',
             'experiments/m2_d10/contexts/F2_Y1/inner_locked.json',
             'experiments/m2_d5/contexts/R1_F2_T1/models/R1_F2_T1/B/selected.pt',
             'experiments/m2_d5/contexts/R1_F3_T1/models/R1_F3_T1/B/selected.pt',
             'experiments/m2_d5/contexts/R1_F2_T1/seeds/Y1/models/R1_F2_T1/M2/prefix_015.pt',
             'experiments/m2_d8/contexts/F2_Y1/cycle_3.pt')
    snapshots = has(SNAPSHOTS, ('snapshot-dinoyolo-l4-resume.tar.gz',
                               'Colab recovery/restore metadata/index-a.json',
                               'Colab recovery/restore metadata/index-a.gzidx'))
    return dict(gpu=gpu, upstream=upstream, roots={str(root): has(root, names) for root in ROOTS},
                snapshots=snapshots, independent_test_read=False)


if __name__ == '__main__':
    print(json.dumps(inventory(), ensure_ascii=False, indent=2))
