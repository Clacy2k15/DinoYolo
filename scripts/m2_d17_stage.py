# 準備 D17 回放要用的 D15／D16 已驗證結果和三個 B0 分支。
"""Stage the exact D16 and D15 readbacks and the three frozen B0 members."""

from importlib.metadata import version
from pathlib import Path

import m2_d11_run as common
from m2_d12_run import copy_checked
import m2_d15_stage as prior
from m2_d16_stage import verified


CACHE = Path('/content/d17-cache')
D15 = prior.OUT
D16 = prior.cache.EXPERIMENTS/'m2_d16_ensemble'
OUT = prior.cache.EXPERIMENTS/'m2_d17_boost'
PROOF = OUT/'provenance'
META = dict(optimizer_updates=0,independent_test_read=False)
ANCHOR = 'E1_B0_3seed_ROIv2'


# 核對上游資產版本和雜湊，再準備折別所需的本機輸入。
def stage(settings, code):
    from m2_d15_inventory import inventory

    inventory()
    prior.HOT = prior.cache.HOT = CACHE
    prior.OUT = OUT
    assert (prior.RECOVERED/'development-annotations-and-instance-masks.json').is_file()
    root = prior.cache.ROOT
    manifest = common.read(root/'configs/m2_d17_sources.json')
    for name, expected in manifest['bundle_inputs'].items():
        assert common.sha(root/name) == expected, name
    receipts = {}
    for label, location in (('d14',prior.D14),('d15',D15),('d16',D16)):
        path = location/'provenance/final_readback.json'
        assert common.sha(path) == manifest[f'{label}_receipt_sha256']
        receipts[label] = common.read(path)
        assert receipts[label]['independent_test_read'] is False
    d14, d15, d16 = (receipts[name] for name in ('d14','d15','d16'))
    assert d16['optimizer_updates'] == 0 and (d16['outer_images'],d16['outer_ng'],d16['outer_gt']) == (1715,262,333)
    source = common.read(verified(D15,d15,'provenance/input_lock.json'))
    d16_source = common.read(verified(D16,d16,'provenance/source_lock.json'))
    assert d16_source['d15_input_lock_sha256'] == d15['files']['provenance/input_lock.json']['sha256']
    release = common.read(verified(D16,d16,'outer_release.json'))
    assert d16['files']['provenance/source_lock.json']['sha256'] == release['source_sha256']
    base = common.read(prior.cache.BASE)
    development = common.read_rows(prior.cache.DATA/'splits/development.csv')
    splits = common.splits(prior.cache.DATA)
    snapshot = prior.Snapshot()
    try:
        common.status(OUT,'staging_development_rgb',**META)
        assert prior.cache.stage_inputs(development,splits,base) == source['original']
        for fold in settings['folds']:
            branch = f'F{fold}'
            pinned = source['models'][str(fold)]
            selected = common.read(verified(prior.D14,d14,f'{branch}/selection.json'))
            assert selected['routes']['C0_G1_ref']['threshold'] == pinned['gate_threshold']
            target = CACHE/'d13'/branch
            for leaf in ('fusion.pkl','p1_448/model.pt','p1_448/complete.json'):
                copy_checked(prior.D13/branch/leaf,target/leaf,pinned['d13_files'][leaf])
            rid = f'R1_F{fold}_T1'
            norm = prior.cache.D5_LOCKS/f'contexts/{rid}/inner/{rid}/B_normalization.json'
            assert common.read(norm) == pinned['B_norm']
            weights = pinned['B']
            prior.stage_asset(snapshot,weights['checkpoint'],weights['checkpoint_sha256'],CACHE/f'weights/{branch}/B.pt')
            assert weights['checkpoint_sha256'] == pinned['B_norm']['checkpoint_sha256']
            common.status(OUT,'fold_frozen_sources_staged',fold=fold,**META)
        assert prior.stage_legacy(snapshot) == source['legacy']
        assert prior.stage_labels(snapshot,development,splits) == source['labels']
    finally:
        snapshot.close()
    for fold, tables in splits.items():
        branch = f'F{fold}'
        for role, count in prior.COUNTS[fold].items():
            assert sum(int(row['defect_count'] or 0) for row in tables[role]) == count[0]
        assert source['legacy']['contexts'][f'{branch}_Y1']['context']['caps']['tight'] == settings['fp_caps'][str(fold)]
        for leaf in ('roi.pkl','roi.json'):
            verified(D15,d15,f'{branch}/{leaf}',CACHE/'d15'/branch/leaf)
        for leaf, field in (('roi_v2.json','roi_sha256'),('inner_selection.json','selection_sha256')):
            key = f'{branch}/{leaf}'
            assert d16['files'][key]['sha256'] == release['folds'][str(fold)][field]
            verified(D16,d16,key,CACHE/'d16'/key)
        path = verified(D16,d16,f'{branch}/roi_v2.pkl',CACHE/'d16'/branch/'roi_v2.pkl')
        assert common.sha(path) == common.read(path.with_suffix('.json'))['sha256']
    from m2_d5_common import install_vendor_path

    install_vendor_path()
    import ultralytics

    pinned = d16_source['runtime_packages']
    packages = {name:version(name) if name != 'ultralytics' else ultralytics.__version__ for name in pinned}
    assert packages == pinned and (root/'.vendor_m2_phase1') in Path(ultralytics.__file__).parents
    prior.lock(PROOF/'source_lock.json',dict(code_sha256=code,runtime_packages=packages,
                                           upstream={k:manifest[f'{k}_receipt_sha256'] for k in receipts},**settings))
    return base, development, splits, source, d16, d16_source
