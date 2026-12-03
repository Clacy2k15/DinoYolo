# 在 D16 啟動前核對並準備鎖定的開發資料和上游推論輸入。
"""Stage hash-locked Development and upstream inference inputs read-only."""

from importlib.metadata import version
from pathlib import Path

import m2_d11_run as common
from m2_d12_run import copy_checked
import m2_d15_stage as prior


CACHE = Path('/content/d16-cache')
D15 = prior.OUT
OUT = prior.cache.EXPERIMENTS / 'm2_d16_ensemble'
PROOF = OUT / 'provenance'
META = dict(independent_test_read=False, optimizer_updates=0)


# 根據指定摘要確認來源檔案，供後續準備階段使用。
def verified(root, receipt, name, target=None):
    expected = receipt['files'][name]
    path = root / name
    if target is not None:
        copy_checked(path,target,expected['sha256'])
        path = target
    else:
        assert common.sha(path) == expected['sha256'], name
    assert path.stat().st_size == expected['bytes'], name
    return path


def stage(settings, code):
    from m2_d15_inventory import inventory

    inventory()
    assert prior.HOT.resolve() == CACHE.resolve(), 'D16 staging alias was not initialized'
    # Reuse source staging without publishing status or recovered data to D15.
    prior.OUT = OUT
    assert (prior.RECOVERED/'development-annotations-and-instance-masks.json').is_file()
    manifest = common.read(prior.cache.ROOT/'configs/m2_d16_sources.json')
    for name, expected in manifest['bundle_inputs'].items():
        assert common.sha(prior.cache.ROOT/name) == expected, name
    d14_file = prior.D14/'provenance/final_readback.json'
    d15_file = D15/'provenance/final_readback.json'
    assert common.sha(d14_file) == manifest['d14_receipt_sha256']
    assert common.sha(d15_file) == manifest['d15_receipt_sha256']
    d15 = common.read(d15_file)
    assert d15['independent_test_read'] is False and d15['optimizer_updates'] == 14640
    source = common.read(verified(D15,d15,'provenance/input_lock.json'))
    assert source['independent_test_read'] is False and source['folds'] == settings['folds']
    base = common.read(prior.cache.BASE)
    development = common.read_rows(prior.cache.DATA/'splits/development.csv')
    splits = common.splits(prior.cache.DATA)
    snapshot = prior.Snapshot()
    try:
        original = prior.cache.stage_inputs(development,splits,base)
        prep13, models, products = prior.stage_models(snapshot,splits)
        legacy = prior.stage_legacy(snapshot)
        labels = prior.stage_labels(snapshot,development,splits)
    finally:
        snapshot.close()
    for name, value in dict(original=original,models=models,products=products,legacy=legacy,labels=labels).items():
        assert value == source[name], name
    for fold, tables in splits.items():
        for role, expected in prior.COUNTS[fold].items():
            assert sum(int(row['defect_count'] or 0) for row in tables[role]) == expected[0]
        assert legacy['contexts'][f'F{fold}_Y1']['context']['caps']['tight'] == settings['fp_caps'][str(fold)]
        names = ['roi.pkl','roi.json','pc672_scales.json']
        for channels, checkpoint in settings['checkpoint_names'][str(fold)].items():
            branch = f'Y{channels}'
            names += [f'{branch}/complete.json',f'{branch}/{checkpoint}']
        for name in names:
            leaf = f'F{fold}/{name}'
            verified(D15,d15,leaf,CACHE/'d15'/leaf)
    for name in ('outer_release.json','metrics.json'):
        verified(D15,d15,name,CACHE/'d15'/name)
    r0_release = common.read(CACHE/'d15/outer_release.json')
    assert r0_release['independent_test_read'] is False
    for fold in settings['folds']:
        branch = f'F{fold}'
        assert r0_release['roi'][str(fold)] == common.sha(CACHE/'d15'/branch/'roi.json')
        for channels in (4,5):
            name = f'{branch}/Y{channels}'
            assert r0_release['models'][name] == common.sha(CACHE/'d15'/name/'complete.json')
    from m2_d5_common import install_vendor_path

    install_vendor_path()
    import ultralytics

    pinned = dict(torch=source['torch'],torchvision=prep13['torchvision'],numpy=prep13['numpy'],
                  Pillow=prep13['pillow'],**{'scikit-learn':prep13['sklearn']},ultralytics=legacy['ultralytics'])
    actual = {name:version(name) for name in pinned if name != 'ultralytics'}
    actual['ultralytics'] = ultralytics.__version__
    assert (prior.cache.ROOT/'.vendor_m2_phase1') in Path(ultralytics.__file__).parents
    assert actual == pinned, (actual,pinned)
    record = dict(code_sha256=code, d14_receipt_sha256=common.sha(d14_file), d15_receipt_sha256=common.sha(d15_file),
                  d15_input_lock_sha256=d15['files']['provenance/input_lock.json']['sha256'],
                  runtime_packages=actual, **settings)
    prior.lock(PROOF/'source_lock.json',record)
    return base, development, splits, source, common.read(d14_file), d15
