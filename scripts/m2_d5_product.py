# 以 P1 的產品預測路由瑕疵類別，並提供產品監督訓練工具。
"""Frozen P1 routing: true products only for supervised training, predictions at inference."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from m2_d5_common import *

P1=CONTEXT_OUT/'product'

@lru_cache(None)
def products():return tuple(read(DATA/'classes.json')['products'])

# 把每個瑕疵類別對應到所屬產品，供分類表與遮罩使用。
@lru_cache(None)
def class_product():
    lookup={name:i for i,name in enumerate(products())}
    entries=read(DATA/'classes.json')['classes']
    assert [c['class_id'] for c in entries]==list(range(69))
    return tuple(lookup[c['category']] for c in entries)

@lru_cache(None)
def cached_predictions():
    path=CONTEXT_OUT/'provenance/product_predictions.json'
    value=read(path)
    assert value['head_sha256']==read(P1/'complete.json')['head_sha256']
    return value['roles']

def predicted_product(role,image_id):return cached_predictions()[role][image_id]

def allowed_mask(product_ids,device):
    return torch.as_tensor(class_product(),device=device)[None,:]==torch.as_tensor(product_ids,device=device)[:,None]

# 把候選分數限制在預測產品的允許類別。
def restrict_scores(prediction,product_ids):
    assert prediction.ndim==3 and prediction.shape[1]>=73
    assert len(product_ids)==len(prediction)
    output=prediction.clone()
    output[:,4:73,:]*=allowed_mask(product_ids,prediction.device)[:,:,None]
    return output

def load_head(device='cuda'):
    value=torch.load(P1/'product_head.pt',map_location='cpu',weights_only=False)
    assert tuple(value['products'])==products()
    cfg=read(ROOT/read(PLAN)['base_config'])
    assert value['feature_context']['weight_sha256']==cfg['weight_sha256']
    assert value['feature_context']['layer']==cfg['target_layers'][-1]
    assert value['feature_context']['preprocessing_sha256']==sha(ROOT/'scripts/stage1_model.py')
    head=nn.Linear(768,len(products()));head.load_state_dict(value['state_dict'])
    return head.requires_grad_(False).eval().to(device)

# 預先整理產品預測，後續依同一份來源回放路由。
def prepare_cache():
    assert CV_FOLD in (2,3) and YOLO_SEED==0
    target=CONTEXT_OUT/'provenance/product_predictions.json'
    if target.exists():return read(target)
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from m2_d5_teacher import FeatureStore
    store=FeatureStore();cfg=read(ROOT/read(PLAN)['base_config']);names=products();lookup={x:i for i,x in enumerate(names)}
    datasets={role:split(1,CV_FOLD,role) for role in ('inner_train','inner_val','val')}
    vectors={}
    for role,data in datasets.items():
        vectors[role]=torch.stack([store.caches[store.lookup[r['image_id']][0]][store.lookup[r['image_id']][1],-1,0,:].float() for r in data])
    y=np.asarray([lookup[r['category']] for r in datasets['inner_train']])
    scaler=StandardScaler().fit(vectors['inner_train'].numpy())
    estimator=LogisticRegression(C=1.,class_weight='balanced',max_iter=1000,tol=1e-6,solver='lbfgs',random_state=1)
    estimator.fit(scaler.transform(vectors['inner_train'].numpy()),y)
    assert int(estimator.n_iter_.max())<1000 and estimator.classes_.tolist()==list(range(15))
    w=estimator.coef_/scaler.scale_[None,:];bias=estimator.intercept_-(estimator.coef_*scaler.mean_[None,:]/scaler.scale_[None,:]).sum(1)
    head=nn.Linear(768,15);head.weight.data.copy_(torch.from_numpy(w).float());head.bias.data.copy_(torch.from_numpy(bias).float());head.eval()
    context=dict(weight_sha256=cfg['weight_sha256'],preprocessing_sha256=sha(ROOT/'scripts/stage1_model.py'),input_size=448,layer=cfg['target_layers'][-1],token=0,precision='existing_BF16_encoder_then_FP32_vector')
    checkpoint=dict(state_dict=head.state_dict(),products=list(names),feature_context=context,repeat=1,fold=CV_FOLD,train_ids_hash=ids_hash(datasets['inner_train']),scaler_fitted_on='inner_train_only',trained_on_OK_and_NG=True)
    torch_save(P1/'product_head.pt',checkpoint)
    dump(P1/'complete.json',dict(head_sha256=sha(P1/'product_head.pt'),repeat=1,fold=CV_FOLD,Independent_Test_read=False))
    roles={};proof={}
    for role,data in datasets.items():
        with torch.inference_mode():pred=head(vectors[role]).argmax(1).tolist()
        expected=estimator.predict(scaler.transform(vectors[role].numpy())).tolist();assert pred==expected
        roles[role]={row['image_id']:names[i] for row,i in zip(data,pred)}
        proof[role]=dict(images=len(data),correct=sum(names[i]==row['category'] for row,i in zip(data,pred)),ids_hash=ids_hash(data))
    value=dict(head_sha256=sha(P1/'product_head.pt'),roles=roles,proof=proof,predictions_generated_from_head=True,outer_used_for_selection=False,teacher_seed=TEACHER_SEED,repeat=1,fold=CV_FOLD)
    dump(target,value);return value

class MaskedBCE(nn.Module):
    def __init__(self,owner):super().__init__();self.owner=owner
    def forward(self,pred,target):
        loss=F.binary_cross_entropy_with_logits(pred,target,reduction='none')
        return loss*self.owner.allowed[:,None,:]

class ProductSemantic(nn.Module):
    def __init__(self,original,owner):super().__init__();self.original=original;self.owner=owner
    def forward(self,pred,target):
        # Native BCE+Dice, averaged within the permitted classes of each image.
        return torch.stack([self.original(pred[i:i+1,self.owner.allowed[i]],target[i:i+1,self.owner.allowed[i]]) for i in range(len(pred))]).mean()

class ProductLoss:
    def __init__(self):self.allowed=None
    def set_batch(self,batch):
        self.allowed=allowed_mask(batch['training_product_id'],batch['img'].device)
        if len(batch['cls']):
            valid=self.allowed[batch['batch_idx'].long(),batch['cls'].flatten().long()]
            assert bool(valid.all()),'Training GT outside its supervised product'

def install_loss(model):
    assert read(PLAN)['product_conditioning']=='train_and_inference'
    owners=[]
    for name in ('one2many','one2one'):
        branch=getattr(model.criterion,name);owner=ProductLoss();owners.append(owner)
        branch.bce=MaskedBCE(owner)
        branch.bcedice_loss=ProductSemantic(branch.bcedice_loss,owner)
        original=branch.loss
        def loss(pred,batch,original=original,owner=owner):
            owner.set_batch(batch)
            return original(pred,batch)
        branch.loss=loss
    return owners

def loss_preflight():
    # Test gradients and exact selective BCE, plus native semantic loss equivalence.
    from ultralytics.utils.loss import BCEDiceLoss
    owner=ProductLoss();owner.allowed=allowed_mask([0,1],'cpu')
    pred=torch.randn(2,4,69,requires_grad=True);target=torch.zeros_like(pred)
    value=MaskedBCE(owner)(pred,target)
    expected=F.binary_cross_entropy_with_logits(pred,target,reduction='none')*owner.allowed[:,None,:]
    torch.testing.assert_close(value,expected,rtol=0,atol=0);value.sum().backward()
    assert int(torch.count_nonzero(pred.grad.masked_select(~owner.allowed[:,None,:].expand_as(pred))))==0
    assert bool((pred.grad.masked_select(owner.allowed[:,None,:].expand_as(pred))!=0).all())
    semantic=torch.randn(2,69,5,5,requires_grad=True);truth=torch.zeros_like(semantic)
    native=BCEDiceLoss();masked=ProductSemantic(native,owner)(semantic,truth)
    reference=torch.stack([native(semantic[i:i+1,owner.allowed[i]],truth[i:i+1,owner.allowed[i]]) for i in range(2)]).mean()
    torch.testing.assert_close(masked,reference,rtol=0,atol=0);masked.backward()
    assert int(torch.count_nonzero(semantic.grad.masked_select(~owner.allowed[:,:,None,None].expand_as(semantic))))==0
    dump(GLOBAL_OUT/'diagnostics/product_loss_preflight.json',dict(passed=True,classification_BCE_exact=True,forbidden_class_gradients_zero=True,semantic_native_within_product=True,branches=['one2many','one2one']))
