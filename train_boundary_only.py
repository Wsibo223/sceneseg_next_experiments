from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.ade20k import ADE20KDataset, get_task_spec
from src.metrics import ConfusionMatrix
from src.sceneseg_rabnet import DIRECTIONS
from src.sceneseg_boundary_arc import BaselineRegionBoundaryAblation
from src.transforms import SegTransform
from src.utils import atomic_torch_save, configure_cuda, save_json, seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=['boundary_only', 'boundary_arc'], required=True)
    p.add_argument('--data_root', required=True)
    p.add_argument('--baseline_checkpoint', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--img_size', type=int, default=384)
    p.add_argument('--epochs', type=int, default=120)
    p.add_argument('--early_stop', type=int, default=18)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--accum_steps', type=int, default=6)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--boundary_lr', type=float, default=3e-4)
    p.add_argument('--arc_lr', type=float, default=2e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--max_train', type=int, default=0)
    p.add_argument('--max_val', type=int, default=0)
    p.add_argument('--precision', choices=['fp32','fp16','bf16'], default='fp16')
    p.add_argument('--train_boundary_width', type=int, default=4)
    p.add_argument('--eval_boundary_width', type=int, default=5)
    p.add_argument('--interior_protect_width', type=int, default=8)
    p.add_argument('--hard_interior_ratio', type=float, default=0.30)
    p.add_argument('--lambda_interior_ce', type=float, default=0.20)
    p.add_argument('--lambda_boundary', type=float, default=0.30)
    p.add_argument('--lambda_directional_boundary', type=float, default=0.15)
    p.add_argument('--lambda_boundary_ce', type=float, default=0.35)
    p.add_argument('--lambda_boundary_leak', type=float, default=0.05)
    p.add_argument('--lambda_interior_boundary_residual', type=float, default=0.05)
    p.add_argument('--lambda_arc_boundary_preserve', type=float, default=0.08)
    p.add_argument('--max_boundary_scale', type=float, default=0.50)
    p.add_argument('--initial_boundary_scale', type=float, default=0.10)
    p.add_argument('--arc_steps', type=int, default=6)
    p.add_argument('--max_arc_scale', type=float, default=0.50)
    p.add_argument('--initial_arc_scale', type=float, default=0.0)
    p.add_argument('--resume', default='')
    return p.parse_args()


def amp_context(device, precision):
    enabled = device.type == 'cuda' and precision != 'fp32'
    dtype = torch.float16 if precision == 'fp16' else torch.bfloat16
    return torch.autocast(device_type=device.type, enabled=enabled, dtype=dtype)


def poly_factor(step, total_steps, power=0.9):
    return max(0.0, 1.0 - step / max(total_steps, 1)) ** power


def shift_constant(x, dy, dx, value):
    h, w = x.shape[-2:]
    pad = max(abs(dy), abs(dx), 1)
    padded = F.pad(x, (pad,pad,pad,pad), value=value)
    y0, x0 = pad + dy, pad + dx
    return padded[..., y0:y0+h, x0:x0+w]


def one_pixel_boundary(mask, ignore_index=255):
    valid = mask != ignore_index
    boundary = torch.zeros_like(mask, dtype=torch.bool)
    different = (mask[:,1:,:] != mask[:,:-1,:]) & valid[:,1:,:] & valid[:,:-1,:]
    boundary[:,1:,:] |= different
    boundary[:,:-1,:] |= different
    different = (mask[:,:,1:] != mask[:,:,:-1]) & valid[:,:,1:] & valid[:,:,:-1]
    boundary[:,:,1:] |= different
    boundary[:,:,:-1] |= different
    return boundary


def dilate_boundary(boundary, width):
    if width <= 0: return boundary
    k = 2 * width + 1
    return F.max_pool2d(boundary.float().unsqueeze(1), k, 1, width).squeeze(1) > 0


def region_masks(masks, width, ignore_index):
    valid = masks != ignore_index
    boundary = dilate_boundary(one_pixel_boundary(masks, ignore_index), width) & valid
    return valid, valid & (~boundary), boundary


def resize_labels_and_valid(masks, size, ignore_index):
    labels = F.interpolate(masks.float().unsqueeze(1), size=size, mode='nearest').squeeze(1).long()
    return labels, labels != ignore_index


def directional_pair_targets(masks, size, ignore_index):
    labels, valid = resize_labels_and_valid(masks, size, ignore_index)
    b_targets, valids = [], []
    for dy, dx in DIRECTIONS:
        n_label = shift_constant(labels, dy, dx, ignore_index)
        n_valid = shift_constant(valid.float(), dy, dx, 0.0) > 0.5
        pair_valid = valid & n_valid
        b_targets.append(((labels != n_label) & pair_valid).float().unsqueeze(1))
        valids.append(pair_valid.unsqueeze(1))
    return torch.cat(b_targets,1), torch.cat(valids,1)


def scalar_boundary_target_at(masks, size, width, ignore_index):
    valid, _, boundary = region_masks(masks, width, ignore_index)
    target = F.interpolate(boundary.float().unsqueeze(1), size=size, mode='nearest')
    valid_low = F.interpolate(valid.float().unsqueeze(1), size=size, mode='nearest') > 0.5
    return target, valid_low


def balanced_binary_loss(logits, target, valid):
    valid_f = valid.float()
    pos = (target * valid_f).sum()
    neg = ((1-target) * valid_f).sum()
    pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, 20.0)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none', pos_weight=pos_weight)
    return (loss * valid_f).sum() / valid_f.sum().clamp_min(1.0)


def scalar_boundary_loss(logits, target, valid):
    bce = balanced_binary_loss(logits, target, valid)
    p = torch.sigmoid(logits) * valid.float()
    t = target * valid.float()
    inter = (p*t).sum()
    dice = 1.0 - (2*inter + 1.0) / (p.sum() + t.sum() + 1.0)
    return 0.5*bce + 0.5*dice


def hard_interior_ce(logits, masks, interior, ratio, ignore_index):
    loss_map = F.cross_entropy(logits, masks, ignore_index=ignore_index, reduction='none')
    vals = loss_map[interior]
    if vals.numel() == 0: return loss_map.new_zeros(())
    k = max(1, int(math.ceil(vals.numel() * min(max(ratio,0.01),1.0))))
    hard = torch.topk(vals, k=k, sorted=False).values
    return 0.5*vals.mean() + 0.5*hard.mean()


def masked_ce(logits, masks, selected, ignore_index):
    loss_map = F.cross_entropy(logits, masks, ignore_index=ignore_index, reduction='none')
    return loss_map[selected].mean() if selected.any() else loss_map.new_zeros(())


def class_changing_magnitude(residual):
    centered = residual - residual.mean(dim=1, keepdim=True)
    return centered.abs().mean(dim=1)


@torch.inference_mode()
def evaluate(model, loader, device, spec, precision, eval_boundary_width):
    model.eval()
    cms = {k: ConfusionMatrix(spec.num_classes, spec.ignore_index) for k in ['baseline','boundary_only','final']}
    stats = {k:0 for k in [
        'interior_pixels','boundary_pixels',
        'baseline_interior_wrong','baseline_boundary_wrong',
        'boundary_only_interior_wrong','boundary_only_boundary_wrong',
        'final_interior_wrong','final_boundary_wrong']}
    loss_sum = 0.0; count = 0
    for images, masks, _ in tqdm(loader, desc='validate', leave=False):
        images = images.to(device, non_blocking=True); masks = masks.to(device, non_blocking=True)
        with amp_context(device, precision):
            out = model(images, return_aux=True)
            loss = F.cross_entropy(out['logits'], masks, ignore_index=spec.ignore_index)
        for name, key in [('baseline','baseline_logits'),('boundary_only','boundary_only_logits'),('final','logits')]:
            cms[name].update(out[key], masks)
        loss_sum += float(loss.item()) * images.size(0); count += images.size(0)
        _, interior, boundary = region_masks(masks, eval_boundary_width, spec.ignore_index)
        stats['interior_pixels'] += int(interior.sum().item()); stats['boundary_pixels'] += int(boundary.sum().item())
        for prefix, key in [('baseline','baseline_logits'),('boundary_only','boundary_only_logits'),('final','logits')]:
            pred = out[key].argmax(1)
            stats[f'{prefix}_interior_wrong'] += int(((pred != masks)&interior).sum().item())
            stats[f'{prefix}_boundary_wrong'] += int(((pred != masks)&boundary).sum().item())
    met = {k:v.compute(foreground_from=1) for k,v in cms.items()}
    result = {'loss':loss_sum/max(count,1)}
    for prefix in ['baseline','boundary_only','final']:
        result[f'{prefix}_pixel_acc'] = met[prefix]['pixel_acc']
        result[f'{prefix}_miou'] = met[prefix]['miou']
        result[f'{prefix}_miou_fg'] = met[prefix]['miou_fg']
        result[f'{prefix}_interior_error'] = stats[f'{prefix}_interior_wrong']/max(stats['interior_pixels'],1)
        result[f'{prefix}_boundary_error'] = stats[f'{prefix}_boundary_wrong']/max(stats['boundary_pixels'],1)
    result.update({
        'pixel_acc':result['final_pixel_acc'], 'miou':result['final_miou'], 'miou_fg':result['final_miou_fg'],
        'interior_error':result['final_interior_error'], 'boundary_error':result['final_boundary_error'],
        'boundary_gain_vs_baseline':result['baseline_boundary_error']-result['boundary_only_boundary_error'],
        'boundary_interior_change_vs_baseline':result['boundary_only_interior_error']-result['baseline_interior_error'],
        'arc_interior_gain_vs_boundary_only':result['boundary_only_interior_error']-result['final_interior_error'],
        'arc_boundary_change_vs_boundary_only':result['final_boundary_error']-result['boundary_only_boundary_error'],
        'iou_per_class':met['final']['iou_per_class'],
        'boundary_scale':float(model.boundary_scale.item()),
        'arc_scale':float(model.arc_refiner.scale.item()) if model.arc_refiner is not None else 0.0,
    })
    return result


def main():
    args = parse_args(); configure_cuda(); seed_everything(args.seed)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    spec = get_task_spec('ade20k6')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    train_ds = ADE20KDataset(args.data_root,'training','ade20k6',SegTransform(args.img_size,train=True),args.max_train)
    val_ds = ADE20KDataset(args.data_root,'validation','ade20k6',SegTransform(args.img_size,train=False),args.max_val)
    train_loader = DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=device.type=='cuda',persistent_workers=args.workers>0,drop_last=True)
    val_loader = DataLoader(val_ds,batch_size=max(1,args.batch_size//2),shuffle=False,num_workers=args.workers,pin_memory=device.type=='cuda',persistent_workers=args.workers>0)

    model = BaselineRegionBoundaryAblation(
        num_classes=spec.num_classes,
        use_arc=args.variant=='boundary_arc',
        max_boundary_scale=args.max_boundary_scale,
        initial_boundary_scale=args.initial_boundary_scale,
        arc_steps=args.arc_steps,
        max_arc_scale=args.max_arc_scale,
        initial_arc_scale=args.initial_arc_scale,
    )
    meta = model.load_semantic_checkpoint(args.baseline_checkpoint)
    model.set_semantic_frozen(True); model.to(device)
    groups=[{'params':list(model.boundary_branch.parameters())+[model.boundary_scale_raw], 'lr':args.boundary_lr,'initial_lr':args.boundary_lr,'name':'boundary'}]
    if model.arc_refiner is not None:
        groups.append({'params':list(model.arc_refiner.parameters()),'lr':args.arc_lr,'initial_lr':args.arc_lr,'name':'arc'})
    opt=AdamW(groups,weight_decay=args.weight_decay)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and args.precision=='fp16')
    best=-math.inf; bad=0; start=1
    if args.resume:
        try: ck=torch.load(args.resume,map_location='cpu',weights_only=False)
        except TypeError: ck=torch.load(args.resume,map_location='cpu')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); start=int(ck['epoch'])+1; best=float(ck.get('best_metric',-math.inf))
    save_json(out_dir/'config.json', vars(args)|{'semantic_checkpoint':meta,'device':str(device),'model':f'baseline_region_{args.variant}'})
    fields=['epoch','train_loss','train_final_ce','train_interior_ce','train_boundary','train_directional_boundary','train_boundary_ce','train_boundary_leak','train_interior_boundary_residual','train_arc_boundary_preserve','val_loss','pixel_acc','miou','miou_fg','interior_error','boundary_error','baseline_miou_fg','baseline_interior_error','baseline_boundary_error','boundary_only_miou_fg','boundary_only_interior_error','boundary_only_boundary_error','boundary_gain_vs_baseline','boundary_interior_change_vs_baseline','arc_interior_gain_vs_boundary_only','arc_boundary_change_vs_boundary_only','boundary_scale','arc_scale','seconds']+[f'iou_{n}' for n in spec.class_names]
    log=out_dir/'log.csv'
    if not log.exists():
        with log.open('w',newline='',encoding='utf-8') as f: csv.DictWriter(f,fieldnames=fields).writeheader()
    if start==1:
        initial=evaluate(model,val_loader,device,spec,args.precision,args.eval_boundary_width)
        save_json(out_dir/'initial_baseline_check.json',initial)
        print(f"[INITIAL] miou_fg={initial['miou_fg']:.4f} interior={initial['interior_error']:.4f} boundary={initial['boundary_error']:.4f}")
    updates=math.ceil(len(train_loader)/args.accum_steps); total=args.epochs*updates; global_update=(start-1)*updates
    for epoch in range(start,args.epochs+1):
        t0=time.time(); model.train(); opt.zero_grad(set_to_none=True)
        totals={k:0.0 for k in ['loss','final_ce','interior_ce','boundary','directional_boundary','boundary_ce','boundary_leak','interior_boundary_residual','arc_boundary_preserve']}; totals['count']=0
        bar=tqdm(train_loader,desc=f"{args.variant} epoch {epoch}/{args.epochs}")
        for step,(images,masks,_) in enumerate(bar,1):
            images=images.to(device,non_blocking=True); masks=masks.to(device,non_blocking=True)
            with amp_context(device,args.precision):
                out=model(images,return_aux=True)
                _, far_interior, _=region_masks(masks,args.interior_protect_width,spec.ignore_index)
                _, _, narrow_boundary=region_masks(masks,args.train_boundary_width,spec.ignore_index)
                final_ce=F.cross_entropy(out['logits'],masks,ignore_index=spec.ignore_index)
                interior_ce=hard_interior_ce(out['logits'],masks,far_interior,args.hard_interior_ratio,spec.ignore_index)
                scalar_target, scalar_valid=scalar_boundary_target_at(masks,out['scalar_boundary_logits'].shape[-2:],args.train_boundary_width,spec.ignore_index)
                b_loss=scalar_boundary_loss(out['scalar_boundary_logits'],scalar_target,scalar_valid)
                dir_target,dir_valid=directional_pair_targets(masks,out['directional_barrier_logits'].shape[-2:],spec.ignore_index)
                dir_loss=balanced_binary_loss(out['directional_barrier_logits'],dir_target,dir_valid)
                b_ce=masked_ce(out['logits'],masks,narrow_boundary,spec.ignore_index)
                non_boundary=scalar_valid & (scalar_target<0.5)
                leak=out['scalar_boundary_probability'][non_boundary].mean() if non_boundary.any() else final_ce.new_zeros(())
                b_mag=class_changing_magnitude(out['boundary_residual_full'])
                int_b_res=b_mag[far_interior].mean() if far_interior.any() else final_ce.new_zeros(())
                if model.arc_refiner is not None:
                    arc_mag=class_changing_magnitude(out['arc_residual_full'])
                    arc_preserve=arc_mag[narrow_boundary].mean() if narrow_boundary.any() else final_ce.new_zeros(())
                else: arc_preserve=final_ce.new_zeros(())
                loss=final_ce+args.lambda_interior_ce*interior_ce+args.lambda_boundary*b_loss+args.lambda_directional_boundary*dir_loss+args.lambda_boundary_ce*b_ce+args.lambda_boundary_leak*leak+args.lambda_interior_boundary_residual*int_b_res+args.lambda_arc_boundary_preserve*arc_preserve
                scaled=loss/args.accum_steps
            scaler.scale(scaled).backward()
            if step%args.accum_steps==0 or step==len(train_loader):
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); global_update+=1
                fac=poly_factor(global_update,total)
                for g in opt.param_groups: g['lr']=g['initial_lr']*fac
            n=images.size(0); vals={'loss':loss,'final_ce':final_ce,'interior_ce':interior_ce,'boundary':b_loss,'directional_boundary':dir_loss,'boundary_ce':b_ce,'boundary_leak':leak,'interior_boundary_residual':int_b_res,'arc_boundary_preserve':arc_preserve}
            for k,v in vals.items(): totals[k]+=float(v.item())*n
            totals['count']+=n
            bar.set_postfix(loss=f'{loss.item():.4f}',bs=f'{model.boundary_scale.item():.3f}',arc=f'{model.arc_refiner.scale.item():.3f}' if model.arc_refiner is not None else '0')
        val=evaluate(model,val_loader,device,spec,args.precision,args.eval_boundary_width); primary=val['miou_fg']; n=max(totals['count'],1)
        row={'epoch':epoch,'train_loss':totals['loss']/n,'train_final_ce':totals['final_ce']/n,'train_interior_ce':totals['interior_ce']/n,'train_boundary':totals['boundary']/n,'train_directional_boundary':totals['directional_boundary']/n,'train_boundary_ce':totals['boundary_ce']/n,'train_boundary_leak':totals['boundary_leak']/n,'train_interior_boundary_residual':totals['interior_boundary_residual']/n,'train_arc_boundary_preserve':totals['arc_boundary_preserve']/n,'val_loss':val['loss'],'pixel_acc':val['pixel_acc'],'miou':val['miou'],'miou_fg':val['miou_fg'],'interior_error':val['interior_error'],'boundary_error':val['boundary_error'],'baseline_miou_fg':val['baseline_miou_fg'],'baseline_interior_error':val['baseline_interior_error'],'baseline_boundary_error':val['baseline_boundary_error'],'boundary_only_miou_fg':val['boundary_only_miou_fg'],'boundary_only_interior_error':val['boundary_only_interior_error'],'boundary_only_boundary_error':val['boundary_only_boundary_error'],'boundary_gain_vs_baseline':val['boundary_gain_vs_baseline'],'boundary_interior_change_vs_baseline':val['boundary_interior_change_vs_baseline'],'arc_interior_gain_vs_boundary_only':val['arc_interior_gain_vs_boundary_only'],'arc_boundary_change_vs_boundary_only':val['arc_boundary_change_vs_boundary_only'],'boundary_scale':val['boundary_scale'],'arc_scale':val['arc_scale'],'seconds':time.time()-t0}
        row.update({f'iou_{name}':v for name,v in zip(spec.class_names,val['iou_per_class'])})
        with log.open('a',newline='',encoding='utf-8') as f: csv.DictWriter(f,fieldnames=fields).writerow(row)
        print(f"[VAL] epoch={epoch} miou_fg={val['miou_fg']:.4f} interior={val['interior_error']:.4f} boundary={val['boundary_error']:.4f} | boundary_gain={val['boundary_gain_vs_baseline']:+.4f} boundary_int_change={val['boundary_interior_change_vs_baseline']:+.4f} arc_int_gain={val['arc_interior_gain_vs_boundary_only']:+.4f} arc_bnd_change={val['arc_boundary_change_vs_boundary_only']:+.4f}")
        ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best_metric':max(best,primary),'args':vars(args),'class_names':spec.class_names,'semantic_checkpoint':meta}
        atomic_torch_save(ck,out_dir/'last.pt')
        if primary>best:
            best=primary; bad=0; atomic_torch_save(ck,out_dir/'best.pt'); save_json(out_dir/'best_metrics.json',row|{'model':f'baseline_region_{args.variant}','checkpoint':str(out_dir/'best.pt')}); print(f'[BEST] {primary:.4f}')
        else: bad+=1
        if args.early_stop>0 and bad>=args.early_stop:
            print(f'[EARLY STOP] no improvement for {bad} epochs'); break

if __name__=='__main__': main()
