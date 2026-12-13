"""Model-independent, label-free evaluation views for the frozen review protocol."""
import hashlib


def record_batch(args, epoch, batch_idx, datas):
    import json
    import os
    from pathlib import Path
    root=os.environ.get('REVIEW3_BATCH_DIAGNOSTICS_DIR')
    args._review3_global_step=int(getattr(args,'_review3_global_step',0))+1
    if not root: return
    if len(datas)==9:
        x,coords,sx,sc,label,c,ids,ti,si=datas
        counts=[len(v) for v in sx]
    else:
        x,coords,label,c,ids=datas
        counts=[len(v) for v in x]
    times=[float(v) for v in label]; cens=[float(v) for v in c]
    assert len(ids)==8, 'Global original patient batch must remain8'
    record=dict(epoch=int(epoch),batch_idx=int(batch_idx),global_step=args._review3_global_step,
        fold=int(args.current_fold),batch_size=len(ids),case_ids=[str(v) for v in ids],student_counts=counts,
        events=sum(v==0 for v in cens),equal_time_pairs=sum(times[i]==times[j] for i in range(len(ids)) for j in range(i)))
    path=Path(root)/f'fold_{args.current_fold}.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as h: h.write(json.dumps(record)+'\n')


def checkpoint_metadata(path,args,epoch):
    import json
    from pathlib import Path
    p=Path(path)
    metadata=dict(selected_epoch=int(epoch),epoch=int(epoch),current_epoch=int(epoch),global_step=int(getattr(args,'_review3_global_step',0)),
        checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),selection='inner-validation only',
        early_stop_epoch_threshold=int(args.early_stop_epoch),patience=int(args.early_stop_patience))
    (p.parent/f's_{args.current_fold}_checkpoint_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')


def select_view(features, coords, case_id, cap=4096, policy='uniform_global', view=0, dataset='LGG'):
    import torch
    assert features.ndim == 2 and coords.shape == (features.shape[0], 2)
    n = int(features.shape[0])
    assert n > 0
    count = n if cap <= 0 else min(n, int(cap))
    if policy == 'prefix' or count == n:
        idx = torch.arange(count)
    elif policy == 'uniform_global':
        payload = f'review3_eval_20261025|{dataset}|{case_id}|{policy}|{view}'.encode()
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'little') % (2**63-1)
        generator = torch.Generator(device='cpu').manual_seed(seed)
        idx = torch.randperm(n, generator=generator)[:count].sort().values
    else:
        raise ValueError('Unregistered evaluation policy: ' + policy)
    return features.index_select(0, idx.to(features.device)), coords.index_select(0, idx.to(coords.device))


def self_test():
    import torch
    x = torch.arange(20000).reshape(10000, 2).float()
    c = x.long()
    state = torch.get_rng_state().clone()
    a, ac = select_view(x, c, 'fixed')
    b, bc = select_view(x, c, 'fixed')
    assert torch.equal(a, b) and torch.equal(ac, bc)
    assert torch.equal(state, torch.get_rng_state())
    assert a.shape == (4096, 2) and torch.equal(a.long(), ac)
    assert not torch.equal(a, x[:4096]) and a[:, 0].max() > 19000
    assert not torch.equal(a, select_view(x, c, 'fixed', view=1)[0])
    assert torch.equal(select_view(x, c, 'fixed', cap=0)[0], x)
    print('REVIEW3_INPUT_SELFTEST_PASS', flush=True)


if __name__ == '__main__':
    self_test()
