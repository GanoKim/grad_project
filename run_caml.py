"""
CAML (margin) 재현 + 클러스터링 교체 실험용 러너.

레포 루트(margin_loss.py 와 같은 위치)에 clusterers.py 와 함께 두고 실행한다.
기존 파일(utils/*, models/*)은 하나도 수정하지 않는다 — 정확도 계산도 자체 구현.

    python run_caml.py --clusterer kmeans       --seeds 2411 1 2 3 4 5 6 7 8 9
    python run_caml.py --clusterer val_bias_lr  --seeds 2411 1 2 3 4 5 6 7 8 9
    python run_caml.py --clusterer oracle_bias  --seeds 2411 1 2 3 4 5 6 7 8 9
    python run_caml.py --clusterer dr           --seeds 2411 1 2 3 4 5 6 7 8 9   # 라벨-프리
    python run_caml.py --clusterer dr_and_dyn   --seeds 2411 1 2 3 4 5 6 7 8 9   # 라벨-프리 (권장)

원 코드와의 차이 (의도적):
  1) 학습 루프 안의 배치별 kmeans.predict 를 1회 사전계산 + 인덱싱으로 대체.
     baseline 은 eval/no_grad 로 고정이라 결과가 항상 같다 (100 epoch x 75 batch
     = 7,500 회의 중복 계산 제거). 수치에는 영향 없음.
  2) normalized_margins 의 0-division(NaN) 가드 추가. 원 코드는 빈 클러스터가
     생기면 조용히 NaN 을 흘린다.
  3) KMeans 의 random_state 가 --seed 를 따라간다 (원 코드는 0 고정).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import utils.config as config
from utils.dataset import WaterBirds
from models.basemodel import Network, NetworkMargin
from clusterers import get_clusterer


# --------------------------------------------------------------------------- #
# 평가 (utils/utils.py 를 수정하지 않기 위해 자체 구현 — 수식은 원본과 동일)
# --------------------------------------------------------------------------- #
def biased_acc(y, y_, u):
    g = np.zeros([2, 2]); uc = np.zeros([2, 2])
    for i in range(u.shape[0]):
        j = 1 if u[i] > 0 else 0
        g[int(y[i])][j] += y_[i]
        uc[int(y[i])][j] += 1
    acc = g / uc
    acc[0, :] = 1 - acc[0, :]
    return float(np.min(acc)), float(np.mean(acc)), acc


@torch.no_grad()
def compute_accuracy(model, loader, device):
    preds, ys, zs, correct, n = [], [], [], 0, 0
    for _, features, targets, z1, _ in loader:
        features = features.to(device).float()
        targets = targets.to(device)
        _, probas, _ = model(features)
        p = (probas >= 0.5).int().squeeze()
        correct += (p == targets).sum().item(); n += targets.size(0)
        preds += p.cpu().numpy().tolist()
        ys += targets.cpu().numpy().tolist()
        zs += z1.cpu().numpy().tolist()
    worst, avg, acc = biased_acc(np.array(ys), np.array(preds), np.array(zs))
    return correct / n * 100, worst, avg, acc


def cross_entropy_loss_arc(logits, labels):
    nll = F.log_softmax(logits, dim=-1)
    return (-nll * labels).sum(dim=-1).mean()


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def cluster_features(baseline, feats, device, bs=1024):
    """원본 extract_clusterFeatures 와 동일한 대상: F.normalize(tanh(Linear(512->128)))."""
    baseline.eval()
    out = []
    for i in range(0, len(feats), bs):
        x = torch.from_numpy(feats[i:i + bs]).float().to(device)
        _, _, z = baseline(x)
        out.append(z.cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def baseline_errors(baseline, feats, targets, device, bs=1024):
    """JTT 식 대조군용: bias-amplified baseline 의 train 오분류 마스크."""
    baseline.eval()
    pr = []
    for i in range(0, len(feats), bs):
        x = torch.from_numpy(feats[i:i + bs]).float().to(device)
        _, p, _ = baseline(x)
        pr.append(p.cpu().numpy())
    pred = (np.concatenate(pr) >= 0.5).astype(int)
    return (pred != targets).astype(int)


def compute_margins(labels, targets):
    """margin[i, j] = p(class j | cluster i). 원본과 동일 + 0-division 가드."""
    K = int(np.max(labels)) + 1
    m = np.zeros((K, 2), dtype=np.float32)
    for c in range(K):
        mask = labels == c
        for j in range(2):
            m[c, j] = ((targets == j) & mask).sum()
    s = m.sum(1, keepdims=True)
    empty = (s.squeeze(1) == 0)
    s[s == 0] = 1.0
    norm = m / s
    norm[empty] = 0.5
    return norm


@torch.no_grad()
def baseline_quality(baseline, tr, device, bs=2048):
    """bias 증폭이 제대로 됐는지 점검. (train accuracy, 소수-다수 오분류율 격차)"""
    baseline.eval()
    pr = []
    for i in range(0, len(tr.features), bs):
        x = torch.from_numpy(tr.features[i:i + bs]).float().to(device)
        _, p, _ = baseline(x)
        pr.append(p.cpu().numpy())
    pred = (np.concatenate(pr) >= 0.5).astype(int)
    err = (pred != tr.targets).astype(int)
    g = tr.targets * 2 + tr.bias
    mino = err[(g == 1) | (g == 2)].mean()
    majo = err[(g == 0) | (g == 3)].mean()
    return float((pred == tr.targets).mean()), float(mino - majo)


def margin_separation(labels, targets, bias):
    """진단 지표: 소수 그룹과 다수 그룹이 받는 평균 적용 마진의 차이.
    worst-group accuracy 와 단조 관계를 보인다."""
    g = targets * 2 + bias
    p = compute_margins(labels, targets)
    am = 1.0 - p[labels, targets]
    mino = np.concatenate([am[g == 1], am[g == 2]])
    majo = np.concatenate([am[g == 0], am[g == 3]])
    return float(mino.mean() - majo.mean()), float(np.mean(mino < 0.2))


def run_once(seed, cluster_name, args, device):
    set_seed(seed)

    tr, va, te = WaterBirds('train'), WaterBirds('val'), WaterBirds('test')
    train_loader = DataLoader(tr, batch_size=config.base_batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(va, batch_size=config.base_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(te, batch_size=config.base_batch_size, shuffle=False, num_workers=0)

    baseline = Network(config.model_name, config.num_class, config.mlp_neurons, config.hid_dim)
    baseline.load_state_dict(torch.load(args.ckpt, map_location=device))
    baseline.eval().to(device)

    # ---------------- 클러스터링: train 전체에 대해 1회 ----------------
    t0 = time.time()
    Z = cluster_features(baseline, tr.features, device)
    err = baseline_errors(baseline, tr.features, tr.targets, device) \
        if cluster_name == 'inferred_bias_jtt' else None
    clusterer = get_clusterer(cluster_name, K=args.K, seed=seed, bias=tr.bias,
                              val_feats=va.features, val_bias=va.bias, err=err,
                              val_targets=va.targets, ckpt=args.ckpt)
    labels = clusterer.fit_predict(Z, targets=tr.targets, raw=tr.features).astype(int)
    cluster_time = time.time() - t0

    base_acc, amp_gap = baseline_quality(baseline, tr, device)
    if amp_gap < 0.35 or base_acc > 0.965:
        print(f'  !! baseline 경고: train acc {base_acc*100:.2f}%, 증폭 격차 {amp_gap*100:+.1f}%p. '
              f'bias-amplification 단계를 Table 11 값으로 잘못 학습했을 가능성 '
              f'(정상: train acc 93~95%, 격차 +50%p 이상).', flush=True)

    sep, missed = margin_separation(labels, tr.targets, tr.bias)
    margins_per_sample = torch.from_numpy(
        compute_margins(labels, tr.targets)[labels]).float().to(device)

    # ---------------- 마진 모델 학습 ----------------
    model = NetworkMargin(config.model_name, config.num_class, device, config.std,
                          config.mlp_neurons, config.hid_dim).to(device)
    Opt = torch.optim.Adam if config.opt_m == 'adam' else torch.optim.SGD
    opt = Opt(model.parameters(), lr=config.base_lr, weight_decay=config.weight_decay)

    best_val, best = 0.0, None
    t1 = time.time()
    for ep in range(args.epochs):
        model.train()
        for idx, features, targets_b, _, _ in train_loader:
            features = features.to(device).float()
            targets_b = targets_b.to(device).long()
            one_hot = F.one_hot(targets_b, num_classes=2).float()
            m = margins_per_sample[idx.to(device)]
            logits, _, _, _, _ = model(features, m, s=config.scale)
            cost = cross_entropy_loss_arc(logits, one_hot)
            opt.zero_grad(); cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            opt.step()

        model.eval()
        if args.match_original:
            compute_accuracy(model, train_loader, device)   # 원본의 train 평가 (RNG 소모)
        v_acc, _, _, _ = compute_accuracy(model, valid_loader, device)
        t_acc, t_w, t_a, t_g = compute_accuracy(model, test_loader, device)
        if v_acc > best_val:
            best_val = v_acc
            best = {'epoch': ep, 'val_acc': round(v_acc, 2),
                    'test_worst': round(t_w * 100, 2), 'test_avg': round(t_a * 100, 2),
                    'test_global': round(t_acc, 2),
                    'test_groups': (t_g * 100).round(2).tolist()}
    train_time = time.time() - t1

    best.update({'seed': seed, 'clusterer': cluster_name,
                 'n_clusters': int(len(np.unique(labels))),
                 'baseline_train_acc': round(base_acc * 100, 2),
                 'baseline_amp_gap': round(amp_gap * 100, 2),
                 'margin_separation': round(sep, 4),
                 'minority_missed_frac': round(missed, 4),
                 'cluster_time_s': round(cluster_time, 3),
                 'train_time_s': round(train_time, 1)})
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clusterer', default='kmeans')
    ap.add_argument('--seeds', type=int, nargs='+', default=[2411, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    ap.add_argument('--K', type=int, default=config.K)
    ap.add_argument('--epochs', type=int, default=config.base_epochs)
    ap.add_argument('--ckpt', default=config.basemodel_path)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default=None)
    ap.add_argument('--match-original', action='store_true',
                    help='원본 margin_loss.py 처럼 매 epoch train_loader 도 평가하여 RNG 스트림을 일치시킴')
    args = ap.parse_args()

    runs = []
    for s in args.seeds:
        r = run_once(s, args.clusterer, args, args.device)
        print(f"[{args.clusterer} seed={s}] worst={r['test_worst']:.2f} avg={r['test_avg']:.2f} "
              f"(ep{r['epoch']}, val={r['val_acc']:.2f}, sep={r['margin_separation']:.4f}, "
              f"missed={r['minority_missed_frac']*100:.1f}%, clust={r['cluster_time_s']}s)",
              flush=True)
        runs.append(r)

    w = np.array([r['test_worst'] for r in runs])
    a = np.array([r['test_avg'] for r in runs])
    ddof = 1 if len(runs) > 1 else 0
    summary = {
        'clusterer': args.clusterer, 'K': args.K, 'seeds': args.seeds,
        'worst_mean': round(float(w.mean()), 2), 'worst_std': round(float(w.std(ddof=ddof)), 2),
        'avg_mean': round(float(a.mean()), 2), 'avg_std': round(float(a.std(ddof=ddof)), 2),
        'margin_separation': runs[0]['margin_separation'],
        'minority_missed_frac': runs[0]['minority_missed_frac'],
        'cluster_time_mean_s': round(float(np.mean([r['cluster_time_s'] for r in runs])), 3),
        'ckpt': args.ckpt,
        'embed_dir': config.waterbirds_path,
        'margin_stage_config': {          # 실제로 사용된 값 (논문 Table 11 과 대조할 것)
            'base_lr': config.base_lr, 'weight_decay': config.weight_decay,
            'base_batch_size': config.base_batch_size, 'epochs': args.epochs,
            'scale': config.scale, 'std': config.std, 'K': args.K, 'opt_m': config.opt_m,
        },
        'paper_table11_waterbirds_resnet18': {
            'base_lr': 0.01, 'weight_decay': 0.01, 'base_batch_size': 64,
            'epochs': 100, 'scale': 8, 'std': 0.2, 'K': 6, 'opt_m': 'adam',
        },
        'runs': runs,
    }
    print(f"\n==> {args.clusterer}: worst {summary['worst_mean']} ± {summary['worst_std']} | "
          f"avg {summary['avg_mean']} ± {summary['avg_std']}")
    os.makedirs('./analysis', exist_ok=True)
    out = args.out or f'./analysis/caml_{args.clusterer}_K{args.K}.json'
    json.dump(summary, open(out, 'w'), indent=2)
    print(f"    -> {out}")


if __name__ == '__main__':
    main()
