"""
CM(Cluster-based adaptive Margin loss) 용 교체 가능한 클러스터링 백엔드.

레포 루트에 그대로 두면 된다 (run_caml.py 와 같은 위치).
기존 파일(utils/*, models/*)은 수정하지 않는다.

사용:
    from clusterers import get_clusterer
    labels = get_clusterer('dr_and_amp', val_feats=..., val_targets=..., ckpt=...).fit_predict(Z, targets, raw)

주요 옵션:
    'kmeans'        원 논문 CM (k-means, K=6)
    'dr'            밀도비(DR) 단독 — bias 라벨 미사용 (ablation)
    'dr_and_amp'    제안 방법: DR ∧ 편향 증폭 모델 확률(AMP) — bias 라벨 미사용
    'val_bias_lr'   참고(reference): val 의 bias 라벨을 사용하므로 논문 가정 위반
"""
import numpy as np
from sklearn.cluster import (KMeans, AgglomerativeClustering, SpectralClustering,
                             BisectingKMeans)
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize


class _Base:
    def fit_predict(self, Z, targets=None, raw=None):
        raise NotImplementedError


class SK(_Base):
    """sklearn 스타일 래퍼."""
    def __init__(self, fn):
        self.fn = fn

    def fit_predict(self, Z, targets=None, raw=None):
        return np.asarray(self.fn(Z)).astype(int)


# --------------------------------------------------------------------------- #
# 참고(reference): val 의 bias 라벨 사용 — 논문 가정("no knowledge of the bias
# attribute") 위반. 목표치 비교용으로만 사용한다.
# --------------------------------------------------------------------------- #
class ValBiasLR(_Base):
    """val 세트의 bias 라벨로 학습한 선형 분류기의 예측을 클러스터로 사용."""

    def __init__(self, val_feats, val_bias, C=0.01, sub=1, use_raw=True, seed=0):
        self.vf = np.asarray(val_feats, dtype=np.float32)
        self.vb = np.asarray(val_bias).astype(int)
        self.C, self.sub, self.use_raw, self.seed = C, sub, use_raw, seed

    def fit_predict(self, Z, targets=None, raw=None):
        X = raw if (self.use_raw and raw is not None) else Z
        X = np.asarray(X, dtype=np.float32)
        lr = LogisticRegression(C=self.C, max_iter=3000).fit(self.vf, self.vb)
        pb = lr.predict(X).astype(int)
        if self.sub <= 1:
            return pb
        out = np.zeros(len(X), dtype=int)
        for c in (0, 1):
            m = pb == c
            if m.sum() >= self.sub:
                out[m] = c * self.sub + KMeans(self.sub, random_state=self.seed,
                                               n_init=10).fit_predict(Z[m])
            else:
                out[m] = c * self.sub
        return out


# --------------------------------------------------------------------------- #
# 진단·대조군
# --------------------------------------------------------------------------- #
class RandomClusters(_Base):
    """하한 대조군: 피처를 전혀 보지 않고 무작위 배정."""
    def __init__(self, K, seed=0):
        self.K, self.seed = K, seed

    def fit_predict(self, Z, targets=None, raw=None):
        return np.random.default_rng(self.seed).integers(0, self.K, len(Z))


class OracleBias(_Base):
    """천장 대조군: 정답 bias 라벨을 그대로 클러스터로 사용. 실제 기법이 아니다."""
    def __init__(self, bias):
        self.bias = np.asarray(bias).astype(int)

    def fit_predict(self, Z, targets=None, raw=None):
        return self.bias


class OracleGroup(_Base):
    """대조군: 정답 (target, bias) 4 그룹. 각 그룹이 클래스-순수하므로 마진이 전부
    0 이 되어 퇴화한다 — '마진 없음' 바닥으로만 의미가 있다."""
    def __init__(self, bias):
        self.bias = np.asarray(bias).astype(int)

    def fit_predict(self, Z, targets=None, raw=None):
        return (np.asarray(targets).astype(int) * 2 + self.bias).astype(int)


class InferredBiasJTT(_Base):
    """대조군: bias-amplified baseline 의 오분류로 bias 역추정 (target XOR error)."""
    def __init__(self, err):
        self.err = np.asarray(err).astype(int)

    def fit_predict(self, Z, targets=None, raw=None):
        return (np.asarray(targets).astype(int) ^ self.err).astype(int)


class SphericalKMeans(_Base):
    def __init__(self, K, seed=0, iters=100):
        self.K, self.seed, self.iters = K, seed, iters

    def fit_predict(self, Z, targets=None, raw=None):
        X = normalize(Z)
        rng = np.random.default_rng(self.seed)
        C = normalize(X[rng.choice(len(X), self.K, replace=False)])
        lab = np.full(len(X), -1)
        for _ in range(self.iters):
            new = (X @ C.T).argmax(1)
            if (new == lab).all():
                break
            lab = new
            for j in range(self.K):
                m = lab == j
                C[j] = normalize(X[m].mean(0, keepdims=True))[0] if m.sum() \
                    else X[rng.integers(len(X))]
        return lab


class EqualWidth1D(_Base):
    """Z 가 사실상 1차원(PC1 96%)이므로 PC1 을 등간격 구간으로 자른다."""
    def __init__(self, K):
        self.K = K

    def fit_predict(self, Z, targets=None, raw=None):
        s = PCA(n_components=1).fit_transform(Z).ravel()
        edges = np.linspace(s.min(), s.max(), self.K + 1)
        return np.clip(np.digitize(s, edges[1:-1]), 0, self.K - 1)


# --------------------------------------------------------------------------- #
# 제안 방법: DR(밀도비) ∧ AMP(편향 증폭 모델 확률) — bias 라벨 미사용
#   python run_caml.py --clusterer dr          --seeds 2411 1 2 3 4 5 6 7 8 9
#   python run_caml.py --clusterer dr_and_amp  --seeds 2411 1 2 3 4 5 6 7 8 9
# --------------------------------------------------------------------------- #
DR_C = 3e-4          # 도메인(train vs val) 분류 held-out log-loss 로 사전 선택 (bias 라벨 불필요)


def _gmm_split(score, targets, high_is_minor):
    """클래스별 1D 2-성분 GMM 으로 라벨 없이 임계값 결정."""
    mh = np.zeros(len(targets), bool)
    for y in (0, 1):
        s = score[targets == y].reshape(-1, 1)
        g = GaussianMixture(2, random_state=0).fit(s)
        comp = np.argmax(g.means_.ravel()) if high_is_minor else np.argmin(g.means_.ravel())
        mh[targets == y] = g.predict(s) == comp
    return mh


class DensityRatio(_Base):
    """클래스별 train vs (group-balanced) val 도메인 분류기 → log p_val(x)/p_train(x).
    val 은 그룹 균형이므로 train 에서 드문 소수 그룹 샘플일수록 점수가 높다.
    val 의 target 라벨만 사용하고 bias 라벨은 사용하지 않는다 (논문 CM 과 같은 가정)."""
    def __init__(self, val_feats, val_targets, C=DR_C, seed=0, ckpt=None):
        self.vf = np.asarray(val_feats, np.float32)
        self.vy = np.asarray(val_targets).astype(int)
        self.C, self.seed, self.ckpt = C, seed, ckpt

    def score(self, raw, targets):
        s_all = np.zeros(len(targets))
        for y in (0, 1):
            A, B = raw[targets == y], self.vf[self.vy == y]
            sc = StandardScaler().fit(np.vstack([A, B]))
            A, B = sc.transform(A), sc.transform(B)
            s = np.zeros(len(A))
            # train 샘플은 5-fold 교차적합 (자기 자신을 학습한 분류기로 점수 매기지 않음)
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=self.seed).split(A, np.zeros(len(A))):
                lr = LogisticRegression(C=self.C, max_iter=3000).fit(
                    np.vstack([A[tr], B]), np.r_[np.zeros(len(tr)), np.ones(len(B))])
                s[te] = lr.decision_function(A[te]) + np.log(len(tr) / len(B))   # 사전확률 보정
            s_all[targets == y] = s
        return s_all

    def fit_predict(self, Z, targets=None, raw=None):
        t = np.asarray(targets).astype(int)
        minor = _gmm_split(self.score(np.asarray(raw, np.float32), t), t, high_is_minor=True)
        return np.where(minor, 1 - t, t)          # pseudo-bias = target XOR 추정 소수 → 2 클러스터


class DensityRatioAmp(DensityRatio):
    """DR ∧ AMP: DR 후보 중 편향 증폭 모델이 정답 클래스에 낮은 확률을 준 샘플만 소수로 판정.
    편향 증폭 모델(ckpt)은 불러와 forward 만 수행한다 (추가 학습·증폭 없음)."""
    def fit_predict(self, Z, targets=None, raw=None):
        import torch
        from models.basemodel import Network
        import utils.config as config
        t = np.asarray(targets).astype(int)
        minor = _gmm_split(self.score(np.asarray(raw, np.float32), t), t, high_is_minor=True)
        net = Network(config.model_name, config.num_class, config.mlp_neurons, config.hid_dim)
        net.load_state_dict(torch.load(self.ckpt, map_location='cpu')); net.eval()
        with torch.no_grad():
            p1 = net(torch.from_numpy(np.asarray(raw, np.float32)))[1].numpy()
        pcorr = np.where(t == 1, p1, 1 - p1)                 # 증폭 모델의 정답 클래스 확률
        minor &= _gmm_split(pcorr, t, high_is_minor=False)   # 낮은 쪽 = 소수 후보 정제
        return np.where(minor, 1 - t, t)


# --------------------------------------------------------------------------- #
def get_clusterer(name, K=6, seed=0, bias=None, val_feats=None, val_bias=None, err=None,
                  val_targets=None, ckpt=None):
    """name 예시:
         'kmeans'            원 논문 CM
         'dr'                DR 단독 (ablation)
         'dr_and_amp'        제안 방법
         'val_bias_lr'       참고: val bias 라벨 사용 (논문 가정 위반)
         'val_bias_lr_x3'    참고 + 각 bias 안에서 3분할 (K=6)
         'oracle_bias'       천장 대조군 (정답 bias 라벨)
         'random'            하한 대조군
    """
    n = name.lower()

    if n == 'dr_and_amp':
        if val_feats is None or val_targets is None or ckpt is None:
            raise ValueError("dr_and_amp 에는 val_feats / val_targets / ckpt 가 필요합니다")
        return DensityRatioAmp(val_feats, val_targets, seed=seed, ckpt=ckpt)
    if n == 'dr':
        if val_feats is None or val_targets is None:
            raise ValueError("dr 에는 val_feats / val_targets 가 필요합니다")
        return DensityRatio(val_feats, val_targets, seed=seed, ckpt=ckpt)

    if n.startswith('val_bias_lr'):
        if val_feats is None or val_bias is None:
            raise ValueError("val_bias_lr 에는 val_feats / val_bias 가 필요합니다")
        sub = int(n.split('_x')[1]) if '_x' in n else 1
        return ValBiasLR(val_feats, val_bias, C=0.01, sub=sub, seed=seed)

    if n == 'random':
        return RandomClusters(K, seed)
    if n == 'oracle_bias':
        return OracleBias(bias)
    if n == 'oracle_group':
        return OracleGroup(bias)
    if n == 'inferred_bias_jtt':
        return InferredBiasJTT(err)

    if n == 'kmeans':
        return SK(lambda Z: KMeans(n_clusters=K, random_state=seed, n_init=10).fit_predict(Z))
    if n == 'kmeans_fixed0':          # 논문 원 코드: seed 와 무관하게 random_state=0
        return SK(lambda Z: KMeans(n_clusters=K, random_state=0, n_init=10).fit_predict(Z))
    if n == 'spherical_kmeans':
        return SphericalKMeans(K, seed)
    if n == 'bisecting_kmeans':
        return SK(lambda Z: BisectingKMeans(n_clusters=K, random_state=seed).fit_predict(Z))
    if n == 'equal_width_1d':
        return EqualWidth1D(K)
    if n == 'gmm_full':
        return SK(lambda Z: GaussianMixture(K, covariance_type='full', reg_covar=1e-4,
                                            random_state=seed, n_init=3).fit_predict(Z))
    if n == 'gmm_diag':
        return SK(lambda Z: GaussianMixture(K, covariance_type='diag', reg_covar=1e-6,
                                            random_state=seed, n_init=3).fit_predict(Z))
    if n == 'gmm_tied':
        return SK(lambda Z: GaussianMixture(K, covariance_type='tied', reg_covar=1e-6,
                                            random_state=seed, n_init=3).fit_predict(Z))
    if n == 'agglo_ward':
        return SK(lambda Z: AgglomerativeClustering(n_clusters=K, linkage='ward').fit_predict(Z))
    if n == 'agglo_complete_cos':
        return SK(lambda Z: AgglomerativeClustering(n_clusters=K, linkage='complete',
                                                    metric='cosine').fit_predict(Z))
    if n == 'spectral_knn':
        return SK(lambda Z: SpectralClustering(n_clusters=K, affinity='nearest_neighbors',
                                               n_neighbors=15, random_state=seed).fit_predict(Z))
    raise ValueError(f'unknown clusterer: {name}')
