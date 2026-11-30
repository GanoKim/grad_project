# 🎓 졸업 프로젝트: 밀도비 추정 & 편향 증폭 모델을 사용하여 소수 그룹 추론을 통한 블랙박스 특징 추출기 편향 완화 기법(CM) 개선

이 프로젝트는 **Mitigating biases in blackbox feature extractors for image classification tasks** 논문의 문제점을 인식하고, 문제가 되는 코드를 수정하는 **4인 팀 프로젝트**입니다.

---

## 📌 개요

| 항목 | 내용 |
|------|------|
| **기간** | 2026.03 ~ 2026.12 (2학기) |
| **목표** | 블랙박스 모델의 편향성 완화 및 공정성 및 신뢰성 향상 |
| **팀 구성** | 4인 |

---

## 📚 출처 및 인용 (Reference)

본 프로젝트는 아래 논문의 코드를 기반으로 개선 및 연구를 진행하고 있습니다.

- **원본 논문:** A. Basu, S. S. Mallick, R. V. Babu. *Mitigating Biases in Blackbox Feature Extractors for Image Classification Tasks.* NeurIPS 2024.
- **원본 코드:** https://github.com/abhipsabasu/blackbox_bias_mitigation
- **밀도비 추정 기법:** S. Bickel, M. Brückner, T. Scheffer. *Discriminative Learning for Differing Training and Test Distributions.* ICML 2007.

`utils/`, `models/`, `margin_loss.py`는 원본 코드입니다. 단, `utils/config.py`는 하이퍼파라미터를 바꾸기 쉽도록 구조를 일부 수정했습니다. `clusterers.py`, `run_caml.py`, `extract_features.py`는 팀에서 작성했습니다.

---

## 🛠️ 개발 환경 구축 가이드 (초기 세팅)

팀원들은 아래 순서대로 환경을 구축해 주세요. **(Windows 10/11 기준)**

### 1. WSL2 및 Ubuntu 설치

Windows에서 리눅스 환경을 사용하기 위해 설치합니다.

1. **터미널(PowerShell)** 을 관리자 권한으로 실행
2. 아래 명령어 입력 후 재부팅
```powershell
wsl --install
```

3. 설치된 **Ubuntu** 를 실행하여 사용자 계정(`ID/PW`) 생성

---

### 2. VS Code 연동

1. [VS Code](https://code.visualstudio.com/) 설치 후 **WSL** 확장 프로그램(Microsoft 제작) 설치
2. Ubuntu 터미널에서 프로젝트 폴더로 이동 후 아래 명령어 입력
```bash
code .
```

---

### 3. Pixi (패키지 매니저) 설치

Python 및 라이브러리 관리를 위해 `pixi`를 사용합니다. Ubuntu 터미널에서 실행하세요.
```bash
curl -fsSL https://pixi.sh/install.sh | bash

# 설치 후 터미널을 껐다 켜거나 아래 명령어 실행
source ~/.bashrc
```

---

### 4. GitHub 저장소 클론

Ubuntu 터미널에서 아래 명령어를 순서대로 실행하세요.
```bash
# 1. 프로젝트를 저장할 디렉토리로 이동 (예시)
cd ~

# 2. 저장소 클론
git clone https://github.com/byunyunje/grad_project.git

# 3. 프로젝트 폴더로 이동
cd grad_project
```

> **참고:** 클론 후 `git remote -v` 명령어로 원격 저장소가 정상 연결됐는지 확인할 수 있습니다.

---

## 📁 프로젝트 폴더 구조
```
grad_project/
├── analysis/                           # 실험 결과 (run_caml.py 출력)
│   ├── caml_kmeans_K6.json             #   원 논문 CM
│   ├── caml_dr_K6.json                 #   DR 단독
│   ├── caml_dr_and_amp_K6.json         #   제안 방법 (DR & AMP)
│   └── caml_val_bias_lr_K6.json        #   참고 (bias 라벨 사용)
├── data/
│   └── embeddings/
│       ├── waterbirds_resnet18_embeddings/               # train / test 임베딩
│       │   └── {train,test}_{feats,targets,bias}.npy
│       └── waterbirds_resnet18_val_balanced_embeddings/  # group-balanced val (4그룹 × 133장)
│           └── val_{feats,targets,bias}.npy
├── models/
│   └── basemodel.py                    # Network(편향 증폭 모델), NetworkMargin(마진 모델)
├── new_models/
│   └── basemodel_resnet18.pth          # 1단계 편향 증폭 모델 (실험 기본 체크포인트)
├── utils/
│   ├── clustering.py
│   ├── config.py                       # 경로 · 하이퍼파라미터 (논문 Table 11, 팀 수정)
│   ├── dataset.py                      # 임베딩 로더
│   └── utils.py
├── clusterers.py                       # 클러스터링 백엔드: kmeans / dr / dr_and_amp / val_bias_lr (팀 작성)
├── run_caml.py                         # 마진 학습 + 모델 선택 + 평가, 결과 JSON 저장 (팀 작성)
├── extract_features.py                 # 이미지 → 512차원 임베딩 추출 (팀 작성)
├── margin_loss.py                      # 원본 학습 코드
├── pixi.lock                           # Pixi 패키지 잠금 파일
├── pixi.toml                           # Pixi 환경 설정
├── requirements.txt                    # 패키지 의존성 목록
├── 명령어.txt                           # 자주 쓰는 실행 명령어
├── .gitattributes
├── .gitignore
└── README.md
```

---

## 🚀 실행 방법 (How to Run)
```bash
# 패키지 환경 설치
pixi install

# 원 논문 CM (k-means)
pixi run python run_caml.py --clusterer kmeans      --seeds 2411 1 2 3 4 5 6 7 8 9

# DR 단독 (ablation)
pixi run python run_caml.py --clusterer dr          --seeds 2411 1 2 3 4 5 6 7 8 9

# 제안 방법: DR & AMP
pixi run python run_caml.py --clusterer dr_and_amp  --seeds 2411 1 2 3 4 5 6 7 8 9

# 참고: val bias 라벨 사용 (가정 위반, 목표치)
pixi run python run_caml.py --clusterer val_bias_lr --seeds 2411 1 2 3 4 5 6 7 8 9
```

> 이외에도 명령어가 많으니 https://github.com/abhipsabasu/blackbox_bias_mitigation 를 참고해주세요.

---
