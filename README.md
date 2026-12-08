# DR & AMP: 소수 그룹 추론을 통한 블랙박스 특징 추출기 편향 완화 기법(CM) 개선

본 저장소는 **건국대학교 컴퓨터공학부 졸업프로젝트2 (2026-2)** 결과물입니다.

- **팀명:** C4 (3팀)
- **지도교수:** 홍상우 교수님

| 학번 | 이름 | GitHub |
|------|------|--------|
| 202014177 | 김건우 | [@GanoKim](https://github.com/GanoKim) |
| 202011305 | 변윤제 | [@byunyunje](https://github.com/byunyunje) |
| 202111871 | 손유성 | [@yusung-053](https://github.com/yusung-053) |
| 202315319 | 정준형 | [@JeongJunhyeong](https://github.com/JeongJunhyeong) |

---

## 논문 요약

NeurIPS 2024 논문 **"Mitigating Biases in Blackbox Feature Extractors for Image Classification Tasks"** 의
CM(Cluster-based adaptive Margin loss)에서 **K-means clustering 단계를 DR & AMP 기반 소수 그룹 추론으로 교체**했습니다.

원 논문의 CM은 편향 증폭 모델의 특징을 K-means로 묶고, 클러스터별 클래스 비율로 마진을 정해 소수 그룹 샘플에 큰 마진을 주는 방식입니다. 그런데 K-means 클러스터가 실제 소수 그룹을 잘 분리하지 못해, 소수 그룹 샘플의 약 35%가 마진을 제대로 받지 못하고 시드에 따라 결과 편차가 컸습니다.

- **DR (Density Ratio):** train set과 그룹 균형 val의 분포 차이(밀도비)로 train에서 드문 **소수 그룹 후보를 탐색**
- **AMP (Amplification Model Probability):** bias amplification model이 정답 class에 준 확률로 **후보를 필터링**
- 두 신호를 **AND로 결합**해 pseudo-bias label을 만들고 CM pipeline에 적용

bias 라벨은 사용하지 않고, 원 논문 CM과 같이 val의 target 라벨만 사용합니다.

### 주요 기능

| 파일 | 기능 |
|------|------|
| `clusterers.py` | 소수 그룹 추론 백엔드. `DensityRatio`(DR), `DensityRatioAmp`(DR & AMP, 제안 방법), 원 논문 K-means와 대조군을 `--clusterer` 옵션으로 교체 |
| `run_caml.py` | 마진 손실 학습 → val 기준 모델 선택 → test worst-group / average accuracy 평가를 여러 시드로 반복하고 결과를 `analysis/*.json` 으로 저장 |
| `extract_features.py` | Waterbirds 이미지를 사전학습 특징 추출기(ResNet-18)에 통과시켜 임베딩을 `data/embeddings/` 에 저장 |

DR은 클래스별 train vs. val 로지스틱 회귀 도메인 분류기(5-fold 교차적합, 사전확률 보정)로 밀도비를 추정하고, AMP는 이미 학습된 편향 증폭 모델을 forward만 하므로 추가 학습이 없습니다. 두 점수의 임계값은 클래스별 1D GMM으로 라벨 없이 자동 결정합니다.

---

## 추천 HW 사양

(사용한 GPU / CPU 환경)

- **OS:** Windows 10/11 + WSL2 (Ubuntu) 또는 Linux
- **Python:** 3.7.11(requirements.txt 참고)
- **CPU:** AMD 7800X3D
- **GPU:** NVIDIA RTX 4070 Ti 12GB
- **RAM:** DDR5 4800MHz 32GB

---

## Dataset

**Waterbirds** 데이터셋을 사용합니다. ([WILDS](https://wilds.stanford.edu/datasets/) 제공)

- **원본 이미지 (참고):** https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz (2026/12/8 현재 링크 접속 안됨.)
- **대체 다운로드 링크 (참고):** https://huggingface.co/datasets/grodino/waterbirds

임베딩 추출 결과는 저장소에 포함되어 있으므로, **실험만 재현할 때는 원본 이미지가 필요 없습니다.**

```
data/embeddings/
├── waterbirds_resnet18_embeddings/               # train / test 임베딩
│   └── {train,test}_{feats,targets,bias}.npy
└── waterbirds_resnet18_val_balanced_embeddings/  # group-balanced val (4그룹 × 133장)
    └── val_{feats,targets,bias}.npy
```

---

## 프로젝트 구조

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

## 실행 방법

### 1. 환경 구축

Python 및 라이브러리 관리를 위해 [Pixi](https://pixi.sh)를 사용합니다. (Windows는 WSL2 Ubuntu 터미널에서 실행)

```bash
# Pixi 설치
curl -fsSL https://pixi.sh/install.sh | bash
source ~/.bashrc

# 저장소 클론 및 패키지 설치
git clone https://github.com/byunyunje/grad_project.git
cd grad_project
pixi install
```

### 2. 실험

```bash
# 원 논문 CM (k-means)
pixi run python run_caml.py --clusterer kmeans      --seeds 2411 1 2 3 4 5 6 7 8 9

# DR 단독 (ablation)
pixi run python run_caml.py --clusterer dr          --seeds 2411 1 2 3 4 5 6 7 8 9

# 제안 방법: DR & AMP
pixi run python run_caml.py --clusterer dr_and_amp  --seeds 2411 1 2 3 4 5 6 7 8 9

# 참고: val bias 라벨 사용 (가정 위반, 목표치)
pixi run python run_caml.py --clusterer val_bias_lr --seeds 2411 1 2 3 4 5 6 7 8 9
```

결과는 `analysis/caml_{clusterer}_K6.json` 에 저장됩니다.

---

## 측정 결과

| 방법 | worst-group acc. |
|---|---|
| CM (원 논문) | 78.75% |
| DR & AMP (제안) | **84.60%** |

Waterbirds + ResNet-18, GPU, seed 10개 평균

---

## 출처 및 인용

본 프로젝트는 아래 논문의 코드를 기반으로 개선 및 연구를 진행했습니다.

- **원본 논문:** A. Basu, S. S. Mallick, R. V. Babu. *Mitigating Biases in Blackbox Feature Extractors for Image Classification Tasks.* NeurIPS 2024.
- **원본 코드:** https://github.com/abhipsabasu/blackbox_bias_mitigation
- **밀도비 추정 기법:** S. Bickel, M. Brückner, T. Scheffer. *Discriminative Learning for Differing Training and Test Distributions.* ICML 2007.

`utils/`, `models/`, `margin_loss.py`는 원본 코드입니다. 단, `utils/config.py`는 하이퍼파라미터를 바꾸기 쉽도록 구조를 일부 수정했습니다. `clusterers.py`, `run_caml.py`, `extract_features.py`는 팀에서 작성했습니다.
