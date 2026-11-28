# KoMaP 2026 — 알루미늄 합금 미세조직 4상 분할 (최종 제출 모델 lite13)

**고탄성 알루미늄 합금 이미지 상 분할 인공지능 모델 개발 대회** 최종 제출 모델의 소스 코드입니다.
광학 현미경 이미지의 각 픽셀을 **Al₃Ni, Primary Si, Al, Eutectic Si** 네 상으로 분할합니다.

| 항목 | 값 |
|---|---|
| 모델 | lite13: R 7개 + E 5개 + F 1개, 총 13개 모델 결합 |
| 검증용(valid) 20장 image mIoU | **80.779378%** |
| 지표 | 이미지마다 4상 IoU 평균 → 20장 평균. 정답·예측 모두 없는 상은 IoU 0 |
| 개발 환경 | Ubuntu, NVIDIA GPU 16GB 1장, conda, Python 3.10, PyTorch 2.8 + CUDA 12.8 |

결합 비율과 후처리 설정은 valid 20장에서 골랐으므로, valid 점수는 독립적인 test 성능이 아닙니다.

## 모델 구조

```mermaid
flowchart LR
    A[광학 현미경 이미지] --> R[R: 7개 모델 상별 결합]
    A --> E[E: 5개 전문가 모델]
    R --> P[후처리]
    P --> M[Al₃Ni·Al 덮어쓰기]
    E --> M
    M --> F[F: CNN 보정]
    F --> O[4상 분할 마스크]
```

| 단계 | 구성 | 역할 |
|---|---|---|
| R | ResNet34 2개, EfficientNet-B4 4개, HRNet-W48 1개 | 상별 확률 결합과 후처리 |
| E | EfficientNet-B4 2개, HRNet-W48 3개 | Al₃Ni·Al 예측 보완 |
| F | 3층 CNN 1개 | E 단계에서 잘못 바뀐 Al 픽셀 되돌림 |

| 번호 | 모델 | 역할 |
|---|---|---|
| R1 | ResNet34 고해상도, 예측 시 이미지별 적응(TENT) | 시작 확률, Eutectic Si 보조 |
| R2 | ResNet34 원본 해상도 | Eutectic Si 보조 |
| R3 | EfficientNet-B4 3배 확대 (fold 2) | Al₃Ni(R4~R6과 분담)·Al 보조 |
| R4~R6 | EfficientNet-B4 가로 4000 (fold 1·3·4 평균) | Al₃Ni·Primary Si |
| R7 | HRNet-W48 드문 상 가중 | Al·Eutectic Si·Primary Si |
| E1~E2 | EfficientNet-B4 BN 고정 추가 학습 (fold 1·3) | E 결합 40% |
| E3 | HRNet-W48 세 밝기 입력(zcdf) | E4와 평균해 E 결합 42% |
| E4 | HRNet-W48 가로 폭 정규화 (fold 4) | E3와 평균 |
| E5 | HRNet-W48 가로 폭 정규화 (train 70장 전체) | E 결합 18% |
| F | 3층 CNN 보정기 (E의 OOF 예측으로 학습) | Al 픽셀 보정 |

- R 상별 결합 비율: `inference/config/r_config.yaml`
- E 결합 비율: `inference/config/predict_config.json`
- fold: train 70장을 시편(A번호) 단위로 4묶음 고정 분할 (`training/e_models/config/group_folds.json`)

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `run_retrain.sh` | train 70장으로 13개 모델 전체 학습 → valid 채점 → test 마스크 생성 |
| `run_predict.sh` | 학습된 모델로 이미지 폴더 예측 |
| `environment.yml` | conda 환경 |
| `inference/` | 예측 코드: 전체 실행(`predict.py`), R 결합(`r/`), E 예측(`e/`), F 보정(`f/`), 설정(`config/`), 학습 설정 기록(`weight_metadata/`) |
| `training/` | 학습 코드: R 모델(`r_models/`), E 모델(`e_models/`), F 보정기(`f_refiner/`) |
| `tools/` | E3 입력 변환(`make_zcdf_png.py`), 채점(`score_masks.py`) |
| `data/` | 대회 데이터 위치 (저장소에는 미포함, [`data/README.md`](data/README.md) 참고) |

## 실행

```bash
conda env create -f environment.yml && conda activate komap

# 1) 대회 데이터를 data/{train,valid,test}/ 에 배치 (data/README.md)
# 2) 전체 학습 + valid 채점 + test 예측
bash run_retrain.sh 0            # GPU 1장
bash run_retrain.sh 0,1,2,3      # 여러 GPU에 독립 학습 묶음을 나눠 병렬 실행
```

- 결과는 `runs/retrain/`에 쌓이며, 다시 실행하면 끝난 단계는 건너뜁니다. 로그는 `runs/retrain/logs/`.
  - valid 채점: `runs/retrain/pred_valid/metrics.json`
  - test 마스크: `runs/retrain/pred_test/fusion/predicted_masks/`
- 첫 실행 때 ImageNet 사전학습 백본(ResNet34, EfficientNet-B4, HRNet-W48)을 내려받습니다.
- 학습 시간: RTX 5080(16GB) 1장 기준 약 14시간.
- 흐름 점검: `SMOKE=1 DATA=<폴더> bash run_retrain.sh 0` — 반복 수를 아주 작게 줄여 끝까지 도는지만 확인합니다(fold마다 1장 이상이면 됨).

학습이 끝난 뒤 다른 이미지 폴더를 예측하려면:

```bash
ALLOW_RETRAINED=1 bash run_predict.sh runs/retrain/model/weights data/test/images out/test 0
python tools/score_masks.py --labels out/valid/fusion/predicted_labels --gt data/valid/masks --output out/valid/metrics.json  # valid 채점 시
```

- 출력: `OUT/fusion/predicted_masks/`(색 마스크), `OUT/fusion/predicted_labels/`(0~3 라벨). 출력 폴더가 이미 있으면 멈춥니다.
- 입력 파일명은 `*_image.png`, 마스크는 `_image`를 `_mask`로 바꾼 이름으로 저장됩니다.
- 마스크 색상(RGB): Al₃Ni (25,76,153), Primary Si (76,178,76), Al (153,127,76), Eutectic Si (204,204,204)

## 학습 구성

| 번호 | 학습 코드 (`training/…`) | 학습 데이터 | 시드 |
|---|---|---|---|
| R1 | `r_models/resnet/`: ResNet34 기본 학습부터 7단계 이어 학습, 마지막 `pairwise_margin_finetune.py` | train 70장 | 42 (ASPP 768 단계만 123) |
| R2 | 같은 폴더: R1 중간 모델에서 6단계 이어 학습, 마지막 `highres_scale_finetune.py` | train 70장 | 단계별 2028·239·242·257·269 |
| R3 | `r_models/b4/train_ema.py` | fold 2 학습분 | 3456 |
| R4~R6 | `e_models/b4/train.py` | 각 fold 학습분 | 0 |
| R7 | `r_models/hrnet/train.py` (기본 HRNet에서 12 epoch 추가) | train 70장 | 0, 347 |
| E1~E2 | `e_models/b4_bnfreeze/train_bnfreeze.py` (R4~R6 fold 모델에서 2,000 step) | 각 fold 학습분 | 819349 |
| E3 | `r_models/hrnet/train.py` (25 epoch, 입력은 `tools/make_zcdf_png.py`) | train 70장 | 414 |
| E4 | `e_models/hrnet/train.py` | fold 4 학습분 | 1 |
| E5 | 같은 코드 | train 70장 | 5 |
| F | `f_refiner/build_features.py` → `train_refiner.py` | E의 train 70장 OOF 예측 | 81349 |

F는 학습에 쓰지 않은 fold 모델의 예측(OOF)으로 학습하므로, EfficientNet-B4 가로 4000 fold 1~4와 HRNet seed 1·2 fold 1~4를 모두 학습하고 최종 예측에는 위 13개만 씁니다.

## 재현 범위

- 같은 코드·시드라도 GPU 연산 비결정성 때문에 결과가 비트 단위로 같아지지 않으며, 재학습 시 valid 점수가 80.779378%와 다를 수 있습니다. 결합 비율·후처리 설정은 고정입니다.
- R1·R2의 ResNet34 이어 학습은 단계마다 valid 점수로 best를 고릅니다(학습 자체에는 valid 미사용). 나머지 모델은 마지막 체크포인트를 씁니다.
- 확인한 것: train 4장(fold마다 1장)으로 `SMOKE=1 bash run_retrain.sh 0`을 실행해 13개 학습 → F 학습 → valid 채점 → test 마스크 생성까지 오류 없이 끝났습니다.

## 팀

충남대학교 인공지능학과 KoMaP 팀
