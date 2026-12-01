# Brain Tumor MRI Classification / 뇌종양 MRI 분류

교수자가 제공한 뇌 MRI 데이터를 신경교종, 수막종, 종양 없음, 뇌하수체 종양의 4개 클래스로 분류한다. 과제 명세에 따라 합성곱층 12개와 완전연결층 2개로 구성한 14층 CNN을 사용한다.

후보 A·B·C를 검증 정확도로 비교해 C를 선정했으며, 최종 테스트 모델은 C다. **과제 보고서는 [REPORT.md](REPORT.md)** 하나에 데이터 탐색부터 테스트 평가, 검증–테스트 격차 분석까지 정리했다. 세부 자료로 [후보별 검증·테스트 결과](improvement/RESULTS.md), [실험 설계](improvement/RESEARCH.md), [기준 모델 A·B 비교](results/REPORT.md)가 있다.

| 모델 | 검증 정확도 | 테스트 정확도 | 테스트 macro-F1 |
|---|---:|---:|---:|
| C | 92.81% (400/431) | 69.29% (273/394) | 65.87% |

## Model architecture / 모델 구조

```mermaid
flowchart TD
    input["MRI input / 입력 영상<br/>3 × 128 × 128"]
    block1["Block 1 · conv layers 1–3<br/>32 channels · MaxPool → 32 × 64 × 64"]
    block2["Block 2 · conv layers 4–6<br/>64 channels · MaxPool → 64 × 32 × 32"]
    block3["Block 3 · conv layers 7–9<br/>128 channels · MaxPool → 128 × 16 × 16"]
    block4["Block 4 · conv layers 10–12<br/>256 channels · MaxPool → 256 × 8 × 8"]
    flat["Flatten → 16,384 features<br/>Dropout 0.5"]
    fc["Layer 13 · Linear → 256 features<br/>BatchNorm1d → ReLU → Dropout 0.5"]
    logits["Layer 14 · Linear → 4 logits"]
    probabilities["Softmax at inference / 추론<br/>4 class probabilities"]
    input --> block1 --> block2 --> block3 --> block4 --> flat --> fc --> logits --> probabilities
```

Shapes are shown as channels × height × width. Each convolutional block repeats **3 × 3 Conv → BatchNorm2d → ReLU** three times with stride 1 and padding 1. A **2 × 2 max pool** with stride 2 halves the spatial dimensions at the end of each block. The 14 numbered layers comprise 12 convolutions and 2 linear layers. Cross-entropy consumes the four logits during training. The model has **6,153,380 trainable parameters**.

도식의 크기는 채널 × 높이 × 너비 순서다. 각 블록에서 **3 × 3 합성곱 → BatchNorm2d → ReLU**를 세 번 적용한다. 합성곱의 stride는 1, padding은 1이다. 각 블록 끝의 **2 × 2 최대 풀링**은 높이와 너비를 절반으로 줄인다. 14층은 합성곱 12층과 완전연결 2층으로 센다. 학습 시에는 클래스 점수 4개로 교차 엔트로피를 계산하고, 추론 시에는 softmax로 확률을 구한다. 학습 가능 파라미터는 **6,153,380개**다.

## 실험 조건

| 항목 | A | B | C |
|---|---|---|---|
| 모델 | Conv-BN-ReLU 3회와 MaxPool로 구성된 블록 4개, 분류기 2층 | A와 동일 | A와 동일 |
| 기본 증강 | 회전 ±10°, 좌우 반전 50%, 스케일 0.9–1.1배, 이동 ±5%, 밝기·대비 ±10% | A와 동일 | 회전 ±15°, 이동 ±6%, 밝기·대비 ±15% (나머지는 A와 동일) |
| 해상도 증강 | 적용 없음 | 학습 중 노출되는 이미지마다 25% 확률로 `128→96→128` | B와 동일 |
| 전경 기반 줌 | 적용 없음 | 적용 없음 | 학습 이미지의 50%, 한 변 최소 95/128 |

증강은 학습 배치에만 적용하고, 검증·테스트 이미지는 세 후보 모두 128×128 리사이즈와 정규화만 거친다. 세 모델은 시드 42, 동일한 초기 가중치, 이미지 순서 및 기본 증강 난수를 사용한다. 해상도 증강 여부는 별도 난수로 뽑는다. 이미지를 `128×128×3`으로 변환하고, [0, 1] 스케일로 바꾼 뒤 증강 전 학습 데이터의 채널별 평균과 표준편차로 정규화한다.

동일 SHA-256의 파일을 한 그룹으로 유지하면서 `Training`에서 클래스별 비율을 보존하는 학습·검증 분할을 만든다. 학습 2,439장과 검증 431장의 파일 목록은 `results/split.csv`에 기록한다.

Adam의 초기 학습률은 0.001, 배치 크기는 32, 최대 학습 기간은 20 epoch다. 검증 손실이 3 epoch 동안 개선되지 않으면 학습률을 0.1배로 낮추고, 5 epoch 동안 개선되지 않으면 종료한다. 각 모델에서 검증 정확도가 높은 epoch를 채택하며, 정확도가 같으면 먼저 도달한 epoch를 채택한다. 후보 간 최고 검증 정확도가 같으면 먼저 등록된 후보(A, B, C 순)를 채택한다.

학습 손실은 로짓에 대한 categorical cross-entropy로 계산한다. 예측 결과를 내보낼 때 softmax를 적용한다.

## 학습과 평가

제공받은 데이터를 원래의 `Training/<class>/*.jpg`, `Testing/<class>/*.jpg` 구조로 `archive/`에 두고 이 폴더에서 실행한다. 공개 결과는 Mac M2에서 PyTorch 2.15.0과 MPS로 측정했다.

```sh
python -m pip install -r requirements.txt
python experiment.py                     # A, B 학습과 검증
python plot_results.py                   # A, B 학습 곡선
python improve.py --device mps           # C 학습, 검증 정확도로 모델 선정
python compare_followup.py --device mps  # 선정 모델의 테스트 평가 (예측을 저장하고 다시 실행하면 재사용)
python improvement_report.py             # improvement/RESULTS.md와 그림 생성
python report_analysis.py                # 클래스 분포 그림, 저장된 테스트 예측의 격차 분석
```

`python improve.py --predict 이미지.jpg`는 선정 모델로 MRI 한 장의 클래스별 확률을 출력한다.

`experiment.py`의 기본 장치는 사용 가능한 MPS, CUDA, CPU 순으로 선택한다. 학습 중에는 마지막 epoch 체크포인트(`last.pt`)를 저장해 중단된 학습을 재개한다. 새 실험에는 `--output`으로 새 결과 폴더를 지정한다.

| 결과 파일 | 내용 |
|---|---|
| `REPORT.md` | 과제 보고서 (통합본) |
| `results/A/`, `results/B/` | A·B의 epoch별 기록, 검증 지표와 예측 |
| `results/comparison.json` | A·B 검증 지표, 선정 모델, 각 모델만 맞힌 이미지 수 |
| `results/*.png` | 클래스 분포, 증강 예시, 학습 곡선, 검증 예측 비교 |
| `improvement/C/` | C의 epoch별 기록, 검증·테스트 예측과 지표 |
| `improvement/selection.json`, `improvement/comparison.json` | 후보별 검증 지표, 선정 모델, 테스트 지표 |
| `improvement/*.png` | C의 증강 예시, 학습 곡선, 혼동 행렬, 테스트 오분류 예시, 학습·테스트 영상 비교 |
| `improvement/test_analysis.json` | 저장된 테스트 예측의 사후 분석 (출처별 정답률, 중복 파일) |

체크포인트(`*.pt`)와 실행 로그(`*.log`)는 로컬 실행 시 생성되며 저장소에는 포함하지 않는다.
