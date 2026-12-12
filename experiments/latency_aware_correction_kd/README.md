# Latency-Aware Routing and Correction-Aware Knowledge Distillation for Efficient ThinkingViT

실측 GPU 지연시간 기반 동적 Routing 및 Correction-Aware Knowledge Distillation을 활용한 ThinkingViT 추론 최적화

`experiment/latency-aware-correction-kd` 브랜치는 기존 `integration/efficient-kd`의 KD 가중치, 동적 토큰 유지율 결정 및 고정 폭 실행 구조를 기반으로 한다.

기존 연구가 주로 GMACs를 기준으로 Routing 정책을 최적화했다면, 이번 연구에서는 **실측 GPU Latency를 비용함수에 반영**하고 Eager와 CUDA Graph 환경별로 정책을 탐색한다.

추가로 3H에서 오분류하고 전체 토큰 6H에서 정분류하는 샘플에 더 높은 KD 가중치를 부여하는 **Correction-Aware KD**를 구현하고 Standard KD와 비교한다.

[종합 실험 보고서](reports/FINAL_REPORT.md) · [실험 검증 보고서](reports/FINAL_AUDIT.md) · [KD 비교 결과](reports/MEETING_REPORT.md) · [재현 방법](reports/REPRODUCTION.md)

## 1. 연구 배경 및 제안 방법

ThinkingViT는 3H 예측의 Entropy를 기준으로 3H에서 추론을 종료하거나 6H로 확장한다.

기존 통합 모델은 종료 Gate와 6H Token Retention Ratio를 공동 조정하여 이미지별 연산량을 배분한다.

그러나 GMACs는 Conv 및 Matmul 중심의 분석적 연산량이며, 실제 GPU 실행에서 발생하는 메모리 이동, 동기화, 커널 호출 및 토큰 선택 비용을 모두 반영하지는 않는다.

따라서 동일한 GMACs를 갖는 정책이라도 실제 GPU Latency는 달라질 수 있다.

이번 연구의 주요 목적은 다음과 같다.

- GMACs 대신 실측 GPU Latency를 활용한 Routing 정책 탐색
- Eager 및 CUDA Graph 환경별 독립적인 정책 최적화
- 전체 ImageNet-1K에 대한 경로별 예측 및 Correction 분석
- Correction-Aware KD와 Standard KD의 동일 조건 비교

기존 ThinkingViT의 구조 및 KD 가중치를 활용하며, 새로운 Backbone을 설계하거나 기존 통합 실행 구조를 대체하지 않는다.

## 2. Main Experiment

### 2.1 기존 통합 모델 및 제안 정책 비교

Top-1 Accuracy는 ImageNet-1K validation 50,000장을 기준으로 한다. GMACs는 이미지당 평균 연산량이다.

| 모델 / 정책 | Top-1 | 평균 GMACs |
| --- | ---: | ---: |
| main 원본 ThinkingViT | 80.304% | 2.9438 |
| 기존 통합 Economy | 78.388% | 1.6801 |
| 기존 통합 Balanced | 80.018% | 2.0714 |
| 기존 통합 Accuracy | 80.438% | 2.2651 |
| RTX4090 재현 KD Accuracy | 80.440% | 2.2651 |
| T4 재현 Baseline Accuracy | 80.418% | 2.2651 |
| 제안 Eager Economy | 80.042% | 2.8132 |
| 제안 Eager Balanced | 80.680% | 3.1130 |
| **제안 Eager Accuracy** | **80.860%** | **3.1695** |

제안 Eager Accuracy 정책은 기존 RTX4090 통합 Accuracy 정책 대비 **+0.420%p**의 정확도 향상을 기록했다.

다만 평균 GMACs는 약 39.93% 증가했다.

제안 정책의 정확도는 경로별 추론 캐시를 이용한 평가 결과다. 새 정책의 실제 Latency 제약 충족 여부 및 Engine 수준의 독립적인 정확도 검증은 추가로 수행해야 한다.

따라서 현재 결과를 기존 통합 모델 대비 확정적인 추론 가속으로 해석하지 않는다.

기존 연구의 GPU Latency와 이번 Tesla T4 측정값도 직접적인 속도 비교에 사용하지 않는다.

### 2.2 Latency-Aware Routing 최적화

3H 종료 및 6H 토큰 유지율별 경로의 GPU Latency를 측정하고 이를 Routing 정책 탐색의 비용으로 사용한다.

탐색 목적은 다음 두 가지로 구분한다.

| 목적함수 | 최적화 목표 |
| --- | --- |
| Objective A | 기준 정확도를 유지하면서 추정 비용 최소화 |
| Objective B | 기준 비용 이하에서 정확도 최대화 |

Eager와 CUDA Graph는 경로별 실행 비용이 다르므로 각각 독립적으로 정책을 탐색한다.

다음 표는 Objective B의 validation 평가 결과다.

| Runtime / 정책 | 기존 Top-1 | 최적화 Top-1 | 정확도 변화 |
| --- | ---: | ---: | ---: |
| Eager Economy | 78.408% | 80.042% | +1.634%p |
| Eager Balanced | 80.002% | 80.680% | +0.678%p |
| **Eager Accuracy** | **80.418%** | **80.860%** | **+0.442%p** |
| Graph Economy | 78.408% | 78.408% | +0.000%p |
| Graph Balanced | 80.002% | 80.020% | +0.018%p |
| Graph Accuracy | 80.418% | 80.342% | -0.076%p |

Eager 환경에서 정확도 개선 가능성이 관측되었다. CUDA Graph 환경에서는 동일한 수준의 개선이 관측되지 않았다.

이는 실행 환경에 따라 Routing 비용 모델을 구분할 필요가 있음을 보여주는 탐색적 결과다.

비용 제약은 경로별 실측 Latency를 활용한 추정 비용에 대한 것이며, 새 정책 자체의 직접 실측 Latency와 구분한다.

## 3. 전체 ImageNet-1K 추론 및 데이터 구성

기존 KD Baseline 모델을 사용하여 Train, Validation, Test 전체 이미지에 대한 경로별 추론을 수행했다.

| Split | 이미지 수 | 사용 목적 |
| --- | ---: | --- |
| Train | 1,281,167 | Routing 탐색, 내부 검증, KD 학습 후보 |
| Validation | 50,000 | 최종 정확도 비교 |
| Test | 100,000 | 비라벨 경로별 추론 |
| **Total** | **1,431,167** | 전체 Baseline 추론 |

각 이미지에서 다음 다섯 가지 경로의 예측을 수집했다.

| 경로 | 패치 유지율 | GMACs |
| --- | ---: | ---: |
| 3H 종료 | 해당 없음 | 1.282622 |
| 6H | 25% | 2.382254 |
| 6H | 50% | 3.489990 |
| 6H | 75% | 4.641980 |
| 6H | 100% | 5.838226 |

전체 Baseline 경로별 예측 수는 **7,155,835회**다.

Test split은 정답이 공개되지 않았으므로 Test Accuracy를 보고하지 않는다.

전체 데이터 추론을 완료했다는 것은 Baseline에 대한 결과이며, 추가 KD 모델의 전체 데이터 학습 및 추론 완료를 의미하지 않는다.

### 3.1 데이터 준비 및 중단 복구

ImageNet-1K의 Parquet shard를 순차적으로 처리한다.

- 데이터 revision 및 manifest 고정
- 이미지별 경로 예측 캐시 저장
- shard 단위 SHA-256 무결성 검사
- 완료한 shard 재사용
- 중단 후 동일 설정으로 실행 재개
- 원본 데이터 및 대용량 캐시는 GitHub에 포함하지 않음

## 4. Correction-Aware Knowledge Distillation

### 4.1 제안 학습 방법

3H에서 오분류하고 전체 토큰 6H에서 정분류하는 샘플을 Correction 샘플로 정의한다.

이러한 샘플의 KD 손실에 더 높은 가중치를 부여하여 압축된 추론 경로의 정확도 개선 가능성을 조사한다.

Standard KD와 Correction-Aware KD는 동일한 초기 가중치, 학습 데이터, 학습량 및 Seed를 사용한다.

Correction Indicator:

    c_i = 1, if 3H is incorrect and Full 6H is correct
    c_i = 0, otherwise

Sample Weight:

    w_i = 1 + alpha * c_i

Loss:

    L_CE = 0.5 * (CE_3H + CE_Drop6H)

    L_KD_i = 0.5 * (KL_3H_i + KL_Drop6H_i)

    L = (1 - lambda) * L_CE
        + lambda * mean(w_i * L_KD_i)

Standard KD 대조군은 모든 샘플의 KD 가중치를 1로 설정한다.

Correction-Aware KD는 alpha=1을 적용하여 Correction 샘플의 KD 항에 2배 가중치를 부여한다.

### 4.2 학습 조건

| 항목 | 설정 |
| --- | --- |
| 초기 Student | 기존 통합 KD 가중치 |
| Teacher | 동결된 전체 토큰 Teacher |
| 학습 이미지 | 모델당 16,000장 |
| 클래스 수 | 1,000 |
| Correction 샘플 | 1,871장 |
| Correction 비율 | 11.694% |
| Epoch | 1 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 1e-5 |
| Temperature | 1.0 |
| KD weight (lambda) | 0.5 |
| Correction alpha | 1.0 |
| Seed | 42 |
| Validation | 50,000장 |

이번 KD 결과는 전체 Train 학습이 아닌 파일럿 실험 결과다.

### 4.3 정확도 비교

| 정책 | Baseline | Standard KD | Correction-Aware KD | Standard 대비 변화 |
| --- | ---: | ---: | ---: | ---: |
| Economy | 78.408% | 78.098% | 78.058% | -0.040%p |
| Balanced | 80.002% | 79.496% | 79.528% | +0.032%p |
| **Accuracy** | **80.418%** | **79.752%** | **79.840%** | **+0.088%p** |
| KD50 | 79.652% | 79.236% | 79.200% | -0.036%p |
| Full | 80.042% | 79.612% | 79.624% | +0.012%p |

Correction-Aware KD는 다섯 가지 정책 중 세 가지에서 Standard KD보다 높은 Top-1 Accuracy를 기록했다.

Accuracy 정책에서는 Standard KD 대비 순정답 수가 44장 증가했다.

그러나 기존 Baseline의 정확도를 넘지 못했으며 통계적으로 유의한 우월성도 확보하지 못했다.

따라서 Correction-Aware KD는 확정적인 개선 방법이 아닌 후속 검증이 필요한 탐색적 연구로 분류한다.

## 5. 실제 GPU Latency 비교

아래 결과는 Baseline, Standard KD, Correction-Aware KD에 기존 Economy, Balanced, Accuracy 정책을 적용한 파일럿 실측 결과다.

2절에서 새롭게 탐색한 Latency-Aware Routing 정책의 직접 측정 결과는 아니다.

### 5.1 Eager FP32

| 정책 | Baseline | Standard KD | Correction-Aware KD |
| --- | ---: | ---: | ---: |
| Economy | 6.961ms | 6.718ms | 6.728ms |
| Balanced | 8.669ms | 7.914ms | 7.067ms |
| Accuracy | 7.245ms | 7.538ms | 7.328ms |

### 5.2 CUDA Graph FP32

| 정책 | Baseline | Standard KD | Correction-Aware KD |
| --- | ---: | ---: | ---: |
| Economy | 3.289ms | 3.191ms | 3.205ms |
| Balanced | 3.708ms | 3.612ms | 3.604ms |
| Accuracy | 3.845ms | 3.787ms | 3.731ms |

Balanced와 Accuracy 정책에서는 Correction-Aware KD가 Standard KD 대비 정확도 증가와 Latency 감소를 동시에 기록했다.

다만 측정 표본 수와 반복 횟수가 제한적이고 Eager 실행의 측정 편차가 존재하므로 확정적인 가속으로 주장하지 않는다.

## 6. 측정 환경 및 지표 해석

| 항목 | 조건 |
| --- | --- |
| 실행 환경 | Google Colab |
| GPU | NVIDIA Tesla T4 |
| 데이터셋 | ImageNet-1K |
| Baseline 추론 | 1,431,167장 |
| 정확도 평가 | Validation 50,000장 |
| Baseline 추론 batch | 32 |
| KD 학습 batch | 16 |
| 파일럿 Latency batch | 1 |
| 파일럿 Latency 표본 | 200장 |
| 파일럿 Latency 반복 | 4회 |
| 파일럿 Latency warmup | 블록당 정책별 50회 |
| Runtime | Eager / CUDA Graph |
| Latency 정밀도 | FP32 |
| Seed | 42 |

GMACs는 이미지당 평균 multiply-accumulate 연산량이다.

GMACs에는 정렬, Gather, 메모리 이동 및 Python 호출 비용 등이 모두 포함되지 않으므로 실제 Latency와 구분한다.

Latency는 GPU에 입력이 준비된 상태의 모델 추론 시간이며 이미지 로딩, 전처리 및 입력 H2D 전송을 포함한 전체 서비스 응답시간이 아니다.

Tesla T4의 결과는 모바일 또는 실제 온디바이스 장치의 실측 결과가 아니다.

## 7. 기존 연구와의 비교

| 연구 내용 | 기존 연구 | 이번 연구 |
| --- | --- | --- |
| Token Pruning | 기존 구현 | 활용 |
| Knowledge Distillation | 기존 구현 | 비교군으로 활용 |
| Entropy 기반 동적 Routing | 기존 구현 | 활용 |
| GMAC 기반 정책 탐색 | 기존 연구 | 비교 기준 |
| 실측 Latency 기반 정책 탐색 | 이번 연구의 확장 대상 | 구현 및 평가 |
| Runtime별 정책 최적화 | 이번 연구의 확장 대상 | Eager / Graph |
| Correction 샘플 분석 | 기존 연구 | 전체 데이터로 확장 |
| Correction-Aware KD | 이번 연구의 확장 대상 | 파일럿 구현 및 평가 |

기존 연구의 주요 결과와 구현은 다음 브랜치에서 확인할 수 있다.

- [integration/efficient-kd](https://github.com/hee4040/OnDevice/tree/integration/efficient-kd)
- [repro/rtx4090-efficient-kd](https://github.com/hee4040/OnDevice/tree/repro/rtx4090-efficient-kd)
- [codex/target80-results](https://github.com/hee4040/OnDevice/tree/codex/target80-results)
- [experiment/allocation-rule](https://github.com/hee4040/OnDevice/tree/experiment/allocation-rule)
- [experiment/drop-ft](https://github.com/hee4040/OnDevice/tree/experiment/drop-ft)

기존 통합 모델보다 높은 Routing 정확도를 관측했지만, 연산량과 실제 지연시간을 함께 고려한 종합적인 우월성은 아직 입증하지 못했다.

## 8. 설치 및 재현

### 8.1 저장소 준비

```bash
git clone -b experiment/latency-aware-correction-kd https://github.com/hee4040/OnDevice.git
cd OnDevice
```

기준 구현은 `integration/efficient-kd`의 다음 커밋이다.

    7b398be40cee8c790f0e4bd645a29f6065247ec9

공식 ThinkingViT revision:

    9254c4950d3159937ad682592d58a2be69708c42

기존 KD 가중치 SHA-256:

    37e9a36a3a33edc1baf7ef06c93ddb970cc3a4fafea92a413acc24eea2d628ae

### 8.2 데이터 및 가중치 준비

- CUDA 사용이 가능한 Google Colab 환경
- Google Drive 연결
- ImageNet-1K 접근 승인을 받은 Hugging Face 계정
- 기존 ThinkingViT EMA 및 KD 가중치
- Parquet 처리 및 추론 캐시를 위한 저장 공간

[ImageNet-1K 데이터셋](https://huggingface.co/datasets/ILSVRC/imagenet-1k)의 이용 조건을 확인하고 접근 승인을 받은 뒤 데이터를 준비한다.

데이터와 모델 가중치는 GitHub에 포함하지 않는다.

인증 토큰은 Colab Secrets 또는 비공개 입력을 사용하며 코드에 직접 기록하지 않는다.

### 8.3 Notebook 실행 순서

[실험 Notebook](experiment.ipynb)을 Google Colab에서 열고 실행한다.

| Cell | 작업 | 이번 실행 상태 |
| --- | --- | --- |
| 01-05-A | 환경 설정, 모델 준비, 데이터 접근 확인 및 선행 정책 검증 | 완료 |
| 06 | 전체 데이터 Manifest 생성 | 완료 |
| 07 | Baseline 전체 경로별 추론 | 완료 |
| 08 | Latency-Aware Routing 최적화 | 완료 |
| 09 | Correction 분석 | 완료 |
| 10 | KD 학습 속도 측정 | 완료 |
| 11-A | Standard / Correction-Aware KD 파일럿 | 완료 |
| 11-B | 전체 KD 학습 | 미실행 |
| 11-C | 추가 모델 전체 추론 및 Routing 최적화 | 미실행 |
| 12-A | 파일럿 모델 실측 Latency 및 통계 분석 | 완료 |
| 12 | 전체 모델 최종 검증 | 미실행 |
| 13 | 보고서 생성 | 완료 |

이번에 보고한 결과를 재현하는 실행 순서는 다음과 같다.

    Cell 01 ~ 10
        -> Cell 11-A
        -> Cell 12-A
        -> Cell 13

전체 학습 및 검증을 수행할 경우 Cell 11-B, 11-C 및 기존 Cell 12를 추가로 실행한다.

중단 후 재개할 때는 동일한 Run ID, 데이터 revision, 모델 가중치 및 캐시 설정을 유지한다.

자세한 실행 방법은 [REPRODUCTION.md](reports/REPRODUCTION.md)를 참고한다.

## 9. 실험 결과 및 파일 구성

| 경로 | 내용 |
| --- | --- |
| experiment.ipynb | 전체 실험 코드 |
| reports/FINAL_REPORT.md | 전체 Baseline 추론 및 Routing 결과 |
| reports/FINAL_AUDIT.md | 실험 검증 및 완료 상태 |
| reports/EXECUTIVE_SUMMARY.md | 주요 결과 요약 |
| reports/MEETING_REPORT.md | KD 파일럿 비교 결과 |
| reports/REPRODUCTION.md | 재현 방법 |
| artifacts/ | 실험 설정 및 결과 자료 |
| artifacts/results/meeting_pilot/ | KD 파일럿 결과 |
| artifacts/results/meeting_pilot/validation_12a/ | 실측 Latency 및 통계 분석 |

기존 통합 모델의 구현은 저장소 루트의 `efficient_vit/`에 유지한다.

실험 결과 파일은 기존 디렉터리 구조를 보존하여 `artifacts/`에 정리한다.

## 10. 실험 한계 및 후속 연구

- 제안 Routing 정책의 직접적인 GPU Latency 검증이 추가로 필요하다.
- 전체 Engine 실행과 캐시 기반 예측의 일치 검증이 필요하다.
- Correction-Aware KD의 전체 Train 학습은 완료하지 않았다.
- Correction-Aware KD의 통계적으로 유의한 정확도 향상은 입증하지 못했다.
- Validation 데이터는 기존 팀 연구에서 반복적으로 사용되었다.
- 단일 Seed의 파일럿 학습 결과이며 독립적인 ImageNet-V2 평가는 수행하지 않았다.
- Teacher EMA 가중치의 공식 배포본과의 해시 일치 여부에는 추가 확인이 필요하다.
- GPU별 절대 Latency는 동일 장비에서 재측정하지 않는 한 직접 비교하지 않는다.

## 11. 결론

이번 연구에서는 기존 ThinkingViT 통합 모델을 기반으로 실측 GPU Latency를 활용하는 Routing 정책 탐색과 Correction-Aware KD를 구현했다.

전체 ImageNet-1K 1,431,167장에 대한 Baseline 추론을 완료했으며, Eager Accuracy 정책에서 **80.860%**의 Top-1 Accuracy를 기록했다.

이는 기존 RTX4090 통합 Accuracy 정책의 80.440%보다 0.420%p 높은 결과다.

Correction-Aware KD에서는 동일 학습 조건의 Standard KD 대비 Accuracy 정책에서 **+0.088%p**의 정확도 향상을 관측했다.

다만 실제 추론 효율의 종합적인 개선 및 KD 학습의 통계적 우월성을 입증하기 위해서는 추가 실험이 필요하다.

현재 연구 결과는 기존 통합 모델을 대체하는 확정적인 최종 모델이 아니라, Latency 기반 Routing 최적화와 Correction-Aware 학습의 가능성을 평가한 확장 연구로 해석한다.
