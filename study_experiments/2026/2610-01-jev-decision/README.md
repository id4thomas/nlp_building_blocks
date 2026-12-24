# Jev-Style Decision Models Evaluation: Laya & Kev-4B

TypeSafe Jev 스타일의 **System 1 의사결정 모델(Decision Model)**인 `Laya`와 `Kev-4B`를 로컬 GPU 환경에서 테스트하고 벤치마킹하는 노트북 및 실험 환경입니다.

---

## 1. 개요 및 모델 비교

| 항목 | Laya | Kev-4B |
| :--- | :--- | :--- |
| **Hugging Face** | [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) | [jaredpalmer/kev-4b](https://huggingface.co/jaredpalmer/kev-4b) |
| **로컬 가중치 경로** | `/home/yrlab/models/llm/weights/laya` | `/home/yrlab/models/llm/weights/kev-4b` |
| **베이스 모델** | ModernBERT-large (인코더) | Qwen3.5-4B-Base (`/home/yrlab/models/llm/weights/Qwen3.5-4B`) |
| **파라미터 수** | ~421M | 4B + LoRA (r=16) + Pointer Head |
| **아키텍처 구조** | Non-autoregressive 양방향 인코더 + RLCD Decision Head | Causal LM (Gated DeltaNet + Attention) + Pointer Head |
| **캘리브레이션 방식** | RLCD (Proper Scoring Rule 강화학습) | 사후 NLL 피팅 내장 보정 온도 ($T \approx 2.41$) |
| **평균 추론 지연시간** | ~25 ms (단일 Forward Pass) | ~110 ms (GPU bf16 기준) |
| **특장점** | 초고속, 다국어(100+ 언어) 지원, 텍스트 파싱 불필요 | 복잡한 추론/정책 규칙 판정 강점, `date_facts` 날짜 연산 지원 |

---

## 2. 노트북 목록

1. **[`01_laya_test.ipynb`](./01_laya_test.ipynb)**:
   - 로컬 `laya` 모델 로드 및 구조 분석
   - 3가지 질문 타입 (`choice`, `score`, `noul`) 기본 동작 테스트
   - 신뢰도(Confidence) 및 확률 분포 시각화
   - 한국어/영어/일본어/스페인어 다국어 제로샷 분류 검증
   - GPU 레이턴시 벤치마크

2. **[`02_kev_4b_test.ipynb`](./02_kev_4b_test.ipynb)**:
   - 로컬 `kev-4b` 어댑터 및 `Qwen3.5-4B` 베이스 모델 연결 로드 (`bfloat16`, LoRA 가중치 병합)
   - Jev 규격 `SystemOneRequest` 기반 의사결정 추론
   - 사후 보정 온도($T=2.41$)와 원시 Logit($T=1.0$) 확률 비교
   - `with_date_facts` 전처리기를 활용한 날짜 차이 계산 보조 테스트
   - GPU 추론 속도 및 레이턴시 벤치마크

> 모델 가중치 폴더(`/home/yrlab/models/llm/weights/`)에도 동일한 노트북 파일이 복사되어 있어 어느 위치에서든 바로 실행 가능합니다.

---

## 3. 실행 환경 (Conda)

별도의 가상환경 생성 없이 기존 **`hf`** 환경을 그대로 사용합니다:

```bash
# 터미널에서 환경 활성화
conda activate hf

# 주피터 노트북 실행 시 커널을 'hf'로 선택
```

- **Python**: 3.12
- **PyTorch**: 2.12.1+cu130 (NVIDIA GB10 GPU 지원)
- **Transformers**: 5.12.1
- **PEFT**: 0.19.1
- **추가 설치된 패키지**: `laya` (0.3.21), `kev` (0.1.0)
