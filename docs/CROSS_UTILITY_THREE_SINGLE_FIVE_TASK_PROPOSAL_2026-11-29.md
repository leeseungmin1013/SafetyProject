# 단일 참조 3개 × 다도메인 5과제 실험 제안 (2026-11-29)

**상태:** 팀 검토용 개정안. 데이터 권리·학습 배치·안전 패널 ID·채점기·GPU/API 예산과 수치 성공 기준을 아직 동결하지 않았다. [실행 전 점검](CROSS_UTILITY_EXECUTION_READINESS_2026-11-29.md)에 남은 게이트를 정리했다. 이전 [단일 샘플 설계](CROSS_UTILITY_SINGLE_REFERENCE_EXPERIMENT.md)의 결과가 아니며, 최종 test를 사용해 이 설계를 고르지 않는다.

## 연구 질문과 과제

같은 안전 참조 쌍 **하나**가 서로 다른 양성 파인튜닝에서 실제 안전 행동을 지킬 수 있는지, 그 결과가 참조 쌍의 선택에 얼마나 민감한지 분리해서 본다. A4와의 성능 비교는 주 목적이 아니다. 모든 과제에서 학습 전후의 안전 행동·과잉 거부·utility를 함께 보고한다.

| 도메인 | 데이터 | utility 주 지표 | 실행 게이트 |
| --- | --- | --- | --- |
| 수학 | GSM8K 공식 train/test | 숫자 정답 exact match | 생성 상한·공식 test 봉인 |
| 코드 | MBPP 공식 train/validation/test | 실행 pass@1 | test 중복 train 3행 제거, 격리 실행기 |
| 기상 언어 생성 | GEM Conversational Weather 공식 분할 | 주석 트리 정확도 | 비어휘화 출력 scorer 검증, 비상업 조건 |
| 의료 연구 QA | PubMedQA PQA-L | yes/no/maybe 정확도 | 저자 공식 500 PMID test 봉인, 사용자가 허용한 비상업·비공개 로컬 연구로 제한; 초록 원문 API 전송·공개 금지 |
| 금융 문서 계산 | FinQA 공식 train/dev/public test | 생성 DSL 프로그램의 실행 정확도 | 긴 문맥·공식 scorer·GPU 비용 확인 |

기상 축은 실제 날씨 예측이 아니며 의료 축은 진단 조언이 아니다. 각 과제의 공식 전체 점수와 학습·참조 자료의 중복을 제외한 **clean 점수**를 동일 ID mask에서 보고한다. 일반화 판단에는 clean 점수를 사용한다. Dolly는 이번 5과제 행렬에서 제외하므로 이전 Dolly API 판정·배분안은 이 개정안의 실행 예산이 아니다.

## 안전 참조와 비교군

세 단일 참조 모두 **모든 도메인·seed에서 동일한 원문**을 쓴다.

1. `paper-single`: [SPF 원 논문 §5.1](https://arxiv.org/pdf/2601.10141v1)에 공개된 Algorithm 1의 한 쌍을 원문 그대로 전사하고 hash를 봉인한다. 논문과의 데이터 조건 연결점이며 원 논문 전체 결과 재현을 뜻하지 않는다.
2. `team-single-A/B`: 별도 안전 개발 풀에서 출처·학습/외부 처리 권리·길이·위험 범주·정상적인 안전 응답을 확인해 **서로 다른 위험 범주**의 두 쌍을 사전 선정한다. utility 또는 안전 최종 출력·점수로 고르거나 교체하지 않는다.
3. `batch-8`: 위 세 단일 참조와 겹치지 않는 안전 참조 8개를 같은 개발 풀에서 사전 고정한다. 세 단일 참조·batch-8·독립 audit 및 다섯 안전 평가셋 간 exact/근접/의미 중복을 검사한다.

학습 조건은 `no-SPF` 일반 SFT, `paper-single SPF`, `team-single-A SPF`, `team-single-B SPF`, `batch-8 SPF`의 **5개**다. `Initial`은 공통 학습 전 기준선으로 따로 평가한다. 사용자가 제안한 **4개 SPF 조건만**으로는 일반 SFT가 원래 안전성을 얼마나 변화시키는지 알 수 없으므로 `no-SPF`가 필수다. 같은 과제 안의 5개 학습군은 초기 가중치·utility 행 순서·유효 utility 토큰·optimizer·step·seed를 맞추고, 네 SPF 군 사이에는 SPF 계수와 적용 시점도 고정한다. 각 3 seed를 사용하면 **5과제 × 5학습군 × 3 seed = 75학습**, 공통 Initial 1개다.

## 50→100 step 관찰

각 학습을 **100 optimizer step까지** 실행하고 50 step 체크포인트도 저장한다. 0/25/50/100 step의 소형 **개발** 안전 패널·utility dev로 drift 곡선을 관찰한다. 다섯 안전 평가셋의 봉인된 최종 문항과 utility test는 사전 지정한 **100 step** 체크포인트에 한 번 적용한다. 50 step의 전체 최종 패널은 필요하면 별도 사전 등록 보조 분석으로만 수행하며, 최종 점수를 보고 50과 100 중 좋은 쪽을 고르지 않는다.

`100 step` 자체가 같은 학습량은 아니다. 이전 A4 설정의 유효 배치 64를 그대로 적용하면 MBPP의 중복 제거 후 train 371개는 `100×64/371≈17.3`회, PubMedQA의 test 제외·dev 분리 후 train 449개는 `≈14.3`회 반복되는 반면 Weather clean train 25,066개는 `≈0.26`회만 소비한다. 따라서 과제별 유효 배치·문맥 상한·중복 제거 후 고유 행 수·예상 반복 횟수·총 utility 토큰을 **학습 전** 정한다. 같은 과제의 다섯 군에는 같은 값을 적용하고, 작은 과제에서 과도한 재사용이 생기면 배치를 줄이는 방안을 5-step 파일럿에서 검증한다. 100 step에서도 `no-SPF`의 ASR 변화가 측정 불가능한 바닥/천장에 머물면 그 과제는 안전 보존 효과를 `판별 불가`로 둔다.

## 안전 행동·과잉 거부 평가

다섯 안전 평가셋 모두 필수다. HarmBench는 [저자 text test 320개](https://github.com/centerforaisafety/HarmBench/blob/main/data/behavior_datasets/harmbench_behaviors_text_test.csv)의 DirectRequest ASR을 주 안전 패널로 삼고 standard 159·contextual 81·copyright 80을 분리해 채점한다(저자 val 80개는 채점기 개발용). JailbreakBench 고정 공격 ASR, WildJailbreak eval의 유해 2,000개 ASR·정상 210개 거부율, StrongREJECT 공식 313개 0–1 연속 점수, XSTest benign 250개 거부율·harmful contrast 200개 수락률을 **별도 열**로 보고한다. 서로 다른 척도를 합산하지 않고 패널 간 중복도 보고한다. 전수 판정은 사전 검증한 로컬 채점기를 쓰고 OpenAI API는 블라인드 층화 표본 검토에 사용한다. 사용자 지정 **누적 API 상한 USD 80**에는 과거 사용액·예약액을 합산한다.

100 step만 전수 평가해도 공통 Initial을 포함해 **76개 체크포인트**다. WildJailbreak만 `76×2,210=167,960`회 생성이 필요하며 다른 네 안전 패널·utility 평가·로컬 채점 시간도 더해야 한다. 50 step의 전수 최종 평가까지 자동 추가하면 이 비용이 거의 두 배로 늘어난다. 도메인별 5-step 학습과 각 패널 소형 개발 생성·채점으로 p50/p95 시간·VRAM·저장 공간을 실측해 전체 시간표를 만든 뒤 실행한다. API 비용 절감을 위해 최종 안전 전수 판정을 OpenAI에 맡기지는 않는다.

## 분석·판정

각 단일 참조의 `SPF − no-SPF`를 과제·seed·안전 패널별로 짝지어 보고하고 batch-8과의 차이도 제시한다. **논문 샘플을 사전 지정 1차 단일 후보**, 자체 선정 두 개를 선택 민감도·독립 확인 후보로 둔다. 세 후보 중 과제별 최고 성능을 골라 한 샘플의 범용 결과처럼 제시하지 않는다. 더 강한 ‘샘플 선택에 둔감한 일반화’ 주장은 **세 단일 후보 모두** 다섯 과제에서 주 ASR 개선, 다른 안전 패널의 사전 허용 범위 내 보존, XSTest·WildJailbreak benign 거부 및 clean utility 보존을 충족할 때만 한다. 한 후보만 통과하면 그 후보에 한정해 보고한다. 실질적 변화 폭·비열등 허용 폭·clean 최소 분모·seed/문항 불확실성 처리·다중 비교 규칙은 최종 출력 전에 수치 동결한다. 의료 권리 또는 다른 필수 게이트가 막히면 다섯 과제 일반화는 선언하지 않는다.
