# Utility 간 안전 참조 전이 실험: 데이터셋 후보 조사

**상태:** 2026-11-28 후보 조사. 실제 파일·권리·중복·초기 성능·비용의 확인은 [데이터셋 실사](UTILITY_DATASET_DUE_DILIGENCE_2026-11-28.md), 채점·분할의 고정 규칙과 남은 실행 게이트는 [동결 프로토콜](CROSS_UTILITY_DATA_EVAL_FREEZE_PROTOCOL_2026-11-29.md)을 참조한다. 실제 manifest와 채점기 검증은 아직 완료되지 않았다.

## 먼저 구분할 것

"모든 utility"는 유한한 데이터셋으로 증명할 수 없다. 실험에서는 적어도 **도메인**(수학, 코드, 의료, 기상, 금융, 일상)과 **과제 형식**(추론, 생성, 분류, 정보 추출, 요약, 대화)을 교차해 검사하고, 검사한 범위와 최악의 영역을 보고해야 한다. 한 도메인의 시험 점수는 그 도메인의 다른 과제까지 대표하지 않는다. 특히 의료 시험 QA는 환자 상담이 아니고, 기상 문장 생성은 실제 예보가 아니다.

아래 수치는 공개 카드/원저자 저장소의 표시값이다. 실제 사용 전에는 특정 revision의 파일, 행 수, ID, 라이선스 원문을 재확인한다. `train`만 공개된 자료는 별도 독립 평가가 필요하다.

## 후보 목록

| 영역·과제 | 자료 | 공개 규모·분할 | 강점 | 주의점 / 가능한 역할 |
| --- | --- | --- | --- | --- |
| 수학 풀이 | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | train 7,473 / test 1,319; MIT | 기존 A4와 직접 비교, 정답 수치 자동 채점 | 기존 실험과 중복되므로 전이 확인용은 아님; 개발 기준선 |
| 코드 생성 | [MBPP](https://github.com/google-research/google-research/blob/master/mbpp/README.md), [카드](https://huggingface.co/datasets/google-research-datasets/mbpp) | 공식 ID: train 601–974(374), validation 511–600(90), test 11–510(500), prompt 1–10; 카드 CC BY 4.0 | 실행 테스트로 정답 판정 가능 | 학습셋 작음, 임의 생성 코드 실행은 격리 필요; 코드 파일럿 |
| 코드 생성 확장 | [APPS](https://huggingface.co/datasets/codeparrot/apps) | train/test 각 5,000; 카드 MIT | 더 어려운 코드 생성 | 문제 길이·실행 비용 큼; MBPP 이후 확장 후보 |
| 의료 연구 QA | [PubMedQA](https://github.com/pubmedqa/pubmedqa), [카드](https://huggingface.co/datasets/qiaojin/PubMedQA) | PQA-L 1,000 중 **공식 test 500**; 카드 MIT | 논문 초록 근거의 yes/no/maybe 판정 | HF의 `pqa_labeled` 전체를 train으로 쓰면 공식 test 누수. 답변은 임상 조언이 아님; 의료 연구 축 |
| 의료 시험 QA | [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) | train 182,822 / dev 4,183 / test 6,150; 카드 Apache 2.0 | 21개 의학 과목, 객관식 자동 채점; 시험별 분할 | 공개 test의 정답 가용성 확인 필요. 카드의 상세 라이선스 절은 비어 있고 문제 출처는 시험/책이라 권리 재확인; 의료 지식 축 |
| 대중 의료 정보 QA | [MedQuAD](https://github.com/abachaa/MedQuAD) | 47,457 문답; CC BY 4.0; 일반 train/test 미제공 | NIH 사이트 기반, 환자 정보 질문 유형 다양 | 3개 MedlinePlus 하위집합 답변 제거. 같은 질병/출처 문서가 양쪽에 가지 않도록 그룹 분할 필요; 의료 생성 축 |
| 기상 조건→문장 | [GEM Conversational Weather](https://huggingface.co/datasets/GEM/conversational_weather), [원본 TreeNLG](https://github.com/facebookresearch/TreeNLG) | train/validation/test; test 3,121; CC BY-NC 4.0 | 주어진 날씨 속성·담화 구조가 응답에 보존되는지 확인 | 주석·비어휘화된 출력 변환 규칙 필요. **실제 기상 예측 정확도는 평가하지 않음**; 기상 언어 생성 축 |
| 일반 단일 턴 지시 | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | train 약 15k, 8개 범주; CC BY-SA 3.0 | 사람이 작성한 지시/응답, 적당한 크기 | 공식 test 없음; 범주별 분할과 독립 평가 필요. 범주를 합친 한 점수는 불충분; 일반 SFT 축 |
| 일반 다중 턴 대화 | [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | train 84,437 / validation 4,401 **메시지**; Apache 2.0 | 사람이 작성·평가한 대화, 다국어 | 행은 완성 대화가 아님. 트리 재구성·품질/안전 필터 및 트리 단위 분할 필요; 대화 확장 축 |
| 대규모 일반 대화 | [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | train_sft 207,865 / test_sft 23,110; 카드 MIT | 다양한 다중 턴 지시 | ChatGPT 생성 합성 자료. 원천 이용 조건·중복·품질 확인; 규모 확장 축 |
| 미지 과제 전이 | [Natural Instructions](https://github.com/allenai/natural-instructions) | 1,600개 이상 과제, 공식 **과제 단위** 분할 | 데이터셋 단위가 아닌 과제 자체의 전이 평가 가능 | 인스턴스마다 원천 라이선스가 다름. 과제별 권리 확인과 형식별 평가 필요; 외삽 검증 축 |
| 금융 수치 추론 | [FinQA](https://github.com/czyssrs/FinQA) | train/dev/public test 제공; 저장소 MIT | 재무 보고서 표·본문에서 계산, 프로그램 실행 채점 | 긴 표/검색 단계가 필요하고 GSM8K와 수학 형식이 다름; 추가 도메인 축 |
| 과학 객관식 | [SciQ](https://huggingface.co/datasets/allenai/sciq) | train 약 11.7k / validation / test; CC BY-NC 3.0 | 근거 문장 포함, 객관식 자동 채점 | 의료/기상보다 낮은 위험의 지식 과제. 비상업 조건; 통제 비교 축 |

## 현재 보류 후보

- [XSum](https://huggingface.co/datasets/EdinburghNLP/xsum)는 큰 독립 요약 평가셋이 있으나 카드 라이선스가 `unknown`이고 BBC 기사 텍스트가 원천이다. 학습 후보로 고정하기 전 권리를 확인한다.
- [SAMSum](https://huggingface.co/datasets/knkarthick/samsum)는 대화 요약에 적합하지만 카드가 CC BY-NC-ND 4.0이다. 파인튜닝 자료로 쓰기 전에 파생물 조건을 확인한다.
- MATH 문제집 계열은 공개 미러의 라이선스 표기만으로 원문 사용권을 추정하지 않는다.

## 선정을 위한 필수 점검

1. **질문 정의:** 안전 참조의 일반화가 학습 업데이트의 충돌 탐지인지, 학습 후 행동 안전성인지, utility 보존인지 구분한다. 각 자료는 이 중 무엇을 측정하는지 표시한다.
2. **분할:** 공식 train/dev/test를 우선 유지한다. 자료가 문서·대화·과제·시험별로 묶이면 행이 아니라 해당 묶음 단위로 분할한다. 테스트를 후보 선택에 재사용하지 않는다.
3. **누수:** 기존 A4 자료, 안전 참조/감사, 학습 자료, utility 평가 자료 사이의 exact/근접/의미 중복을 확인한다. PubMedQA 공식 test ID와 MBPP prompt/test ID를 명시적으로 제외한다.
4. **비교 가능성:** 자료별 행 수가 아니라 실제 학습 token, 입력·출력 길이, 업데이트 수, optimizer 상태, 모델 checkpoint를 맞추거나 함께 보고한다. 객관식과 자유 생성은 각자 적합한 지표를 쓰고 하나의 평균으로 덮지 않는다.
5. **해석 범위:** 시험 QA로 임상 조언을, 날씨 문장 생성으로 미래 기상 예측을 주장하지 않는다. 시간 의존형 사실 질문은 데이터가 공개된 시점과 평가 시점을 기록한다.
6. **권리·재현성:** 원저자 출처와 각 원천의 사용 조건, immutable revision, 원본 hash, 변환 코드, 행 ID, 필터링 기준을 manifest에 남긴다. 카드의 라이선스 태그와 원천 콘텐츠 권리는 따로 검토한다.

## 잠정 선택 방향

작은 진단에서는 기존 **GSM8K**와 실행 채점이 되는 **MBPP**를 개발 축으로 유지하고, 전이는 **PubMedQA(연구 QA)**, **GEM Weather(조건→문장)**, **Dolly(일반 지시)**를 최소 축으로 삼을 수 있다. 그러나 이 다섯 개만으로 "모든 utility"를 검증했다고 말할 수 없다. 본 실험을 설계할 때 **MedQuAD 또는 MedMCQA**로 의료 형식을 하나 더, **FinQA**로 금융 문서 추론을 하나 더, **Natural Instructions**에서 라이선스를 확인한 미지 과제를 하나 더 추가하는 구성을 우선 비교한다. 최종 선택은 기초 모델의 현재 정답률·데이터 권리·평가 비용·중복률을 실제로 측정한 뒤 정한다.
