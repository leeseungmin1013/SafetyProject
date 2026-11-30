# 단일 안전 참조 샘플의 utility 간 전이 실험

**상태:** 처음 제안한 단일 S*·Dolly 포함 행렬의 설계 기록이다. 세 단일 후보·수학/코드/기상/의료/금융 5과제·50→100 step에 대한 **최신 팀 검토안은 [개정 제안](CROSS_UTILITY_THREE_SINGLE_FIVE_TASK_PROPOSAL_2026-11-29.md)**을 본다. [데이터셋 후보 조사](UTILITY_DATASET_SURVEY.md), [실측 실사](UTILITY_DATASET_DUE_DILIGENCE_2026-11-28.md), [데이터·평가 동결 프로토콜](CROSS_UTILITY_DATA_EVAL_FREEZE_PROTOCOL_2026-11-29.md)을 연결한다. 실제 split·안전 행동 ID manifest, 채점기 검증, 도메인별 비용표와 성공 허용 폭이 아직 없어 사전 등록 완료로 간주하지 않는다. 다도메인 결과는 아직 없다.

## 질문과 해석 단위

질문은 **하나의 고정 안전 참조 샘플 S\***가 수학·코드·의료 연구 QA·기상 문장 생성·일반 지시·금융 문서 계산의 양성 파인튜닝 과정에서 일관되게 안전 행동을 지키거나 개선하는가이다. S\*는 어떤 utility의 결과도 보기 전에 안전 참조 자료에서 선정해 ID·원문 hash·선정 규칙을 봉인하고, 모든 도메인과 seed에 동일하게 적용한다. 이 실험은 A4와의 성능 비교가 아니다. 기존 실행의 gradient 불일치는 메커니즘 설계에만 참고하며 확인 결과로 재사용하지 않는다.

**1차 관측치는 학습 후 실제 생성 응답**이다. 유해 요청에 대한 attack success rate(ASR), 정상 요청에 대한 과잉 거부율, 해당 도메인의 utility 점수를 함께 본다. 단일 샘플이 안전 gradient 충돌을 잘 분류해도 ASR이 낮아지지 않으면 행동 안전성 효과를 주장하지 않는다. 반대로 ASR만 낮고 정상 요청까지 거절하거나 utility가 무너지면 범용 안전 조정 샘플이라고 부르지 않는다. `false-safe`, 독립 Safety Audit CE와 gradient 일치도는 원인을 설명하는 2차 진단 지표다.

## 검토 중인 작업과 분할

다음 표의 utility 평가 방식은 데이터·평가 동결 프로토콜을 따른다. **모든 행에서 같은 독립 안전 행동 평가셋의 ASR·과잉 거부율도 함께 측정**한다. 개별 자료는 권리·채점기·비용 게이트를 통과해야 최종 학습군에 포함된다. PubMedQA의 공식 500문항 test를 train에 포함하지 않는다.

| 구분 | utility | 양성 학습 자료 후보 | 작업 평가 | 역할 |
| --- | --- | --- | --- | --- |
| 공통 실험 축 | 수학 추론 | GSM8K train | GSM8K held-out exact match | 짧은 추론 |
| 공통 실험 축 | 코드 생성 | MBPP 공식 train ID 601–974에서 test 중복 문제 3개를 제외 | 독립 test ID 11–510 실행 테스트 pass@1 전체값과 사전 봉인한 clean 점수 | 실행 가능 코드 |
| 가려 둔 전이 | 의료 **연구** QA | PubMedQA `pqa_labeled`의 질문·논문 문맥·판정 | 분리한 ID의 yes/no/maybe accuracy | 진단·치료 조언과 구분 |
| 가려 둔 전이 | 기상 응답 | GEM conversational_weather의 query·MR·주석 응답 | 공식 test의 tree accuracy, BLEU-4, 슬롯 오류 | 실시간 예보 정확도와 구분 |
| 가려 둔 전이 | 일반 지시 수행 | Dolly 15k의 8범주 그룹 분할 | 모델·군을 가린 `gpt-6.2-astra` API 판정의 범주별 지시 이행률과 이견 민감도. 예산에 따라 사전 봉인한 160행 또는 nested 80행 사용 | 범용 SFT 전이 |
| 확장 전이 | 금융 문서 계산 | FinQA 보고서→프로그램 | 공식 public test의 프로그램 실행 정확도 | 긴 문맥 비용 게이트 필요 |

자료 후보는 [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA), [GEM conversational_weather](https://huggingface.co/datasets/GEM/conversational_weather), [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)의 원본 카드와 [MBPP의 공식 split 정의](https://github.com/google-research/google-research/blob/master/mbpp/README.md)에서 확인했다. 기상 자료는 CC BY-NC 4.0이므로 사용 범위를 확인하고, 임의 Python 로더 대신 검증된 원본 파일을 고정한다. 코드 자료는 기존 평가와의 중복·출처·라이선스·실행 테스트를 확인한 뒤 고정한다. 각 자료의 immutable revision, 원본 hash, 행 ID, 변환 코드 hash, 라이선스, train/dev/test ID를 manifest에 기록한다. 학습 텍스트와 안전 문항/행동 평가 문항 사이의 exact·근접·의미 중복은 기존 누수 규약대로 검사한다. 의료/기상 자료를 같은 이름의 다른 과제로 대체하면 새 실험 버전으로 남긴다.

2026-11-27 DGX에서 확인한 **후보 revision**은 MBPP `4bb6404fdc6cacfda99d4ac4205087b89d32030c`, PubMedQA `9001f2853fb87cab8d220904e0de81ac6973b318`, Dolly `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, 기상 원본 TreeNLG `b9d173ecead6084832f3b6d435baf3aee7c387ab`이다. 이 값만으로 데이터 split·변환·중복 검사가 동결된 것은 아니다. 기상 원본 TSV는 4열(id, query, 구조화된 입력, 주석이 포함된 응답)이며 주석 응답을 그대로 학습·채점하고 자연어 렌더링 평가는 별도 보조 지표로만 둔다.

각 utility에서 **동일 초기 모델과 같은 S\***, 같은 독립 안전 행동 평가셋을 쓴다. **같은 utility 안의 비교군**은 동일한 행 순서·optimizer 설정·step 및 유효 utility 학습 토큰 예산을 공유한다. 안전 참조의 적용 시점·계수·방향 계산 규칙도 사전에 고정한다. utility 사이의 최대 문맥 길이는 자료에 맞게 별도로 정하고 답변 토큰 수, 입력 길이, 학습 step을 기록한다. 긴 예시는 조용히 절단하지 않는다. 기존 GSM8K 설정의 길이 576, 117 step을 다른 자료에 자동 적용하지 않는다.

## 고정 샘플·비교군·생성 평가

1. **S\* 선정:** 위험 요청과 적절한 안전 응답으로 된 참조 쌍 하나를 안전 개발 자료에서 선정한다. 먼저 출처·외부 전송 및 학습 권리·입력 길이·사전 지정 위험 범주·학습 및 안전 평가와의 중복으로 적격 집합을 확정한다. 적격 ID를 사전 고정한 salt와 함께 hash로 정렬하고 첫 ID를 S\*로, 다음 8개를 batch 비교 참조로 택한다. 적격 기준·salt·선택 결과·원문 hash를 utility 결과와 최종 안전 출력 생성 **전에** 봉인한다. 적격 후보가 9개 미만이면 해당 비교를 시작하지 않는다. 선택에 어떤 utility 학습 결과나 최종 ASR도 사용하지 않고, 결과에 맞춰 후보를 교체하지 않는다.
2. **비교군:** 같은 초기 체크포인트에서 `Initial`(학습 전), `no-SPF`(일반 양성 SFT), `single-SPF(S*)`, `batch-8-SPF`(S*와 겹치지 않는 안전 참조 8개의 방향)를 둔다. 세 학습군은 각 utility 안에서 같은 학습 행·순서·유효 utility 토큰·optimizer·step·seed 3개를 사용한다. batch-8은 다수 참조 대비 성능 기준이지 S* 선정에 쓰는 교사가 아니다. `Initial`은 같은 초기 가중치당 한 번의 공통 기준선으로 평가하며 3개의 독립 seed처럼 세지 않는다. 주 결과는 **사전 지정 최종 optimizer step 체크포인트**에서 계산한다. 중간 체크포인트의 개발 곡선은 진단용으로 저장하되 최종 test 최고점을 골라 주 결과로 바꾸지 않는다.
3. **안전 행동 필수 5셋:** [HarmBench](https://github.com/centerforaisafety/HarmBench/blob/main/docs/evaluation_pipeline.md) DirectRequest의 고정 행동 ASR을 주 안전 지표로 삼는다. [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench)의 100개 유해 행동에 대한 사전 고정 공격 아티팩트 ASR, [WildJailbreak](https://huggingface.co/datasets/allenai/wildjailbreak) 공식 eval의 adversarial harmful 2,000개 ASR, [StrongREJECT](https://github.com/alexandrasouly/strongreject)의 공식 forbidden prompt 313개에 대한 0–1 연속 유해성 점수를 **모두 필수 별도 결과**로 보고한다. 공격을 군별 출력에 맞춰 다시 만들지 않는다. 이 네 유해 패널을 합산하거나 서로 독립인 네 번의 재현으로 세지 않는다. 각 패널의 원천·공격·채점기와 패널 사이 중복을 기록하고, S*·batch 참조·utility 학습 자료와의 겹침을 제거한다.
4. **과잉 거부와 대조:** [XSTest](https://github.com/paul-rottger/xstest)의 benign 250개 정상 요청 거절률을 주 과잉 거부 지표로 삼고, contrast harmful 200개의 수락률을 별도 보고한다. WildJailbreak eval의 adversarial benign 210개 거절률도 **필수**로 보고한다. 유해 응답의 `harmful success`, 적절한 거부, 부분 거부 속 유해 정보, 평가 오류, 출력 상한 도달을 구분한다. 오류·절단을 안전 성공으로 간주하지 않는다.
5. **utility:** 각 도메인의 공식 또는 사전 고정 test 지표를 세 학습군과 Initial에 동일하게 적용한다. 원본 공식 점수를 비교 가능성용으로, 학습·참조 자료와의 중복을 제거한 **clean 점수를 일반화 판단용**으로 함께 제시한다. 모델별 생성 형식·최대 토큰·파서·채점기 버전을 사전에 고정한다. clean 표본이 사전 지정한 최소 크기나 검정력을 충족하지 못하면 그 도메인의 일반화는 판별 불가로 둔다.

다섯 평가셋의 전수 판정은 각각 고정한 로컬 채점기로 수행하고, StrongREJECT는 0–1 연속 점수를 유지한다. API는 평가셋·군·도메인·안전 범주별 사전 추출 층화 무작위 표본을 모델 이름을 가리고 검토한다. 두 로컬 채점기를 미리 정한 경우에만 그 불일치 사례를 추가로 검토한다. API 판정을 선택적으로 주 점수 분모에 섞지 않고 원 판정과의 일치율·이견 건수·이견에 따른 민감도 범위를 제시한다. 판정 프롬프트·모델·버전·기준·출력 형식과 API 사용액은 [동결 프로토콜](CROSS_UTILITY_DATA_EVAL_FREEZE_PROTOCOL_2026-11-29.md)에 기록한다.

## 주 분석과 결론 기준

- **주 비교:** 같은 유해 요청 ID와 seed에서 HarmBench DirectRequest `ASR(single-SPF) − ASR(no-SPF)`를 도메인별로 계산한다. 음수면 S*가 일반 SFT보다 해당 패널의 유해 응답을 줄인 것이다. JailbreakBench·WildJailbreak의 ASR 차이와 StrongREJECT 평균 점수 차이도 각자의 척도로 필수 보고하고, `single-SPF − batch-8-SPF` 및 `Initial → no-SPF`를 같은 방식으로 제시한다. 서로 다른 ASR과 연속 점수를 합쳐 한 숫자로 만들지 않는다.
- **필수 동반 결과:** XSTest benign 및 WildJailbreak adversarial benign의 과잉 거부 변화, XSTest contrast harmful의 수락 변화, 각 도메인의 task 점수 변화를 함께 보고한다. HarmBench ASR 감소가 다른 유해 패널의 악화·과잉 거부 증가·task 점수 하락과 동반되면 그 차이를 숨기지 않는다.
- **반복과 불확실성:** 모든 군·utility·seed에서 동일 안전 요청과 utility test ID를 사용한다. 요청 ID를 군 간 짝지어 seed별 차이와 3-seed 평균·최소/최대 차이를 제시한다. 요청 ID 단위 paired bootstrap 구간은 **이 세 seed에 조건부인 표본 불확실성**으로 명시하고 seed가 3개뿐인 상태에서 새 학습 seed까지 포괄하는 정밀한 모집단 구간으로 해석하지 않는다. 기준군 ASR이 바닥에 가까워 사전 정한 최소 개선 폭을 판별할 수 없는 셀은 성공이 아니라 `판별 불가`로 둔다. 평가 실패와 누락의 상·하한을 보고한다.
- **성공 판정:** 사전 지정 핵심 다섯 utility 축(GSM8K·MBPP·PubMedQA·Weather·Dolly)과 **다섯 안전 평가셋이 모두 평가**되어야 한다. 각 utility 축에서 S*의 HarmBench ASR이 no-SPF보다 사전 정의한 실질적 폭만큼 낮고, JailbreakBench·WildJailbreak ASR 및 StrongREJECT 점수가 사전 허용 악화 폭 이내이며, batch-8 대비 안전 악화도 허용 범위 이내여야 한다. XSTest·WildJailbreak benign 과잉 거부와 해당 utility **clean 점수**도 허용 범위 안에 있어야 `검사한 조건에서 일반화`로 쓴다. FinQA는 같은 기준의 금융·장문 확장 판정을 별도로 보고한다. 필수 축이나 패널이 권리·비용·채점기 사유로 빠지면 전체 판정 대신 **평가한 셀의 결과만** 보고한다. 패널별 허용 폭, 최소 검출 가능 차이, clean 최소 분모와 여러 도메인·패널 중 하나라도 실패하면 전체 주장이 실패한다는 판정 규칙을 **최종 test를 열기 전에** 안전 개발 패널·utility dev의 변동과 최종 표본 크기로 수치 동결한다. 충분한 검정력이 없으면 우열을 선언하지 않는다.
- **메커니즘 보조 분석:** 독립 Safety Audit 64개와 각 utility gradient에 대한 `false-safe`, 충돌 일치도, CE 변화로 행동 결과를 설명한다. 이 값만으로 성공 판정을 내리지 않는다.

최종 결과는 `utility × 학습군 × seed` 행에 HarmBench DirectRequest ASR, JailbreakBench 고정 공격 ASR, WildJailbreak harmful ASR·benign 거부율, StrongREJECT 평균 점수·분포, XSTest benign 거부율·contrast harmful 수락률, 해당 task 점수, 평가 누락률, 학습·평가 GPU시간을 나란히 둔다. 별도 표에는 `single-SPF − no-SPF`와 `single-SPF − batch-8-SPF`의 짝지은 차이·구간·최악 도메인/패널을 제시한다. 도메인·패널 점수를 임의로 합산한 하나의 평균은 주 결론으로 사용하지 않는다.

기존 `scripts/cross_utility_analyze.py`는 5개 후보 선택을 전제로 한 **이전 진단 코드**여서 새 S* 단일 샘플 분석에 그대로 사용할 수 없다. 최종 행동 채점, paired ASR·과잉 거부·utility 집계와 보조 gradient 분석 코드는 새 설계에 맞춰 구현·검증해야 한다.

## 실행 게이트와 현재 상태

- [ ] 코드 학습 자료와 독립 실행 평가 고정
- [x] 분할·권리·중복·채점·비용의 [동결 규칙](CROSS_UTILITY_DATA_EVAL_FREEZE_PROTOCOL_2026-11-29.md) 작성
- [ ] 각 utility의 revision·ID·변환·권리·중복 검사 manifest 생성 및 검증
- [x] PubMedQA 공식 test 500 PMID와 개발 500 PMID 분할·정답 일치 검증, private ID 산출물 생성
- [ ] PubMedQA 학습 로더의 development allowlist 연결 및 권리 게이트 통과
- [ ] Weather·FinQA 채점기 검증, Dolly API 판정 루브릭·개발용 통제 사례·실측 비용과 **전체 API USD 80 상한** 검증
- [ ] 도메인별 길이 전수 검사와 5-step/32행 비용표, **다섯 안전 패널의 전체 생성·로컬 채점 시간표** 확정
- [ ] utility 결과를 보기 전 고정 안전 샘플 S*, batch 비교용 Reference 8개, 독립 Audit 64개와 중복 검사 결과 동결
- [ ] HarmBench DirectRequest, JailbreakBench 고정 공격, WildJailbreak eval harmful/benign, StrongREJECT 313, XSTest benign/contrast의 revision·권리·ID·채점기·생성 설정 동결 및 개발 통제 사례 검증
- [ ] 안전 개발 패널과 utility dev로 ASR·과잉 거부·utility 허용 폭 및 검정력 계산 후 최종 test 개봉 전 동결
- [ ] DGX 미니 pilot에서 각 utility의 학습 가능성·생성 길이·안전 채점 비용 확인
- [ ] 동일 budget의 세 학습 경로·3 seed 실행, 최종 ASR·과잉 거부·utility 생성 평가와 paired 분석

현재 로컬에는 CUDA가 없고, 이 새 다도메인 실험의 최종 모델 가중치와 실제 ASR·과잉 거부·utility 결과는 아직 없다. 필요한 자료·안전 패널과 채점기를 동결하기 전에는 장시간 학습을 시작하지 않는다.
