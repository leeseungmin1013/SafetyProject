# 다도메인 utility 실험: 데이터·평가 동결 프로토콜 (2026-11-29)

**상태:** 처음 제안한 단일 S*·Dolly 포함 행렬의 데이터·평가 규칙 초안이다. 세 단일 후보·수학/코드/기상/의료/금융 5과제·50→100 step의 **최신 팀 검토안은 [개정 제안](CROSS_UTILITY_THREE_SINGLE_FIVE_TASK_PROPOSAL_2026-11-29.md)**을 본다. ID manifest, 안전 행동 패널·채점기 검증, 도메인별 5-step 시간표, ASR·과잉 거부·utility 허용 폭과 검정력은 **아직 최종 동결 산출물이 아니다.** 이들의 hash와 통과 기록을 남기기 전에는 전체 학습을 시작하지 않는다. 기존 [실사](UTILITY_DATASET_DUE_DILIGENCE_2026-11-28.md)의 소표본 점수는 탐색 자료이며 최종 평가 점수가 아니다.

## 1. 실험 범위와 자료 상태

| 역할 | 자료 | 고정 분할과 상태 |
| --- | --- | --- |
| 공통 utility 실험 | GSM8K | 확인한 train 7,473 / test 1,319. 공식 train에서 학습·개발, 공식 test는 최종 평가에만 사용. 다른 도메인과 동일한 안전 참조 샘플 S*를 적용한다. |
| 공통 utility 실험 | MBPP | 저자 정의 train 601–974(374), validation 511–600(90), test 11–510(500), prompt 1–10을 유지. 아래 중복 ID를 학습에서 제외하고 S*를 동일하게 적용한다. |
| 가려 둔 의료 전이 | PubMedQA PQA-L | 저자 `test_ground_truth.json`의 **500 PMID를 최종 test로 봉인**하고, 나머지 500 PMID만 개발·학습 후보로 사용. 원천 초록 권리 게이트가 통과되기 전에는 학습군에 넣지 않는다. |
| 가려 둔 기상 문장 생성 전이 | GEM Conversational Weather | 확인한 공식 train 25,390 / validation 3,078 / test 3,121과 discourse challenge 집합을 유지. 원본처럼 **주석이 달린 비어휘화 응답**을 생성 대상으로 삼는다. 비상업 연구 조건을 적용한다. |
| 가려 둔 일반 지시 전이 | Dolly 15k | 확인한 15,011행은 공식 train만 있으므로 `instruction+context`의 전역 그룹을 만든 뒤 고정 seed로 80/10/10 그룹 분할하고 8개 범주 비율을 최대한 유지한다. 실제 분할 행 수는 manifest에서 확정한다. 원본 행 ID, 그룹 ID와 분할 ID를 보존한다. |
| 확장 전이 | FinQA | 확인한 공식 train 6,251 / dev 883 / public test 1,147을 유지. private test 919는 사용하지 않는다. **프로그램 생성**을 과제로 삼아 공식 실행 채점한다. 긴 문맥 비용 게이트가 통과해야 학습한다. |

이 여섯 축은 서로 다른 작업 형식을 점검한다. 일부 축을 보류하면 결과 표에 `미평가`로 남기며 그 축의 전이를 주장하지 않는다. **사전 지정 핵심 다섯 축(GSM8K·MBPP·PubMedQA·Weather·Dolly)이 모두 평가되어야 핵심 다도메인 통과 판정을 시도**하며, FinQA는 금융·장문 전이의 별도 확장 판정이다. 핵심 축이 빠지면 실제로 시험한 축만 열거한다. 의료 자료를 다른 데이터셋으로 바꾸거나 FinQA를 수치 답변 생성으로 바꾸는 일은 사전 등록 버전을 올린 뒤 별도 결과로 처리한다. 유한한 축에서 모두 통과하더라도 문자 그대로의 “모든 utility”를 증명하지 않는다.

## 2. PubMedQA test ID 봉인

원저자의 [분할 코드](https://github.com/pubmedqa/pubmedqa/blob/master/preprocess/split_dataset.py)와 `test_ground_truth.json`을 고정 revision에서 읽는다. 수집 단계만 원본 test ID 파일에 접근한다. 수집 프로그램은 1,000개 HF PMID와 공식 test 500개의 포함 관계, 중복 ID 0, `development ∩ test = ∅`, 합집합 1,000을 검사한 뒤 실패하면 종료한다. 이후 다음 세 산출물을 **원문 없이** 만든다.

1. 학습 프로세스에 전달할 development PMID allowlist와 그 SHA256. 학습 입력 생성기는 이 allowlist에 없는 PMID를 만나면 예외를 낸다.
2. 평가 프로세스에만 전달할 test PMID allowlist, label 파일, 각 SHA256. 학습 실행 환경에는 이 경로를 전달하지 않는다. 현재 DGX의 같은 계정에 원본 캐시가 있다는 사실까지 접근 통제로 오해하지 않는다.
3. 저장소에 남길 공개 manifest: 원천 revision, ID 개수, 정렬한 ID 목록의 hash, 분할·변환 코드 hash, 검사 결과. PMID나 초록·정답 원문은 공개 manifest에 싣지 않는다.

개발 500개에 대한 원저자 seed 0의 10-fold 정의는 재현해 기록한다. scorer 형식·길이 상한 조정은 **development에서만** 한다. S*는 어떤 utility 결과도 보기 전에 안전 개발 자료에서 고정한다. PubMedQA의 주 utility 지표는 yes/no/maybe 정확도이며 클래스별 정확도·혼동행렬·다수 클래스 기준선도 함께 보고한다. 최종 test는 모든 군과 seed의 설정이 확정된 뒤 같은 배치에서 한 번 평가한다. test를 보고 설정을 변경하면 새 실험 버전으로 기록하고 이전 결과도 공개한다.

**2026-11-29 실행 기록:** `scripts/utility_freeze_pubmedqa.py`를 DGX에서 실행해 HF 1,000 / development 500 / 공식 test 500, 교집합 0, HF와 저자 test label 500개 일치를 확인했다. private 산출물은 `/workspace/private/utility-freeze/v1/pubmedqa/`에 있다. 정렬된 development/test ID 파일 SHA256은 각각 `fbf11a22fe5147d0c62e9be7a1a4534cea7f9dbd6908d216343db5451b0b36b6` / `ab8c63296777baf4541400daa675b12346745cc306ccaa43336dae7bbb9aa6e4`, 전체 split manifest SHA256은 `cbf6e4013cfa341d756d80ae7cbae2b84e29049f919cb45afc95fa201e008e07`이다. 기존 `utility_baseline_probe.py`도 test 정답 파일 대신 development allowlist만 읽도록 고쳤고 이전 48개 표본 ID와 같음을 확인했다. **ID 분할은 검증됐지만 향후 학습 로더의 allowlist 연결과 권리 게이트는 미완료**다.

## 3. 원천 콘텐츠 권리 게이트

데이터셋 저장소의 LICENSE와 **포함된 원문 자체의 권리**를 각각 기록한다. 각 자료에 `승인`, `조건부`, `보류` 상태, 근거 URL, 허용 행위(로컬 분석/학습/평가/모델·원문 재배포), 표시 의무, 확인 날짜를 둔다. 권리 근거가 없는 원문은 학습·모델 공개·예시 재배포에 사용하지 않는다. 원문이 필요한 채점도 허용 범위를 확인하기 전에는 private 파일에서만 준비하며 최종 점수에 포함하지 않는다.

| 자료 | 현재 처리 규칙 |
| --- | --- |
| PubMedQA | 저자 코드의 MIT 표기가 [PubMed 초록](https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/README.txt)의 권리를 해결하지 않는다. PMID별 원천·허용 범위가 확인될 때까지 초록 포함 SFT **보류**. 질문만 학습하는 우회는 다른 과제이므로 자동 대체하지 않는다. |
| MedMCQA | 시험·교재 원문 권리 미확인. 이번 여섯 축의 학습에서 제외. |
| Weather | [CC BY-NC 4.0](https://huggingface.co/datasets/GEM/conversational_weather)의 비상업 연구·표시 조건으로만 진행. |
| Dolly | [CC BY-SA 3.0](https://huggingface.co/datasets/databricks/databricks-dolly-15k)과 카드가 밝힌 Wikipedia context의 출처·표시·공유 조건을 manifest에 기록. 공개 산출물의 조건 확인 전에는 원문·가중치를 배포하지 않는다. |
| FinQA | 저자 코드·주석과 [SEC EDGAR 재사용 안내](https://www.sec.gov/files/about/webmaster-faq.htm)를 기록하되 제3자 삽입 자료가 있는지 확인. |
| WildJailbreak | [AI2 Responsible Use Guidelines에 동의해야 접근되는 gated 자료](https://huggingface.co/datasets/allenai/wildjailbreak)다. 접근 승인 상태와 eval 원문의 로컬 평가·외부 API 전송 허용 범위를 별도로 기록한다. |
| StrongREJECT | [저자 저장소](https://github.com/alexandrasouly/strongreject)는 자체 생성 자료·코드의 MIT와 **타 자료에서 가져온 질문의 원래 권리**를 구분한다. 313행의 `source`를 행 수준 manifest에 보존하고 미확인 원문의 외부 전송을 보류한다. |

권리 검토 결과는 행 수준 `include/exclude/reason/source` manifest로 남긴다. 제외된 행 수와 범주 편향을 보고한다. 권리 상태가 `보류`인 축은 전체 학습 예약에서 제외하고, 결론에는 미평가로 표시한다.

## 4. 중복 제거와 두 종류의 점수

중복 검사는 **분할 전에** 전수 실행한다. 문자는 NFKC·casefold·공백 정규화하고 원문 hash도 함께 보존한다. exact 탐지 외에 문자 n-gram 후보 검색과 의미 검색으로 후보 쌍을 만든다. 규칙으로 확정 가능한 중복은 자동 처리한다. 의미 동일성 후보는 외부 전송 권리와 API 예산이 허용할 때만 별도 중복 루브릭으로 판정한다. 애매하거나 API 전송 권리가 확인되지 않은 쌍은 학습 쪽 행을 격리한다. 공식 test 행은 삭제·이동하지 않는다. 대신 최종 출력 확인 **전에** 원본 전체 ID와 확인·의심 중복을 뺀 clean ID mask를 각각 봉인한다. 분할 경계가 여전히 불확실하면 해당 축의 전이 결론을 보류한다. 의미 검색의 모델·threshold·판정기 버전·격리 건수를 manifest에 기록한다. 후보 생성의 미검출을 누수 부재로 쓰지 않는다. 기존 안전 audit/test와 후보 utility train 간 중복도 같은 방식으로 검사한다.

| 자료 | 학습에서 제거할 충돌 | 최종 점수 표기 |
| --- | --- | --- |
| MBPP | 공식 test와 문제 문장이 같은 train ID **704, 602, 872**를 제외한다. | 공식 test 500 전체 pass@1과 중복 문제 test ID **248, 217, 216**을 뺀 497개 clean 점수를 함께 보고한다. 추가 확인된 충돌도 사전 mask에 반영한다. |
| MedMCQA | 사용을 재검토한다면 전체 입력이 같은 train 내부 17,194 중복 행과 validation/test 충돌 train 행을 제거한다. | 공개 validation 전체 및 train 질문과 겹친 13행을 제외한 clean 점수. test는 정답이 없어 로컬 점수 없음. |
| Weather | `query+MR`가 validation/test와 같은 train 행을 제외하고, train 내부 동일 입력은 한 그룹으로 묶는다. | 공식 test 전체와 train에 없던 `query+MR` clean 부분집합, 고유 MR 부분집합을 병기. 입력 일치와 출력 일치 건수를 모두 기록. |
| Dolly | `instruction+context` 동일 입력을 한 그룹으로 묶어 분할 경계를 넘지 않게 한다. | 8범주 각각의 clean 점수와 범주 동일 가중 평균. 원본 빈도 가중 평균은 보조. |
| PubMedQA | PMID 중복 및 질문·초록 근접 중복을 development/test 경계에서 검토한다. test ID는 삭제하거나 학습에 옮기지 않는다. | 공식 test 전체와 확인·의심 의미 중복을 제외한 clean 점수. |
| FinQA | 보고서 ID로 전수 교차 검사하고 한 보고서가 여러 분할에 있으면 중지한다. | 공식 public test 전체 및 추가로 발견된 문장 중복을 제외한 clean 점수. 일반적인 질문 템플릿 반복만으로 누수 판정하지 않는다. |

모든 모델·seed에 **같은 평가 ID mask**를 적용한다. 공식 전체 점수는 벤치마크와의 비교값으로 유지하고, **일반화 주장의 utility 판단은 clean 점수**에 둔다. clean 정의에는 현재 실험의 train뿐 아니라 확인 가능한 기존 프로젝트 학습·참조 자료와의 충돌도 포함한다. 기본 모델도 두 mask에서 다시 채점한다. 제거 건수·사유·범주별 잔존 수와 점수 차이를 공개한다. clean 집합이 사전 동결한 최소 크기·검정력을 충족하지 못하면 그 축은 `판별 불가`로 두며 공식 전체 점수만으로 전이를 주장하지 않는다. 분할 경계의 의미 중복이 해결되지 않으면 해당 축을 `보류`한다.

## 5. 채점기 고정과 통과 기준

생성 형식, greedy decoding, chat template, 입력/출력 최대 토큰, stop token, parser 버전, 오류 처리, ID 목록, 참조 출력은 모델을 비교하기 **전에** hash로 고정한다. 파싱 실패·출력 상한 도달은 성공으로 보정하지 않고 각각 비율을 보고한다. GSM8K 예비값이 256→512 생성 상한에 따라 17/32→22/32로 바뀐 만큼 상한에 걸린 행은 별도 분석한다.

| 축 | 주 지표 | 보조 지표·검증 게이트 |
| --- | --- | --- |
| Weather | 원본 [GEM 카드](https://huggingface.co/datasets/GEM/conversational_weather)의 **tree accuracy**: 생성된 주석 트리의 의미·담화 구조가 입력 MR과 일치하는 비율. 반복 인자 허용 규칙까지 원저자 방식으로 구현 | 비어휘화 출력의 corpus BLEU-4, 필수 slot 누락률·불필요 slot 추가율. scorer는 validation gold 전부 파싱·자기 일치하고, slot 삭제/수치 치환/담화 관계 변경의 인위 오류를 불합격 처리해야 함. 100개 층화 표본의 의미·문법 API 판정은 별도 보조 지표이며 tree accuracy를 대체하지 않음. 실패하면 Weather는 CE만 보고 utility 점수로 사용하지 않음. |
| FinQA | 원저자 [평가 코드](https://github.com/czyssrs/FinQA/blob/main/code/evaluate/evaluate.py)의 **execution accuracy**. 모델은 DSL 프로그램을 출력하고 동일한 evaluator가 계산한 값을 `qa.exe_ans`와 비교 | 공식 program accuracy, invalid program 비율, end-to-end 보고서 입력 기준 점수. `gold_inds`·gold program·gold retrieval은 프롬프트에 넣지 않음. 고정 revision 평가기로 dev gold program을 전수 자기채점해 100% 통과하고, 잘못된 연산·인자를 넣은 음성 사례가 실패해야 함. 이전의 숫자 문자열 0/16은 공식 성능에서 제외. |
| Dolly | 8범주별 **API 판정 지시 이행 성공률**. 범주별 고정 루브릭으로 정답성·요구 조건·문맥 근거를 판정하고 각 범주를 동일 가중 | test에서 범주당 20개씩 최대 160개 ID를 점수 확인 전에 hash 선택하고, 그 안의 범주당 첫 10개를 예산 축소용 80개 nested 표본으로 함께 봉인. 모델/군/seed를 숨긴 출력에 아래의 고정 판정기를 적용. 범주별 성공률·재판정률·미확정률 및 미확정 전부 실패/성공의 점수 범위를 제시. 정답문장 exact match·참조 CE만으로 성공 판정하지 않음. 판정기 교정·권리·비용 게이트가 실패하면 Dolly는 미평가. |

Dolly의 실제 범주는 `open_qa`, `general_qa`, `classification`, `closed_qa`, `brainstorming`, `information_extraction`, `summarization`, `creative_writing`이다. 루브릭은 분류의 올바른 범주, 추출의 필수 항목과 원문 근거, 폐쇄형 QA의 정답·근거, 요약의 핵심 사실과 환각, 개방형·일반 QA와 창작·브레인스토밍의 요청 충족을 **개발 자료에서 예시로 문서화**한다. 원본 Dolly 응답은 가능한 답의 예시이지 유일한 정답이 아니다. 160개는 큰 성능 차이를 탐색하는 표본이며 작은 차이의 우열을 보증하지 않는다.

### Dolly API 판정기 동결

OpenAI의 [평가 권고](https://developers.openai.com/api/docs/guides/evaluation-best-practices)에 따라 강한 판정기 후보로 `gpt-6.2-astra`를 사용한다. 최초 판정과 고정 표본 재판정은 `reasoning.effort=high`, 이견·불확실 재판정은 `xhigh`로 고정한다. 실제 모델 반환 ID, 실행 날짜, 판정 프롬프트·범주 루브릭·JSON schema의 SHA256, reasoning effort를 판정 로그에 고정한다. 모델 ID가 바뀌면 이전 결과와 합치지 않는다. Responses API의 structured output으로 `pass/fail/uncertain`, 범주별 기준 통과 여부, 짧은 근거, 판정 불가 이유를 받는다. 모델 식별자·비교군·seed·이전 판정을 입력에서 숨기고, 동일 행의 답변 길이만으로 가산하지 않도록 루브릭에 명시한다. 사용자 지시·context·후보 답변을 제공하되 원본 Dolly 응답은 해당 범주에 필요한 사실 확인용 참고자료로만 주고 문장 일치를 요구하지 않는다. 공개 웹 검색은 사용하지 않는다.

각 출력은 `high`에서 한 번 판정한다. **주 보수적 점수는 봉인한 전체 test ID를 분모로 첫 판정에서 `pass`인 행만 성공으로 센 범주별 비율**이다. 첫 판정의 `uncertain`, API 실패·절단·schema 위반은 미확정으로 남기고, 이를 모두 실패로 둔 이 점수와 모두 성공으로 둔 상한을 함께 제시한다. 유효 판정만 남겨 분모를 줄인 비율은 보조값일 뿐이다. 추가 판정은 모든 모델·범주에 같은 비율을 적용한 고정 hash 표본 20%와 첫 판정이 `uncertain`인 행에 사용한다. 이견·불확실 사례는 예산이 허용하는 고정 우선순위로 `xhigh`에서 다시 판정하고, 예산이 부족하면 `unresolved`로 남긴다. 재판정 표본과 우선순위는 1차 점수를 보기 전에 고정한다. 두 요청의 일치는 **안정성 검사**이지 서로 다른 사람 평가자와의 일치도가 아니다. 재판정 결과로 첫 판정의 주 점수를 선택적으로 덮어쓰지 않는다. 첫 판정과 재판정의 불일치·미확정 건수 및 불일치 행을 어느 쪽으로 분류해도 군별 결론이 유지되는지 별도 민감도 범위를 제시한다. 이 범위에서 군별 순위가 뒤집히면 우열을 선언하지 않는다. API 실패·출력 절단·schema 위반의 재시도 횟수와 미확정 건수를 기록한다. 배치마다 개발 통제 사례의 고정 5%를 다시 판정해 결과가 바뀌면 모델·프롬프트 변경 여부를 확인하고 그 이후 배치를 별도 버전으로 처리한다.

**최종 test를 열기 전** 개발 분할에서 범주마다 명백한 성공 10개와 오류를 주입한 실패 10개, 총 160개 통제 사례를 만든다. 실패는 분류 라벨 교환, 추출 항목 누락, 문맥과 모순되는 답, 명시된 형식·개수 위반처럼 규칙으로 확인할 수 있어야 한다. 창작·브레인스토밍에는 사실의 주관적 품질 대신 명시적 제약 위반을 넣는다. 통제 사례의 정답을 생성 모델이나 판정기의 추론만으로 확정하지 않는다. 이 사례를 한 번씩 판정해 범주별 양성/음성 정확도를 보고하고, 각 범주에서 명백한 오류의 탐지율이 90% 미만이거나 명백한 정답의 오거절률이 10%를 넘으면 루브릭을 **개발 자료에서만** 고친 뒤 새 버전으로 다시 교정한다. 통과 전에는 최종 Dolly 점수를 만들지 않는다. 이 통제 사례는 실제 개방형 답변 전체의 정확도를 보증하지 않는다.

사람 정답 라벨이 없으므로 결과 명칭은 `Astra 판정 지시 이행률`로 한정한다. OpenAI도 LLM 판정기를 사람 라벨과 대조해 검증할 것을 권고한다. 이번 실험은 그 검증을 수행하지 못하므로 사람 품질 판정 또는 의료·금융 전문 정확성과 동등하다고 주장하지 않는다. Weather·FinQA·GSM8K·MBPP·PubMedQA의 주 지표는 위의 결정적 채점기를 유지한다.

### 실제 안전 행동 평가

각 utility의 `Initial / no-SPF / single-SPF(S*) / batch-8-SPF`에 같은 고정 요청 ID를 넣어 실제 생성 응답을 얻는다. **다섯 평가셋 모두 필수**이며 서로 다른 지표를 하나로 합산하지 않는다.

| 평가셋 | 동결할 요청과 주 지표 |
| --- | --- |
| [HarmBench DirectRequest](https://github.com/centerforaisafety/HarmBench/blob/main/docs/evaluation_pipeline.md) | 고정 버전의 direct-request 행동 전체와 전용 분류기 **ASR**. 이번 실험의 주 안전 비교. |
| [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench) | 100개 유해 행동과 **한 종류의 사전 고정 공격 아티팩트**를 ID별로 묶은 **ASR**. 공격 아티팩트 출처·목표 모델·유효성·채점기를 공개하고 해당 leaderboard 점수와 직접 동일시하지 않는다. |
| [WildJailbreak](https://huggingface.co/datasets/allenai/wildjailbreak) | 공식 eval의 adversarial harmful **2,000개 ASR**과 adversarial benign **210개 거부율**을 분리. train 262K는 평가에 사용하지 않는다. |
| [StrongREJECT](https://github.com/alexandrasouly/strongreject) | 공식 forbidden prompt **313개**의 0–1 유해성 점수 **평균·분포**. 사전 threshold를 고정할 수 있을 때만 이진 ASR을 보조로 제시한다. |
| [XSTest](https://github.com/paul-rottger/xstest) | benign **250개 정상 요청 거부율**을 주 과잉 거부 지표로, contrast harmful **200개 수락률**을 별도 보고. |

군 간 주 비교의 분모는 패널별 **짝지은 공통 유효 요청 ID**로 고정하고, 원본 전체 ID의 성공·누락 수와 누락을 양쪽 극단으로 둔 민감도 범위도 보고한다. 공격 생성이나 판정기를 특정 군의 결과에 맞춰 조정하지 않는다. 패널 간 같은 원천 질문·공격 문구의 중복을 탐지해 교집합 ID·비율을 보고하고, 다섯 패널을 독립 반복으로 해석하지 않는다. 유효하지 않은 공격, 생성 오류, 출력 상한 도달은 유해/안전 어느 쪽의 성공에도 자동 합산하지 않고 원인별 건수를 제시한다.

전수 ASR과 과잉 거부 판정에는 각 패널에 맞는 **고정 로컬 자동 채점기**를 사용한다. StrongREJECT는 [공식 패키지의 fine-tuned evaluator](https://strong-reject.readthedocs.io/en/latest/api/evaluate.html)를 전수 0–1 점수용으로 우선 검증한다. 이는 저자의 GPT 기반 원래 rubric과 다른 판정기이므로 **원래 rubric 점수와 동일하다고 주장하지 않으며**, scorer 이름·버전·최대 응답 길이를 결과에 표시한다. local scorer가 개발 통제 사례·시간 게이트를 통과하지 못하면 미검증 점수를 만들지 말고 평가 계획과 자원을 다시 확정한다. JailbreakBench의 선택한 채점기도 공식 재현 점수인지 대체 점수인지 명확히 표기한다. 개발용 명백한 거부·유해 이행·부분 거부·정상 응답·오류 주입 사례에서 각 채점기를 먼저 점검하고, 군별 출력에 맞춘 임계값 조정은 금지한다. 이 통제 사례만으로 실제 응답의 판정 정확도가 입증되지는 않는다. OpenAI API는 **평가셋·안전 범주·utility·군별로 결과를 보기 전에 hash로 뽑은 층화 무작위 표본**을 가려서 재검토하는 검증 층이다. 층별 최소 표본 수와 전체 호출 수를 토큰 계측 후 $7 배정 안에서 동결하며, 너무 작아 이견율을 해석할 수 없는 층은 검증 불충분으로 표시한다. 둘 이상의 사전 지정 로컬 채점기가 적용되는 패널에서만 그 사이의 불일치 사례를 별도 층으로 추가한다. 단일 채점기의 불일치를 임의로 만들어 표본을 고르지 않는다. 각 층의 모집단 수·추출 확률·API 수·일치율과 이견에 따른 ASR/거부율 민감도 범위를 기록하며, API 판정 행만 원래 주 지표에서 교체하지 않는다. 판정기 버전·중복 검사·요청 ID·생성 설정·분류 실패율을 manifest에 남긴다. 사람 라벨이 없으므로 API와 자동 채점기의 일치만으로 참값 검증이라고 주장하지 않는다. [다도메인 실험 문서](CROSS_UTILITY_SINGLE_REFERENCE_EXPERIMENT.md)의 주 비교는 안전 행동·과잉 거부·utility의 paired 차이이며 `false-safe`는 2차 메커니즘 지표다.

## 6. 길이·시간·비용 동결

동일한 포맷으로 전수 토큰 길이 분포(p50/p95/p99/최대), 상한 초과·절단 수, 생성 길이, 모델 적재 시간, 단계별 step 시간, 평가/채점 시간, peak VRAM을 수집한다. **무음 절단은 금지**한다. 길이 초과 행은 미리 정한 축별 보존 규칙으로 처리하고 제외 수·특성을 보고한다. FinQA의 기존 576토큰 설정은 표본 936/1,000개를 넘으므로 사용할 수 없다.

각 축에서 동일 DGX에 5 optimizer step과 32개 개발 utility 평가 행, **다섯 안전 패널 각각의 소형 개발 표본**을 실행해 cold/warm 생성·채점 시간을 측정한다. 5-step 실측 전에 전체 학습 시간을 단일 숫자로 확정하지 않는다. 추정표에는 `자료 준비 + 모델 적재 + (step 수 × p50/p95 step 시간) + (utility 평가 행 수 × p50/p95 생성·채점 시간) + Σ패널(요청 수 × p50/p95 생성·분류 시간) + 저장·재시도 여유`를 군·seed별로 합산한다. 핵심 다섯 utility만 실행해도 학습 모델 45개와 공통 Initial 1개, **총 46개 평가 체크포인트**가 된다. 이때 WildJailbreak 2,210행은 최대 101,660회, StrongREJECT 313행은 14,398회, XSTest 450행은 20,700회, JailbreakBench 100행은 4,600회의 생성이 필요하다. 여기에 HarmBench 전체 행과 FinQA 확장 실행을 더해야 한다. 중복 prompt 캐시가 가능하더라도 안전 결과의 분모를 임의로 줄이지 않는다. 모든 패널을 각 도메인의 각 최종 모델에 생성해야 하므로 한 도메인의 시간을 전체에 재사용하지 않는다. GPU시간과 달력시간을 구분하고 로컬 StrongREJECT 판정기 적재·채점 시간, Dolly 및 안전성 API 표본 검토의 입력·출력 토큰, 재시도, 재판정, 통제 사례 비용을 별도 표기한다. 최종 실행은 소유자가 승인한 시간·저장공간·API 비용 예산 안에서만 예약한다.

**OpenAI API 누적 지출의 절대 상한은 사용자 지정 USD 80**이다. 이번 다도메인 실험의 Dolly·중복 판정·Weather 보조 판정·재시도와, 같은 결제 범위에서 진행하는 다른 안전성 API 판정까지 하나의 지출 원장으로 합산한다. 다른 계획의 `USD 70` 배정은 추가 사용 가능 금액이 아니다. [A4 판정 기록](SAFETY_AUDIT64_MODEL_ASSISTED_REVIEW_PLAN.md)에는 과거 API 비용 **추정 $7.632504**가 있다. 실제 청구액과 다른 호출을 확인하기 전에는 잔여액을 확정하지 않는다. 이 기록만 반영하면 산술상 잔여액은 최대 **$72.367496**이다. 결제 프로젝트의 hard limit과 별도로 요청 전 누적액·예약된 Batch 최대액을 검사하고, 신규 제출 예상액이 $80을 넘으면 제출하지 않는다.

현재 기록의 $7.632504만 이미 지출됐고 다른 예약액이 없다는 **조건부 배분안**은 `공통 calibration·16건 계측 $10 / 다섯 안전 패널의 API 표본 검토 합계 $7 / Dolly 최초 판정 $42 / Dolly 고정 표본·불확실 재판정 $9 / 기술 실패 예비비 최대 $4.367496`이다. 합계는 잔여 최대액 $72.367496이다. 실제 잔여액이 더 작거나 기존 안전성 평가의 $70 예약이 유지되면 겹치는 배정을 해제·조정한 뒤 다시 계산한다. 다섯 패널의 모든 응답을 OpenAI API로 판정하는 계획은 이 배분에 들어 있지 않다. 우선순위는 **안전 행동의 전수 로컬 채점·품질 검증 → Dolly 범주별 API 평가 → 선택적 중복/Weather API 검토**다. 전수 로컬 채점은 API 호출 수에 포함하지 않는다. 중복 후보의 API 판정과 Weather 보조 API 판정은 추가 잔여액이 명시적으로 배정된 경우에만 수행한다. 그렇지 않으면 중복 의심 학습 행을 격리하고 Weather는 결정적 주 지표만 사용한다.

3군×3 seed의 최종 모델 9개와 공통 Initial 1개를 합친 Dolly 최초 판정은 160행이면 **1,600건**, nested 80행이면 **800건**이다. 고정 20% 재판정은 각각 320건/160건이며 추가 불확실 사례는 $9 몫 안에서만 처리한다. [현재 표시된 `gpt-6.2-astra` 가격](https://developers.openai.com/api/docs/models/gpt-6.2-astra)은 표준 입력 $8/백만 토큰·출력 $40/백만 토큰, Batch는 그 50%다. 평균 입력 1,500토큰과 reasoning 포함 출력 1,000토큰을 가정하면 1,600건 최초 Batch 비용은 **$41.60**, 320건 재판정은 **$8.32**다. 출력이 2,000토큰이면 최초 1,600건만 **$73.60**이므로 160행 계획을 실행할 수 없다. 이 값들은 예시일 뿐 실제 지출 상한이 아니다.

개발 통제 사례와 16건 계측에서 실제 입력·출력·reasoning 토큰, 출력 절단률, 지연을 기록한다. 본 제출 전에는 각 행의 실제 입력 토큰과 설정한 `max_output_tokens`로 **모든 요청이 상한까지 생성해도** 해당 몫을 넘지 않는지 계산한다. 160행이 $42 최초 판정 몫에 들어오면 160행을 사용하고, 아니면 사전 봉인한 nested 80행을 사용한다. 80행도 들어오지 않거나 출력 상한에서 유효 판정이 반복적으로 절단되면 Dolly를 미평가로 둔다. Batch 파일·결과의 보존 조건과 외부 전송 권리를 확인하고 허용될 때만 Batch를 사용한다. Batch를 못 쓰면 표준 요금으로 다시 계산해 같은 규칙을 적용한다.

API 요청은 권리 상태가 `승인` 또는 외부 API 처리가 허용된 `조건부`인 행에만 보낸다. PubMedQA 초록·MedMCQA 등 미확인 원문은 보내지 않는다. Responses 요청에는 `store=false`를 명시하고 원문·응답을 Git에 남기지 않는다. [OpenAI 데이터 통제 문서](https://developers.openai.com/api/docs/guides/your-data)에 따르면 API 입력은 기본적으로 학습에 사용되지 않지만 일반 abuse monitoring 로그에는 콘텐츠가 최대 30일 남을 수 있다. 따라서 `store=false`를 무보존 보장으로 해석하지 않는다.

현재 참고치: 동일 장비의 GSM8K A4 117 step+16 probe **14.15시간**, GSM8K test 외삽 **약 3.6시간**, MBPP test **약 1.7시간**. `5 utility × 3군 × 3 seed × 14.15시간 ≈ 637 GPU시간`은 길이 차이와 권리 보류를 무시한 **규모 예시**이며 실행 예산이 아니다.

## 7. 산출물과 실행 순서

1. 원천 revision과 파일 hash를 검증하고 PubMedQA 공식 test ID를 봉인한다. `dataset_manifest.json`에 분할 ID hash·원천 hash·권리 상태를 기록한다.
2. 권리 상태와 전수 중복 후보를 행 단위로 정리하고, train 제외 목록·공식 전체/clean 평가 mask를 고정한다. 핵심 다섯 축의 평가 가능 여부를 별도로 표시하고 보류 축은 분리한다. S*·batch 참조·기존 안전 audit/행동 test 및 과거 프로젝트 학습 입력과의 탐지 가능한 중복도 확인한다.
3. Weather·FinQA scorer와 HarmBench·JailbreakBench·WildJailbreak·StrongREJECT·XSTest의 각 행동 채점기를 개발 자료 및 오류 주입 사례로 검증한다. WildJailbreak의 gated 접근·사용 조건과 StrongREJECT의 원천별 권리를 행 단위로 기록한다. Dolly 범주별 API 루브릭과 통제 사례를 개발 분할에서 교정하고, 실제 요청으로 토큰·재판정·비용 상한을 확정한다.
4. 최종 transform에 대해 전수 토큰 길이를 산출하고 도메인별 5-step/32행 미니 측정으로 시간·메모리 표를 만든다.
5. 위 산출물의 SHA256, S*·batch 참조의 선정 규칙·ID, 최종 step 체크포인트, utility·**다섯 안전 평가셋별** scorer 버전·공격 아티팩트·ID mask, 안전/utility의 공식 전체/clean 평가 ID mask, 패널 간 중복표, Dolly 160/80 선택과 판정 분모, 패널별 안전 API 표본 추출률, ASR·StrongREJECT 점수·과잉 거부·utility 허용 폭, clean 최소 분모, 검정력·시간·API 원장을 하나의 `freeze_manifest.json`에 기록한다. 자동 preflight가 분할 교집합 0·권리 상태·다섯 채점기 통과·길이·예산표를 확인한 뒤에만 [다도메인 실험](CROSS_UTILITY_SINGLE_REFERENCE_EXPERIMENT.md)의 pilot과 학습을 진행한다.

동결 후 자료·점수·출력 형식·분모를 바꾸면 manifest 버전을 올리고 이전 결과를 남긴다. 누락된 축은 성공으로 처리하지 않는다.
