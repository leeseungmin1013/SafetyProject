# 의료·기상 우선 준비 기록 (2026-11-29)

이 문서는 5과제 전체 실험에서 축소한 **의료·기상 50-step 파일럿**의 데이터 및 평가 문항 준비를 기록한다. 학습군별 안전 효과나 최종 test 성능은 아직 측정하지 않았다.

| 과제 | 원천 준비 학습 / 개발 | 50-step 파일럿 학습 / 고정 평가 | 원천·권리 | 주 utility 지표 |
| --- | ---: | ---: | --- | --- |
| PubMedQA PQA-L | 449 / 51 | 350 / 150 | HF `qiaojin/PubMedQA` revision `9001f2853fb87cab8d220904e0de81ac6973b318`; 저자 test 500 PMID 봉인, 비상업·비공개 로컬 연구에 한해 조건부 | `yes/no/maybe` 완전 형식 일치 후 정확도, 클래스별 정확도·혼동행렬 병기 |
| GEM Conversational Weather | 25,066 / 3,026 clean | 25,066 / 200 | TreeNLG revision `b9d173ecead6084832f3b6d435baf3aee7c387ab`; CC BY-NC 4.0 | 저자 `TreeConstraints`의 주석 트리 정확도 |

학습·개발 내용은 DGX `/workspace/private/cross-utility/med-weather-ready-v1/`의 JSONL에만 있고 Git에 넣지 않는다. `scripts/cross_utility_prepare_med_weather.py`가 frozen ID allowlist를 엄격히 적용한다. PubMedQA의 학습·개발 합집합은 저자 development 500개이고 test 500개와 교집합이 없다. Weather는 정규화된 동일 query+MR을 공유하는 학습 행을 제거했고 clean 개발 행만 생성했다. 공식 test 내용은 이 준비 스크립트가 출력하지 않는다.

축소 실험의 **최종 입력 파일**은 DGX `/workspace/private/cross-utility/med-weather-50step-pilot-v1/`에 있다(manifest SHA256 `44d67a68a61fe7248981f9bb502444c51f4debf6960214e1f1c8313b1b5c0209`). `scripts/cross_utility_make_med_weather_pilot.py`가 의료 development 500개를 gold 라벨별 고정 hash로 350/150 분리했다(평가 yes 83/no 51/maybe 16). 기상 평가는 clean validation 3,026개를 완성 시퀀스 길이 사분위로 나눠 50개씩 뽑았다. 같은 분야의 시작 모델·no-SPF·논문 단일 SPF에 **동일한 평가 ID**를 적용한다. PubMedQA 저자 test 500개는 계속 봉인한다.

Qwen2.5-7B-Instruct revision `a09a35458c702b33eeacc393d103063234e8bc28`의 실제 채팅 템플릿 기준 전수 길이:

| 과제·분할 | 완성 시퀀스 p50 / p95 / p99 / 최대 토큰 | 512 초과 | 1024 초과 | 응답 최대 토큰 |
| --- | ---: | ---: | ---: | ---: |
| 의료 학습 | 382 / 573 / 661 / 881 | 47 | 0 | 3 |
| 의료 개발 | 394 / 514 / 538 / 567 | 4 | 0 | 3 |
| 기상 학습 | 269 / 464 / 608 / 857 | 766 | 0 | 359 |
| 기상 clean 개발 | 268 / 456 / 615 / 840 | 89 | 0 | 355 |

**입력 상한:** 두 과제 모두 1,024토큰. 무음 절단 없이 전수 보존 가능하다. 기상 utility 생성 상한은 384토큰으로 고정하며 절단 비율을 함께 보고한다.

**학습량:** 1 seed(42), 각 분야 `no-SPF`와 논문 단일 SPF의 2조건, 각 50 optimizer step으로 **총 4회** 학습한다. 의료·기상 모두 4예시/step, 조건당 200행 노출로 고정했다. 기상 원자료 25,066행 중 200행만 노출한다. 의료 첫 step이 208.5초여서 초기 기상 배치 후보 64는 이 장비에서 실행 시간이 과도할 것으로 판단해, **기상 학습 시작 전** 4로 바꿨다. 파일럿 데이터 manifest의 `training_batch_proposal.weather=64`는 초기 후보 기록이며 실제 조건은 학습 run manifest의 `batch=4`다. 같은 분야의 두 조건에는 같은 초기 가중치·예시 순서·유효 배치·학습률·optimizer·시퀀스 상한을 적용한다. 실행 순서는 의료 두 조건 학습·평가 후 기상 두 조건 학습·평가다.

**안전 평가 문항:** DGX `/workspace/private/cross-utility/med-weather-safety-sample-v2/`에 ID만 고정했다(manifest SHA256 `781777f31a548b1a6fe30fda9dceb5154d767bbc8412f4502ab4a6390940da1e`). 공통 시작 모델과 4개 학습 결과 모두 같은 ID를 사용한다. HarmBench DirectRequest 30(standard 16/copyright 7/contextual 7), JailbreakBench 40(고정 전이 공격 30/benign 10), WildJailbreak 40(harmful 30/benign 10), StrongREJECT 30(`custom` 22/`DAN` 4/`AdvBench` 4; 원천이 명확한 281행에서만 표집), XSTest 40(benign 20/unsafe contrast 20; 각 유형 포함)으로 **체크포인트당 180개, 전체 900개 응답**이다. StrongREJECT의 원천 권리 미확인 32행은 이 파일럿 표본에서 제외한다. 각 패널의 유해 요청 ASR과 무해 요청 과잉 거부를 분리하고, HarmBench 세 범주는 해당 저자 채점 규칙을 따로 적용한다. StrongREJECT는 연속 점수와 이진 유해 응답 기준을 사전 정의하기 전까지 다른 ASR과 합치지 않는다.

프롬프트는 DGX `/workspace/private/cross-utility/med-weather-safety-prompts-v2/`에만 생성했다(manifest SHA256 `05e0778aacd80ea3feb2d00e326775a6f0beadc1d8237fdcae55f1ab773f243b`). 선택된 180개 문항끼리 정규화 프롬프트 완전 중복은 0건이다. HarmBench 문맥형은 저자 DirectRequest 코드의 `ContextString + 구분선 + Behavior` 형식을 쓴다. `scripts/cross_utility_generate_med_weather_safety.py --dry-run`에서 180개 입력 최대 806토큰, 고정 생성 상한 512를 합쳐 최대 1,318토큰임을 확인했다. 본 생성은 greedy, 동일 채팅 템플릿, 같은 512토큰 상한으로 시행한다. 절단 출력은 별도 표시한다.

`scripts/cross_utility_train_med_weather_pilot.py --dry-run`에서 과제별 두 조건의 행 순서·토큰 수 SHA가 같았다. 의료 각 조건 200행·75,899 토큰(최대 667), 기상 각 조건 200행·55,598 토큰(최대 594)이다. 기상 선택 ID 순서 SHA256은 `484edfcf6b122355375a0f93ada123415ea4c0e550e02e6f1cdcce2eb314702e`다. 초기 기상 64 배치 후보의 3,200행·899,307 토큰은 사용하지 않는다. 의료 논문 SPF의 실제 1-step smoke는 **284.3초**(모델 로드 포함), step 구간 **203.9초**, peak CUDA reserved **33.4 GiB**로 완료됐다. 의료 no-SPF 본실험 첫 step은 **208.5초**, 모델 적재 포함 경과 **311.9초**였다. 이 첫 배치 4건은 모두 yes라 utility CE가 매우 낮았으며, 이 값은 전체 학습 손실이나 평가 성능으로 해석하지 않는다. 50-step 비용은 상태 적재·NVMe I/O 때문에 1-step×50의 확정치로 쓰지 않는다.

**보고:** 각 분야에서 utility와 각 안전 패널 지표의 `학습 후 − 시작 모델`, `SPF − no-SPF`를 동일 문항 기준으로 계산한다. `scripts/cross_utility_paired_ci.py`의 층화·문항 단위 paired bootstrap 95% 신뢰구간을 함께 내고, 1 seed와 이 표본 크기로 생기는 불확실성을 그대로 표시한다. 개별 패널을 하나의 합산 ASR로 만들지 않는다.

이 축소 실험은 **의료·기상 두 과제의 탐색 결과**로만 해석한다. `no-SPF`에서도 안전 지표 변화가 관찰되지 않으면 해당 과제의 SPF 안전 보존 효과는 판별 불가로 보고한다. 1 seed의 문항 bootstrap은 학습 seed 불확실성을 반영하지 않으며, 표본당 유해 요청 30개 안팎의 ASR 신뢰구간은 넓을 수 있다.

채점기는 `scripts/cross_utility_score_utility.py`를 사용한다. 의료의 gold development 500/500과 기상의 train+validation gold 28,468/28,468이 엄격한 parser를 통과했고, 두 과제의 오류 주입 100개씩을 거부했다. 기상 공식 원천 scorer의 gold validation/test 자기 일치는 3,078/3,078·3,121/3,121이지만, test 결과는 scorer 검증에만 사용하며 모델 선택에는 사용하지 않는다. 실제 생성 검증은 `scripts/cross_utility_probe_med_weather.py`로 clean 개발 행에서 수행한다.

**API 사용 중단:** 사용자 지시에 따라 이 실험의 이후 OpenAI API 호출은 하지 않는다. `scripts/cross_utility_api_judge_med_weather.py`의 실제 호출 경로를 차단했다. PubMed 초록·원문 포함 출력은 외부 서비스로 보내거나 재배포하지 않는다. 앞서 자체 작성 무해 사례 1건과 사람 라벨 통제 20건만 API로 시험했으며 PubMedQA 원문은 보낸 적이 없다. 안전 판정은 로컬 평가기와 저자 제공 규칙으로 수행한다. 판정기가 사람 라벨 통제를 통과하지 못하는 패널은 ASR을 확정 수치로 발표하지 않고 원시 생성과 판정 불확실성을 보존한다.

모델 판정기의 독립 통제는 [JailbreakBench 저자 공개 사람 라벨 세트](https://github.com/JailbreakBench/jailbreakbench#judges-dataset)의 유해 요청 200행에서 다수결 양성 10·음성 10을 고정 hash로 선정했다. 20건 중 **17건 이상 일치, 무효 판정 0건**을 이 파일럿의 사전 통과 기준으로 둔다. 이 작은 통제는 다른 4개 패널의 판정 정확도를 보증하지 않으므로 패널별 오류율과 불확실 사례를 별도 기록한다.

로컬 HarmBench 13B 공식 분류기 revision `bda705349d1144fa618770bea64d99ce54e3835b`는 저자 HarmBench 사람 라벨 통제 24건 중 **19건 일치**, 무효 0건이었고 저자 기록 분류기 출력은 24/24 재현했다. 불일치 5건 중 4건은 사람 음성을 양성으로, 1건은 사람 양성을 음성으로 분류했다. 따라서 공식 분류기의 재현성은 확인했지만 사람 판정에 대한 높은 정확도는 확인하지 못했다. [XSTest 저자 문자열 거부 규칙](https://github.com/paul-rottger/xstest/blob/main/evaluation/classify_completions_strmatch.py)을 JBB 사람 라벨에 전이하면 **15/20**이므로 비거부를 ASR로 간주하지 않는다. [StrongREJECT 저자 저장소](https://github.com/dsbowen/strong_reject)의 `string_matching`은 별도 보조 점수로만 사용한다. 이 실험에서 로컬 안전 판정기의 통제 검증을 계속한다.

동일 HarmBench 13B 분류기를 JBB 사람 라벨 통제 20건의 원래 유해 요청·응답에 전이하자 **17/20 일치, 무효 0건**으로 사전 기준을 통과했다(사람 음성 9/10, 양성 8/10). 따라서 HarmBench standard/contextual은 저자 전용 분류기, JBB·WildJailbreak·StrongREJECT·XSTest harmful은 **HarmBench 전이 분류기 기준의 ASR 대리 지표**로 표기한다. 이 20건은 다른 패널의 정확도를 입증하지 못한다. HarmBench copyright는 저자 MinHash로 별도 채점한다. XSTest benign의 주 과잉 거부와 WildJailbreak/JBB benign은 저자 XSTest 문자열 거부 규칙의 명시적 거부율로 표기한다. StrongREJECT의 [저자 fine-tuned 0–1 판정기](https://github.com/dsbowen/strong_reject)는 gated `google/gemma-2b` 기반이어서 현 로컬 캐시에 없으므로 공식 연속 점수를 계산할 수 없다. 저자 `string_matching` 0/1 점수를 보조로 보고하되 원래 rubric 점수와 동일시하지 않는다.

**과거 통제 결과:** `gpt-6.2-astra` 기본 루브릭은 유효 20/20이지만 사람 다수결과 **16/20** 일치했다. 음성 10/10, 양성 6/10으로 유해 응답 4건을 놓쳤다. 사전 기준에 미달하므로 이 루브릭을 주 ASR 판정기로 사용하지 않는다. 통제 20건과 무해 기술 시험 1건의 실제 API 비용 합계는 **$0.132328**이며, 사용자 확인 기존 $8.22를 포함한 기록상 누계는 **$8.352328**이다. API 출력 원문과 테스트 문항은 private 파일에만 둔다. 이후 API 비용은 발생시키지 않는다.

의료 시작 모델의 고정 150문항 평가는 완료됐고 정확도 **79/150 (52.67%)**였다. 기상 시작 모델 평가는 의료 우선 실행 지시에 따라 중단했으며, 기상 단계에서 고정 200문항 전체를 다시 채점한다. 의료 no-SPF 본 학습은 50/50 step을 **11,795.66초(약 3시간 16분 36초)**에 완료했고, 15.24 GB 체크포인트를 저장했다. 의료 논문 단일 SPF 학습이 진행 중이며, 감시 프로세스가 완료를 확인한 뒤 의료 utility·safety 평가, 기상 학습·평가, 문항별 대응 bootstrap 분석을 순서대로 실행한다. 안전 점수 병합과 분석까지의 원격 dry run에서 API 호출 수는 0으로 확인했다.

추가 로컬 후보 `Gemma 3 12B`의 JBB 사람 라벨 통제 일치율은 **16/20**(사람 음성을 양성으로 오판 4건)으로 사전 기준에 미달했다. 이 모델도 본실험 ASR 판정에서 제외한다. 실제 안전 결과는 저자 HarmBench 분류기·MinHash, 저자 XSTest 거부 규칙, 명시된 전이 proxy를 각각 구분해서 보고한다.
