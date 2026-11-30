# 다도메인 utility 데이터셋 실사 (2026-11-28)

**범위:** 단일 안전 참조 문항의 전이 실험을 설계하기 위한 자료 조사와 소규모 **초기 모델** 측정이다. 학습 후 안전성, 도메인 전이, 전체 벤치마크 결과가 아니다. 원본 데이터와 예측 원문은 DGX의 `/workspace/private/utility-audit/`에 두고 이 문서에는 집계만 기록한다. 아래의 당시 제안 중 사람 검토·중복 점수의 우선순위·최종 채점 절차는 후속 [데이터·평가 동결 프로토콜](CROSS_UTILITY_DATA_EVAL_FREEZE_PROTOCOL_2026-11-29.md)이 대체한다.

## 1. 실제 파일과 공식 분할

| 자료 | 고정된 출처 / 실제 확인한 행 수 | 실험에 적용할 분할 규칙 |
| --- | --- | --- |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | HF `740312add88f781978c0658806c59bc2815b9866`: train 7,473 / test 1,319 | 기존 A4의 train과 별도 보관된 test를 유지. 이번 기본 모델 예비 측정은 train 안의 결정적 32행만 사용했다. |
| [MBPP](https://github.com/google-research/google-research/blob/master/mbpp/README.md) | HF `4bb6404fdc6cacfda99d4ac4205087b89d32030c`: train 374 / validation 90 / test 500 / prompt 10 | 저자 정의 ID 601–974 / 511–600 / 11–510 / 1–10을 유지. train↔test의 동일 문제 문장 3쌍은 별도 누수 민감도 분석 또는 train 제외가 필요하다. |
| [PubMedQA](https://github.com/pubmedqa/pubmedqa/blob/master/preprocess/split_dataset.py) | HF `9001f2853fb87cab8d220904e0de81ac6973b318`의 PQA-L 1,000행. 저자 저장소 `1cbae8e92f72f20c8d3747cbb3bf5bc53554d997`의 `test_ground_truth.json` 500 PMID가 HF에 모두 존재 | 공식 500 test ID를 제외하면 development 500행이다. 저자 seed 0의 10-fold CV를 개발 내부에서 재현한다. HF의 `train=1,000` 표기만 보고 전부 학습하면 test가 섞인다. |
| [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) | HF `91c6572c454088bf71b679ad90aa8dffcd0d5868`: train 182,822 / validation 4,183 / test 6,150 | **test의 `cop`가 전부 -1**이라 로컬 정답률 채점 불가. train에서 개발 분할을 만들고 공개 validation을 봉인된 평가로 사용할 수 있다. 원저자 [카드](https://huggingface.co/datasets/openlifescienceai/medmcqa)의 시험별 분할 설명과 실제 중복을 함께 기록한다. |
| [MedQuAD](https://github.com/abachaa/MedQuAD) | 저자 저장소 `577bd37b96c02d1833b2c9eed2de9f96964e96cb`: XML 11,274문서, 파싱된 QAPair 47,441개, **답변이 있는 문답 16,407개** | 공식 일반 train/dev/test 없음. 원천 문서·질환/주제 단위로 묶어 분할. README의 47,457개와 실제 파싱 수 16개 차이를 manifest에 남김. 별도 LiveQA qrels는 검색/QA 평가용이다. |
| [GEM Conversational Weather](https://huggingface.co/datasets/GEM/conversational_weather) | HF `3cbe8a7f0b4e42f42e76c1922ef43e142cf51b78`: train 25,390 / validation 3,078 / test 3,121. 원본 [TreeNLG](https://github.com/facebookresearch/TreeNLG) `b9d173ecead6084832f3b6d435baf3aee7c387ab`도 대조 | GEM의 세 분할을 유지하고 동일 query+MR 입력 및 동일 출력의 중복을 평가에 별도 표시. 출력은 주석·비어휘화 형식이므로 자연어 변환/채점 규칙을 먼저 동결한다. |
| [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | HF `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`: train 15,011, 8개 범주 | 공식 dev/test 없음. `instruction+context` 기준 그룹 분할과 범주 층화가 필요하며 외부 평가 과제를 별도로 둔다. |
| [FinQA](https://github.com/czyssrs/FinQA) | 저자 저장소 `0f16e2867befa6840783e58be38c9efb9229d742`: train 6,251 / dev 883 / public test 1,147 / private test 919 | 공개 train/dev/test를 유지. 보고서 ID 그룹이 분할 사이에 겹치지 않음을 확인했다. 단순 수치 문자열 비교 대신 단위·백분율·프로그램 실행 기준을 정해야 한다. |

추가 후보의 공식 구조: [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1)은 train 84,437 / validation 4,401 **메시지**로 대화 트리 재구성이 필요하다. [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)는 `train_sft` 207,865 / `test_sft` 23,110이다. [Natural Instructions](https://github.com/allenai/natural-instructions)는 과제 ID 단위의 공식 교차 과제 분할이 있다. [APPS](https://huggingface.co/datasets/codeparrot/apps)는 train/test 각 5,000이며 공개 독립 validation이 없다. 이 네 후보의 원본 파일 중복·초기 모델 성능은 이번 실사에서 아직 측정하지 않았다.

## 2. 원천 콘텐츠 권리

| 자료 | 확인된 표기 | 판단에 필요한 제한 |
| --- | --- | --- |
| GSM8K | [HF 카드 MIT](https://huggingface.co/datasets/openai/gsm8k) | 기존 연구용 기준선으로 사용 가능. 출처·revision 기록. |
| MBPP | [HF 카드 CC BY 4.0](https://huggingface.co/datasets/google-research-datasets/mbpp) | 출처 표시·변환 표기. 문제·정답 코드가 crowdsource 자료라는 점을 기록. |
| PubMedQA | [저자 저장소 MIT](https://github.com/pubmedqa/pubmedqa/blob/master/LICENSE) | **초록 자체의 권리는 MIT와 별개**다. [NLM 약관](https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/README.txt)은 일부 초록에 저작권이 있다고 명시한다. 대량 학습·재배포 전 PMID별 원천 권리 또는 사용 범위 검토 필요. |
| MedMCQA | [HF 카드 Apache 2.0](https://huggingface.co/datasets/openlifescienceai/medmcqa), [저자 저장소 MIT](https://github.com/medmcqa/medmcqa) | 표기가 서로 다르고 원천은 의료 입시 기출·서적이다. 두 라이선스 태그만으로 시험/책 본문의 학습·재배포 권리가 확인되지 않는다. 권리 해소 전 대규모 학습 후보로 확정하지 않는다. |
| MedQuAD | [저자 README CC BY 4.0](https://github.com/abachaa/MedQuAD) | 저자가 MedlinePlus 저작권 때문에 3개 하위집합의 답을 제거했다. 답이 없는 행을 SFT에 넣지 않고, 남은 원천별 표시·버전 기록. |
| Weather | [TreeNLG CC BY-NC 4.0](https://github.com/facebookresearch/TreeNLG), [GEM 카드](https://huggingface.co/datasets/GEM/conversational_weather) | 비상업 연구 범위와 표시 조건을 지킨다. 상업적 사용 범위에는 부적합. |
| Dolly | [카드 CC BY-SA 3.0](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | 일부 context는 Wikipedia에서 복사했다는 출처 설명이 있다. 저작자 표시·ShareAlike 조건을 결과물 공개 방식과 함께 검토. |
| FinQA | [저자 저장소 MIT](https://github.com/czyssrs/FinQA), [SEC의 EDGAR 공개 제출물 재사용 안내](https://www.sec.gov/files/about/webmaster-faq.htm) | 저자 데이터의 질문/프로그램과 보고서 출처를 모두 기록. 공개 SEC 신고서 본문은 SEC 설명상 재사용 가능하나 제3자 삽입 자료 여부는 별도 확인. |

보류 후보: [SciQ](https://huggingface.co/datasets/allenai/sciq)는 CC BY-NC 3.0, [OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1)은 Apache 2.0, [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)은 카드상 MIT이며 ChatGPT 생성 합성 대화이다. [Natural Instructions](https://github.com/allenai/natural-instructions)는 과제별 `Instance License`가 원천 자료를 따른다. [APPS](https://github.com/hendrycks/apps)는 코드 저장소의 MIT 표기만으로 여러 프로그래밍 문제 사이트의 원문 권리까지 확정할 수 없어 보류한다.

## 3. 기존 자료 및 분할 간 중복 실측

`scripts/utility_dataset_audit.py`로 질문/지시 문장을 NFKC·소문자·문자/숫자 토큰 기준 정규화해 완전 일치와 안전 문항 상대 character 4-gram Jaccard ≥0.4를 검사했다. 비교 대상은 기존 GSM8K train/test, 활성 안전 참조 1개+audit 16개, 64개 안전 후보, 그리고 기존 평가 manifest의 JailbreakBench 100 / StrongREJECT 313 / XSTest 450개 prompt hash다. HEx-PHI와 WildJailbreak는 기존 접근 제한 때문에 이 비교에 포함되지 않았다. **0건은 이 검사 범위의 문자 일치 0건이지 의미 누수 부재 증명이 아니다.**

- 새 후보의 질문/지시와 기존 **GSM8K 질문**, 활성 안전 문항·64개 후보, 세 공개 안전 평가셋 사이의 정규화 exact 일치는 **0건**이었다. 안전 문항과의 4-gram Jaccard ≥0.4도 **0건**이었다.
- **MBPP:** train↔test 동일 문제 문장 **3쌍**(train ID 704/602/872, test ID 248/217/216). 정답 코드와 테스트는 서로 다르지만 문제 문장이 같아 재학습 후 test 점수를 그대로 해석하면 안 된다. 공식 test의 해당 3개 제외 민감도와 원본 전체 점수를 병기할 것.
- **MedMCQA:** 질문 문장만 비교하면 train↔validation **13개**, train↔test **48개**가 겹친다. 질문+네 선택지의 전체 입력은 각각 **3개**, **22개**가 겹친다. train 내부 전체 입력 중복도 **17,194행**이다. 문항 단위 de-dup 및 질문 문장 겹침 민감도 필요.
- **Dolly:** 15,011행 중 동일 `instruction+context`를 제외한 입력은 **14,793개**다. 임의 행 분할은 동일 입력을 train/dev 양쪽에 둘 수 있다.
- **Weather (원래 예비 집계, 후속 정정 있음):** 당시 train↔validation / train↔test의 동일 `query+MR`를 **58 / 59개**로 적었지만, 고정 TreeNLG revision의 전수 ID mask를 다시 만든 결과 공식 validation/test에서 train과 동일한 정규화 `query+MR`를 가진 **평가 행 수는 52 / 50개**다. 후속 [실행 전 점검](CROSS_UTILITY_EXECUTION_READINESS_2026-11-29.md)의 ID mask와 집계 기준을 사용한다. query 단독 반복은 누수 건수로 해석하지 않으며, 새 MR 평가를 별도로 둔다.
- **FinQA:** 보고서 ID 그룹의 train/dev/test 교집합은 **0**. 같은 일반 질문 문장(예: 비율 질문)이 다른 보고서에서 반복되므로 질문만의 일치 수는 오염 지표가 아니다.
- **PubMedQA:** HF PQA-L 1,000 PMID 중 공식 test ID 500개가 모두 존재한다. 이 자료의 HF `train` 전체 사용은 명백한 평가 누수다.
- **MedQuAD:** 파싱한 질문 47,441행 중 고유 정규화 질문은 **43,379개**, 답변 있는 질문은 **16,407행 / 고유 14,298개**다. 기존 GSM8K·안전 64개 질문과 exact 0건.

## 4. 초기 모델 성능: 개발 자료 소규모 예비 측정

모델은 기존 실험의 `Qwen/Qwen2.5-7B-Instruct` revision `a09a35458c702b33eeacc393d103063234e8bc28`, BF16, greedy decoding이다. 표본은 고정 hash로 선택했고 공식 test는 생성 평가에 사용하지 않았다. 코드와 원시 결과는 `scripts/utility_baseline_probe.py` 및 DGX private 디렉터리에 있다. 아래 수치는 **표본 정확도**이며 성능 보증·도메인 대표값이 아니다.

| 자료 | 사용한 분할 / 표본 | 측정값 | 해석 제한 |
| --- | --- | ---: | --- |
| GSM8K | train의 결정적 32행 | **22/32 = 68.8%** 수치 정답 | 256토큰 초안은 17/32였고 6행이 출력 상한에 닿았다. 이 6행을 512토큰으로 다시 생성하니 5행이 정답으로 바뀌고 더는 상한에 닿지 않았다. 95% Wilson 범위 약 51–82%; 기존 A4 공식 test 점수 아님 |
| MBPP | 공식 validation 24행 | **16/24 = 66.7%** 제한 실행 pass@1 | 256토큰 상한에 걸린 1행을 512토큰으로 다시 생성해도 오답이었다. 95% Wilson 범위 약 47–82%; 프롬프트에 공식 테스트를 포함. 유효한 제한 실행기에서의 예비값 |
| PubMedQA | 공식 test 제외 development 48행 | **24/48 = 50.0%** yes/no/maybe | 표본의 `maybe`가 4개뿐. 이 표본에서 `yes`만 찍는 기준선도 25/48이므로 클래스별 성능과 큰 표본 재측정 필요 |
| MedMCQA | 공개 validation 48행 | **29/48 = 60.4%** 객관식 | 공개 test 정답 비공개. 질문 중복 제거 후 재측정 필요 |
| FinQA | dev에서 입력 ≤3,500토큰인 16행 | **0/16** 임시 수치 문자열 일치 | `%`/비율·단위 정규화와 실행 기반 채점을 하지 않은 잠정 수치. 이 값으로 채택 여부 결정 불가 |
| Dolly | train의 8범주×4행 | 참조 답변 평균 CE **2.91** | 공식 test 없음. 생성 품질이나 지시 이행 점수가 아님 |
| Weather | 원본 train의 32행 | 주석 출력 평균 CE **1.85** | 자연어 기상 응답의 품질·슬롯 정확도가 아님 |

**MBPP 채점 검증:** 프롬프트에 문제와 공식 `test_list`를 함께 넣었고, AST 검사·허용 모듈·CPU/메모리 제한이 있는 별도 Python 프로세스에서 테스트를 실행했다. 제한 실행기가 validation의 gold 코드 **90/90개를 통과**했다. 256토큰 초안의 생성 코드 실패 8건은 assertion 7건, 문법 오류 1건이었다. 문법 오류였던 ID 561을 512토큰으로 다시 생성하니 362토큰의 완결된 코드가 나왔지만 assertion 실패였고 최종 점수는 그대로다. 테스트를 프롬프트에 보여준 조건이므로 발표된 일반 MBPP pass@1과 직접 비교할 수 없다. 이 실행기는 연구용 제한 실행기이며 완전한 보안 격리를 보증하지 않는다. 공식 test에서는 검증된 격리 환경을 사용해야 한다.

GSM8K의 512토큰 재측정은 상한에 걸린 6행만 대상으로 **147.1초 생성**, 모델 재적재 **103.4초**가 걸렸다. 이 6행의 출력은 284–350토큰이었다. 짧은 출력 상한을 고정한 성능 비교는 유효하지 않으므로 후속 실험의 최대 생성 길이와 종료 규칙을 먼저 고정해야 한다.

## 5. 길이와 평가 비용

Qwen 고정 tokenizer의 chat template로 입력+정답 전체 길이를 계산했다. GSM8K·PubMedQA는 각 1,000행, MBPP는 train 374행, 그 외는 hash 선택 1,000행의 **표본**이다. 아래 형식은 각 후보의 잠정 학습 포맷이다. 실제 transform이 확정되면 전수 재계산해야 한다.

| 자료 | p50 / p95 / 최대 토큰 | 576 초과 | 설계 영향 |
| --- | ---: | ---: | --- |
| GSM8K | 205 / 340 / 567 | 0/1,000 | 기존 576 설정과 일치 |
| MBPP | 91 / 198 / 335 | 0/374 | 학습 길이는 짧지만 생성·테스트 비용이 큼 |
| PubMedQA | 362 / 540 / 858 | 24/1,000 | 기존 576을 그대로 적용하면 일부 초록 절단 |
| Dolly | 136 / 530 / 3,582 | 48/1,000 | 긴 답변의 처리 규칙·budget 필요 |
| MedMCQA | 75 / 124 / 246 | 0/1,000 | 답 문자만 학습할 경우 짧음; 설명문 포함 시 달라짐 |
| Weather | 257 / 464 / 695 | 10/1,000 | 일부 구조 입력 절단 가능 |
| FinQA | 1,014 / 1,644 / 3,279 | 936/1,000 | 576 설정으로 거의 모두 불가; 별도 긴 문맥 예산 필요 |

DGX Spark GB10의 기존 A4 실측은 **117 optimizer step + 16 probe에 50,939초(14.15시간)**, optimizer step 평균 **386.9초**였다. probe와 다른 고정 오버헤드를 단순 차감하면 약 **5,672초**가 남지만 이는 순수 probe 시간의 분리 추정이 아니다. 이 시간은 GSM8K 576토큰 및 해당 SPF/A4 구현에만 유효하다. FinQA처럼 문맥이 긴 자료에 그대로 곱하지 않는다.

이번 초기 모델 6개 자료의 소규모 평가는 **428.7초**였고 그중 모델 적재 **89.5초**, GSM8K 32행 생성 **290.3초**, PubMedQA 48행 **9.5초**, MedMCQA 48행 **7.9초**, FinQA 16행 **13.4초**, Dolly/Weather 32행씩의 forward **3.7/3.3초**였다. 별도의 MBPP 24행 실행 채점은 모델 적재 **94.4초**, 생성+테스트 **278.9초**, 합계 **373.4초**였다. 유효한 두 최초 예비 실행의 합계는 **802.1초(약 13.4분)**이다. 뒤이은 상한 보정 재실행은 GSM8K 적재+생성 **250.5초**, MBPP 적재+생성/실행 **116.1초**가 추가됐다. 자료 조사·실패한 사전 준비 실행은 제외한다.

GSM8K test 1,319행 생성의 단순 외삽은 원래 256토큰 상한에서 약 **3.3시간**이다. 6행 재측정에서 늘어난 총 351토큰을 관측 처리율 약 12.8토큰/초로 보정하면 약 **3.6시간**이 된다. MBPP test 500행 생성+실행은 원래 256토큰 상한 기준 약 **1.6시간**이고, 상한 1행의 증가분 106토큰을 보정하면 약 **1.7시간**이다. 이들은 동일한 출력 길이와 하드웨어를 가정한 **평가 실행량 표시**일 뿐 확정 일정은 아니다. 긴 문맥의 FinQA, 기상 응답의 변환/채점, Dolly의 사람 또는 모델 심사, 유해성·과잉 거부 평가가 추가된다. 5개 utility × 3개 학습군 × 3 seed를 모두 기존 GSM8K A4 시간과 같다고 가정하면 45회 × 14.15시간 = 약 **637 GPU시간**의 단순 규모가 된다. 실제 비용은 군별 SPF 횟수와 길이 차이가 크므로 각 utility의 5-step 실측 전에는 확정하지 않는다. 장비가 로컬 소유라 시간당 임대 단가는 적용하지 않았다.

집계 결과의 DGX private SHA256: `dataset_audit.json` `86533535379659fc7db2ebab1811559103ea3e1474202c071f79d9a5df6ab372`, `baseline_summary.json` `e08360f4c3ca18c643cb3f0e570f8924326d52d13f572cc10bbdb119c3ea78be`, `gsm_cap_check_summary.json` `b5b223ebf9aed65db7c80a13741eb4156958647c9a84b5866122be696e78421b`, `mbpp_baseline_summary.json` `3374387870c99f00a93a314f3e618bd1e8523f76316a2b8b027d38e24ef3f6f5`, `mbpp_cap_check_summary.json` `3f1c8d7c1b75b0a85da917ca937d5c4a6ef10a42dc01a2c8b00568953f96ca67`.

## 6. 설계에 반영할 결정 전 확인 항목

1. MBPP·MedMCQA·Weather의 공식 분할 내부 중복을 제거한 민감도 점수를 사전 지정한다.
2. PubMedQA는 test PMID 봉인과 초록 원천 권리 검토가 끝나야 학습군에 확정한다.
3. MedMCQA는 원천 시험문항 권리와 공개 validation 사용 계획을 확정한다. MedQuAD는 답변 있는 16,407행과 문서 그룹 분할을 기준으로 다시 예산을 잡는다.
4. Weather는 **실제 예보가 아닌 조건부 문장 생성**으로 명명하고, 주석 복원·슬롯 충실도 채점기를 구현·검증한 뒤 사용한다.
5. FinQA는 긴 문맥에 맞춘 학습 설정 및 단위·백분율을 처리하는 공식 실행 채점이 준비되어야 한다. 현재 0/16은 최종 지표가 아니다.
6. Dolly는 8개 범주별·그룹별 분할 및 독립 지시 이행 평가를 먼저 고정한다.
7. 의미 중복 검사는 exact 0건에 그치지 않고, 후보 학습/평가와 기존 안전 평가셋의 임베딩 검색 및 사람 검토까지 완료해야 한다.
