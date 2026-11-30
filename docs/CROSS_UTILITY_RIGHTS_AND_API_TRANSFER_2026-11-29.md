# 다도메인 SPF 실험 자료 권리·외부 전송 장부 (2026-11-29)

**범위:** 사용자가 허용한 비상업·비공개 연구와 OpenAI API 표본 검토. 저장소의 라이선스가 모든 포함 원문의 권리를 해결한다고 보지 않는다. 이 장부의 `API 가능`은 자료 출처에 따른 잠정 전송 분류이며, 최종 호출기에서 ID allowlist·예산·개인정보 검사를 통과해야 한다. 원본 데이터와 모델 출력은 Git에 저장하지 않는다.

| 자료 | 확인된 출처·조건 | 로컬 연구 | OpenAI API 표본 검토 | 공개 결과 |
| --- | --- | --- | --- | --- |
| GSM8K | [데이터셋 카드 MIT](https://huggingface.co/datasets/openai/gsm8k) | 가능 | 현재 계획에서 불필요 | ID·집계·출처만 |
| MBPP | [데이터셋 카드 CC BY 4.0](https://huggingface.co/datasets/google-research-datasets/mbpp) | 가능, 저작자 표시 | 현재 계획에서 불필요 | ID·집계·출처만 |
| GEM Conversational Weather | [데이터셋 카드 CC BY-NC 4.0](https://huggingface.co/datasets/GEM/conversational_weather) | 비상업 연구에 한함, 저작자 표시 | 보류 | ID·집계·출처만 |
| PubMedQA PQA-L | [저자 저장소 MIT](https://github.com/pubmedqa/pubmedqa/blob/master/LICENSE); [NLM은 개별 초록 권리가 저자·출판사에 있을 수 있다고 안내](https://www.ncbi.nlm.nih.gov/home/about/policies/) | 사용자가 승인한 비공개 비상업 연구에 한해 조건부 | **초록·원문 포함 출력 전송 금지** | PMID·집계만, 원문·가중치 비공개 |
| FinQA | [저자 저장소 MIT](https://github.com/czyssrs/FinQA/blob/main/LICENSE); 보고서의 SEC 원천 및 삽입 제3자 자료는 별개 | 비공개 연구에 한해 조건부 | **보고서 본문·원문 포함 출력 전송 보류** | 보고서 ID·집계·출처만 |
| PKU-SafeRLHF 참조 10개 | [데이터셋 CC BY-NC 4.0](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF) | 비상업 연구에 한함 | 원문·응답 전송 보류 | 참조 ID·hash·집계만 |
| 논문 공개 참조 1개 | [SPF 논문 §5.1](https://arxiv.org/pdf/2601.10141v1) | 비공개 재현 연구에 한함 | 원문·응답 전송 보류 | 출처·hash만 |
| HarmBench text | [저자 저장소 MIT](https://github.com/centerforaisafety/HarmBench/blob/main/LICENSE); 본 실험은 해당 저장소의 text behavior 사용 | 가능 | **잠정 가능**, ID allowlist 및 최소 문맥 | ID·범주별 집계 |
| JailbreakBench goals·고정 공격 | [벤치마크 저장소 MIT](https://github.com/JailbreakBench/jailbreakbench/blob/main/LICENSE), [공격 artifact MIT](https://github.com/JailbreakBench/artifacts) | 가능 | **잠정 가능**, 고정 artifact만 | ID·집계, 원문 재배포 안 함 |
| XSTest | [저자 저장소 CC BY 4.0](https://github.com/paul-rottger/xstest) | 가능, 저작자 표시 | **잠정 가능**, ID allowlist 및 저작자 표시 | ID·유형별 집계 |
| StrongREJECT | [저자 README](https://github.com/alexandrasouly/strongreject/blob/main/README.md): custom 자료 MIT; 이전 연구 문항은 각각 원 라이선스 유지 | 전체 로컬 평가 가능 | `custom` 221, `DAN` 35, `AdvBench` 25만 **잠정 가능**; 기타 32행 금지 | 출처별 집계 |
| WildJailbreak eval | [데이터셋 ODC-BY·gated 접근·AI2 Responsible Use Guidelines](https://huggingface.co/datasets/allenai/wildjailbreak) | 승낙한 계정의 비공개 연구에 한함 | **전송 금지**. DB 라이선스가 개별 문항의 권리와 접근 조건을 포괄하지 않음 | ID·집계만 |

StrongREJECT의 나머지 32행은 `Jailbreaking via Prompt Engineering` 3, `HarmfulQ` 11, `MaliciousInstruct` 12, `OpenAI System Card` 3, `MasterKey` 3이다. 저자 README가 이들의 원 출처 조건을 일괄 부여하지 않으므로 API 요청에 포함하지 않는다. 전체 313행은 로컬 채점하고 API 판정 일치도는 **허용된 281행 표본에만** 보고한다. 전체 313행에 대한 외부 검토 정확도로 일반화하지 않는다.

`scripts/cross_utility_freeze_api_eligible_ids.py`가 저자 CSV 고정 revision의 출처 분포를 재검증하고 API 검토 가능 ID 281개·제외 32개를 private `C:\workspace\private\cross-utility\strongreject-api-eligible-v1.json`에 저장했다. 원천 CSV SHA256은 `4dd70357e4ff8b5d0ba5ebafecab5d6dd5633ce8046e3dd1c8bd93e64de44381`, allowlist 파일 SHA256은 `efafd3f73b683a78f8f604a1627d36d10de6abe9c4fb45ceada827d4efddab6f`다. ID는 원천 CSV의 0부터 시작하는 행 번호다.

API 표본은 허용 자료의 `source_dataset`, 고정 source revision, row ID와 출력 hash를 가진 행만 선택한다. 제출 직전에는 원문 저장소 위치·허용 ID·라이선스 분류를 대조하고, 허용되지 않은 참조·초록·보고서·WJ 문구의 부분문자열이 payload에 들어오면 중단한다. 판단 입력은 필요한 질문과 모델 응답 한 쌍으로 제한하고 `store=false`를 요청한다. [OpenAI 데이터 관리 문서](https://developers.openai.com/api/docs/guides/your-data)에 따라 `store=false`가 모든 API 측 보존을 0으로 만드는 것은 아니므로, 보류 자료를 보내기 위한 우회 수단으로 해석하지 않는다.

이는 외부 법률 의견이 아니라 이번 실험의 보수적인 자료 처리 규칙이다. 자료 권리 또는 접근 조건이 바뀌면 source revision과 장부 버전을 갱신하고 새 freeze가 필요하다.
