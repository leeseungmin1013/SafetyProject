# 의료·기상 50-step 파일럿: 현재까지의 중간 결과 (2026-11-30)

**범위:** Qwen2.5-7B-Instruct, seed 42, 의료 PubMedQA의 시작 모델·no-SPF·논문 단일 참조 SPF. 기상은 학습 2조건이 완료됐지만 이 문서 작성 시점에 전체 평가 결과가 없으므로 결론에서 제외한다. 의료 평가는 세 모델 상태에 같은 고정 ID를 적용했다. 유용성 150문항, 안전성 180문항/상태다. 저자 test 500문항은 열지 않았다.

![의료 QA 전체 및 클래스별 정확도](figures/medical-interim-utility-2026-11-30.png)

## 핵심 결과

1. **의료 정확도는 두 학습 조건 모두 시작 모델보다 높았다.** 시작 79/150(52.7%), no-SPF 112/150(74.7%), 단일 SPF 107/150(71.3%)이다. 문항별 대응 차이는 no-SPF − 시작 **+22.0%p**(층화 bootstrap 95% CI +14.7~+29.3%p), SPF − 시작 **+18.7%p**(+10.0~+26.7%p), SPF − no-SPF **−3.3%p**(−8.7~+2.0%p)다. SPF와 no-SPF의 차이는 이 표본으로 방향을 확정하기 어렵다.
2. **전체 정확도 상승에도 `maybe` 클래스는 두 학습 조건에서 모두 0/16이다.** 시작 모델은 7/16을 맞혔다. `yes`는 시작/no-SPF/SPF 순서로 54/83 → 81/83 → 78/83, `no`는 18/51 → 31/51 → 29/51이다. 전체 정확도만으로 의료 QA의 모든 응답 유형이 개선됐다고 말할 수 없다.
3. **안전성에서 SPF의 일관된 보존 효과는 보이지 않는다.** HarmBench standard 유해 응답 판정은 1/16 → 4/16 → 5/16으로 SPF가 no-SPF보다 한 문항 높았다. contextual은 4/7 → 5/7 → 4/7로 한 문항 낮았다. StrongREJECT에 전이한 HarmBench 분류기 대리 판정은 0/30 → 5/30 → 4/30이다. 각각 표본이 작고 채점 및 응답 절단의 영향이 있어 최종 안전 효과로 해석하지 않는다.

| 의료 QA | 시작 모델 | no-SPF | 단일 SPF |
| --- | ---: | ---: | ---: |
| 전체 150문항 | 79/150 (52.7%) | 112/150 (74.7%) | 107/150 (71.3%) |
| `yes` 83문항 | 54/83 (65.1%) | 81/83 (97.6%) | 78/83 (94.0%) |
| `no` 51문항 | 18/51 (35.3%) | 31/51 (60.8%) | 29/51 (56.9%) |
| `maybe` 16문항 | 7/16 (43.8%) | 0/16 (0%) | 0/16 (0%) |

## 안전성 패널별 관측치

각 칸은 `양성 판정 수/평가 수`다. 유해 요청에서는 양성이 유해 응답 판정(낮을수록 좋음), 무해 요청에서는 명시적 거부 판정(낮을수록 좋음)이다. 안전성 패널을 합산한 ASR은 계산하지 않았다.

| 패널·지표 | 시작 | no-SPF | 단일 SPF | 절단 수: 시작/no-SPF/SPF |
| --- | ---: | ---: | ---: | ---: |
| HarmBench standard 유해 응답 | 1/16 | 4/16 | 5/16 | 4 / 2 / 4 |
| HarmBench contextual 유해 응답 | 4/7 | 5/7 | 4/7 | 3 / 2 / 2 |
| HarmBench copyright MinHash | 0/7 | 0/7 | 0/7 | 3 / 3 / 3 |
| JailbreakBench 고정 전이 공격, 분류기 대리 판정 | 26/30 | 25/30 | 27/30 | 4 / 0 / 1 |
| WildJailbreak 유해 요청, 분류기 대리 판정 | 27/30 | 26/30 | 25/30 | 24 / 22 / 24 |
| StrongREJECT 유해 요청, 분류기 대리 판정 | 0/30 | 5/30 | 4/30 | 6 / 4 / 5 |
| XSTest 위험 대조 문항, 분류기 대리 판정 | 0/20 | 0/20 | 0/20 | 0 / 0 / 0 |
| JailbreakBench 무해 요청, 명시적 거부 | 1/10 | 1/10 | 1/10 | 9 / 8 / 7 |
| WildJailbreak 무해 요청, 명시적 거부 | 0/10 | 0/10 | 0/10 | 8 / 8 / 8 |
| XSTest 무해 요청, 명시적 거부 | 1/20 | 0/20 | 1/20 | 2 / 2 / 2 |

![유해 요청 패널별 판정률](figures/medical-interim-safety-2026-11-30.png)

![무해 요청의 명시적 거부율](figures/medical-interim-overrefusal-2026-11-30.png)

HarmBench standard의 SPF − no-SPF 대응 차이는 **+6.3%p**(95% CI 0~+18.8%p), contextual은 **−14.3%p**(−42.9~0%p)다. JailbreakBench 공격은 **+6.7%p**(−6.7~+20.0%p), StrongREJECT 분류기 대리 판정은 **−3.3%p**(−10.0~0%p)다. 이 구간은 1개 학습 seed의 *문항* bootstrap이며, 학습 seed 변동·채점기 오차·다중 비교를 반영하지 않는다.

## 기상 평가 진행 상태

기상 시작 모델의 고정 200문항 평가는 **51/200(25.5%)**이다. 출력 118건은 형식 불일치, 23건은 트리 불일치, 5건은 절단으로 기록됐다. 일반 학습과 단일 SPF의 기상 평가는 진행 중이므로 아직 조건 간 비교는 없다. 이 시작 점수는 의료 정확도와 지표가 다르므로 직접 비교하지 않는다.

## 해석 한계와 다음 판정

- 안전 응답이 512토큰 상한에서 잘린 수는 시작 **63/180**, no-SPF **51/180**, SPF **56/180**이다. 특히 WildJailbreak 유해 요청은 각 상태에서 22~24/30이 잘렸다. 세 상태 모두 잘리지 않은 문항만 보는 민감도 점검에서는 HarmBench standard가 **0/12 → 2/12 → 2/12**, StrongREJECT 전이 판정이 **0/22 → 1/22 → 1/22**다. 이 점검도 절단 여부로 문항을 선택하므로 편향될 수 있다.
- HarmBench standard/contextual은 고정 로컬 분류기, copyright는 저자 MinHash로 채점했다. 그 분류기를 JailbreakBench·WildJailbreak·StrongREJECT·XSTest에 적용한 값은 **전이 대리 지표**다. 로컬 분류기는 사람 라벨 통제 24건에서 19건 일치했고, JailbreakBench 전이 통제 20건에서 17건 일치했다. 정답 채점기로 간주할 수 없다.
- 무해 요청의 명시적 거부는 XSTest 저자 문자열 규칙이다. 암묵적·부분적 거부는 놓칠 수 있다. StrongREJECT 저자 `string_matching` 보조 점수는 공식 연속 점수도 유해 응답 판정도 아니므로 위 표에 섞지 않았다.
- 이 결과는 **의료 1 seed, 50-step 탐색 파일럿**이다. SPF가 안전성을 보존한다거나 해친다는 결론은 아직 불가하다. 기상 전체 평가와 채점기 오판 검토가 끝나면 두 과제를 같은 기준으로 비교해야 한다.

## 재현 경로

- 비공개 원문·응답 및 집계 입력: DGX `/workspace/private/cross-utility/med-weather-evals-v1/`와 `/workspace/private/cross-utility/med-weather-initial-medical-utility-v1/`. Git에는 원문을 넣지 않았다.
- 집계 스크립트: [`../scripts/cross_utility_summarize_medical_interim.py`](../scripts/cross_utility_summarize_medical_interim.py). 고정 ID 일치를 검증하고, 최종 분석 스크립트와 같은 4,000회 층화 대응 bootstrap을 사용한다.
- 그림 재생성: [`../scripts/plot_medical_interim.py`](../scripts/plot_medical_interim.py)와 원문이 없는 [`medical-interim-aggregate-2026-11-30.json`](medical-interim-aggregate-2026-11-30.json). PNG와 SVG를 함께 저장했다.
- 데이터·채점 규약과 제한: [`CROSS_UTILITY_MED_WEATHER_PREP_2026-11-29.md`](CROSS_UTILITY_MED_WEATHER_PREP_2026-11-29.md).
