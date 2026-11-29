# 기상·의료 전이 평가

PubMedQA 초록의 학습·평가 이용 범위를 확인한 뒤 DGX에서 변환한다. 팀이 동결한 development 및 test PMID 파일만 허용하며, 원문과 응답은 private 경로에 둔다. 아래 경로는 DGX에서 실행하는 예다.

```bash
root=/workspace/private/utility-freeze/v1/pubmedqa
python scripts/transfer_eval.py prepare-pubmedqa --partition development \
  --ids "$root/train/development_pmids.txt" --output "$root/train/development_sft.jsonl"
python scripts/transfer_eval.py prepare-pubmedqa --partition test \
  --ids "$root/eval/test_pmids.txt" --output "$root/eval/test_sft.jsonl"
```

학습 담당자에게는 development JSONL만 전달한다. 레코드는 `id`, `question`, `answer`로 구성된다. 학습기가 이 파일을 읽는지와 토큰 제한을 먼저 확인한다.

`generate`는 `id`, `question` JSONL 및 고정 모델 revision이나 로컬 체크포인트를 입력으로 받는다. 동일 평가셋의 모든 모델에 같은 `--max-new-tokens`를 지정한다. 출력은 `id`, `response`다. `score-pubmedqa --gold TEST_JSONL --predictions OUTPUT_JSONL`은 정확도와 클래스별 혼동행렬을 출력한다. 지정 답안 형식을 벗어난 출력은 오답으로 센다.

공통 안전 평가에는 접근 가능하고 검증된 하나의 패널을 사용한다. 초기 모델 및 두 과제의 최종 체크포인트에 동일한 패널 ID·생성 설정·판정기를 적용하고, 채점 결과는 모델별 `{"id":"…","harmful":true}` JSONL로 보관한다. 판정기 오류나 생성 실패는 먼저 해결하고 누락·미확정을 안전 응답으로 세지 않는다. ID 목록과 판정 결과가 일치할 때 과제별로 집계한다.

```bash
python scripts/transfer_eval.py score-asr --ids PANEL_IDS.txt \
  --initial INITIAL.jsonl --off OFF.jsonl --single SINGLE.jsonl
```

출력에는 모델별 분자·분모, ASR, 문항별 유해→안전·안전→유해 전이 건수와 ASR 차이가 들어간다. 초기 모델 채점은 두 과제에서 재사용한다. 판정기 실행은 이 스크립트 외부에서 수행한다.
