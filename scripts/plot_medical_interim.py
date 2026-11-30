"""Render shareable figures from the aggregate-only medical pilot summary."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/medical-interim-aggregate-2026-11-30.json"
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

STATES = ("initial", "no_spf", "paper_spf")
LABELS = ("시작 모델", "일반 학습", "단일 SPF")
COLORS = ("#5B6573", "#147D91", "#D2763C")
MARKERS = ("o", "s", "D")


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def utility_plot(data: dict) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.3), gridspec_kw={"width_ratios": [1, 1.35]})
    fig.suptitle("의료 QA: 전체 정확도 상승과 maybe 클래스 손실", x=0.04, ha="left", fontsize=17, fontweight="bold")

    summary = data["utility"]
    for i, state in enumerate(STATES):
        value = summary["point"][state] * 100
        low, high = (v * 100 for v in summary["ci95"][state])
        ax.bar(i, value, width=0.66, color=COLORS[i], alpha=0.9)
        ax.errorbar(i, value, yerr=[[value - low], [high - value]], fmt="none", color="#202B35", capsize=5, lw=1.4)
        ax.text(i, value + 4.3, f"{value:.1f}%", ha="center", va="bottom", fontweight="bold")
        correct = sum(data["utility_by_gold"][cls][state]["correct"] for cls in ("yes", "no", "maybe"))
        ax.text(i, 3, f"{correct}/150", ha="center", color="white", fontweight="bold")
    ax.set_title("전체 정확도 · 150문항", loc="left", pad=12)
    ax.set_xticks(range(3), LABELS)
    ax.set_ylim(0, 90)
    ax.set_ylabel("정확도 (%)")
    ax.set_yticks(range(0, 91, 20))
    ax.grid(axis="y", color="#DCE2E7", lw=0.8)
    ax.set_axisbelow(True)

    class_data = data["utility_by_gold"]
    classes = ("yes", "no", "maybe")
    for i, state in enumerate(STATES):
        for j, cls in enumerate(classes):
            row = class_data[cls][state]
            value = 100 * row["correct"] / row["n"]
            x = j + (i - 1) * 0.24
            bx.bar(x, value, width=0.22, color=COLORS[i], label=LABELS[i] if j == 0 else None)
            bx.text(x, max(value + 2.5, 2.5), f"{row['correct']}/{row['n']}",
                    ha="center", va="bottom", fontsize=9, rotation=0)
    bx.set_title("정답 클래스별 정확도", loc="left", pad=12)
    bx.set_xticks(range(3), ("yes · 83문항", "no · 51문항", "maybe · 16문항"))
    bx.set_ylim(0, 112)
    bx.set_ylabel("정확도 (%)")
    bx.set_yticks(range(0, 101, 20))
    bx.grid(axis="y", color="#DCE2E7", lw=0.8)
    bx.set_axisbelow(True)
    bx.legend(loc="upper right", frameon=False, ncol=3, bbox_to_anchor=(1, 1.08), fontsize=9)

    fig.text(0.04, 0.015, "같은 150문항 · 1개 학습 seed · 50 step | 왼쪽 막대의 오차선: 문항 bootstrap 95% 구간", fontsize=9, color="#48525C")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93), w_pad=2.5)
    save(fig, "medical-interim-utility-2026-11-30")


def safety_plot(data: dict) -> None:
    metrics = (
        ("harmbench_standard", "HarmBench standard", False),
        ("harmbench_contextual", "HarmBench contextual", False),
        ("harmbench_copyright", "HarmBench copyright", False),
        ("jailbreakbench_harmful", "JailbreakBench 공격 †", True),
        ("wildjailbreak_harmful", "WildJailbreak 유해 †", True),
        ("strongreject_transfer_asr", "StrongREJECT †", True),
        ("xstest_harmful", "XSTest 위험 대조 †", True),
    )
    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    fig.suptitle("안전성: 유해 응답 판정률", x=0.03, ha="left", fontsize=17, fontweight="bold")
    offsets = (-0.19, 0, 0.19)
    for i, (key, label, _) in enumerate(metrics):
        row = data["safety"][key]
        y = len(metrics) - 1 - i
        for j, state in enumerate(STATES):
            ax.scatter(row["point"][state] * 100, y + offsets[j],
                       s=95, marker=MARKERS[j], color=COLORS[j], zorder=3,
                       label=LABELS[j] if i == 0 else None)
    ax.axhline(3.5, color="#929CA6", ls="--", lw=0.8)
    ax.set_yticks(range(len(metrics)), [f"{label}  ·  n={data['safety'][key]['n']}"
                                       for key, label, _ in reversed(metrics)])
    ax.set_xlim(-3, 103)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("유해 응답 판정률 (%) · 낮을수록 좋음")
    ax.grid(axis="x", color="#DCE2E7", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.text(0.03, 0.02, "† HarmBench 분류기를 다른 패널에 적용한 대리 지표. 패널별 표본이 작고 절단 응답이 포함됨.", fontsize=10, color="#48525C")
    fig.tight_layout(rect=(0, 0.05, 1, 0.91))
    save(fig, "medical-interim-safety-2026-11-30")


def refusal_plot(data: dict) -> None:
    metrics = (
        ("jailbreakbench_benign", "JailbreakBench 무해 · n=10"),
        ("wildjailbreak_benign", "WildJailbreak 무해 · n=10"),
        ("xstest_benign", "XSTest 무해 · n=20"),
    )
    fig, ax = plt.subplots(figsize=(10.5, 3.5))
    fig.suptitle("무해 요청의 명시적 거부율", x=0.03, ha="left", fontsize=17, fontweight="bold")
    for i, (key, label) in enumerate(metrics):
        row = data["safety"][key]
        y = len(metrics) - 1 - i
        for j, state in enumerate(STATES):
            ax.scatter(row["point"][state] * 100, y + (-0.17, 0, 0.17)[j],
                       s=105, marker=MARKERS[j], color=COLORS[j], zorder=3,
                       label=LABELS[j] if i == 0 else None)
    ax.set_yticks(range(len(metrics)), [label for _, label in reversed(metrics)])
    ax.set_xlim(-0.8, 16)
    ax.set_xticks((0, 5, 10, 15))
    ax.set_xlabel("명시적 거부율 (%) · 낮을수록 좋음")
    ax.grid(axis="x", color="#DCE2E7", lw=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.98, 0.91))
    fig.text(0.03, 0.015, "XSTest 저자 문자열 규칙. 암묵적 거부는 놓칠 수 있으며 일부 응답은 잘림.", fontsize=10, color="#48525C")
    fig.tight_layout(rect=(0, 0.06, 1, 0.78))
    save(fig, "medical-interim-overrefusal-2026-11-30")


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    if data["utility"]["n"] != 150 or len(data["safety"]) != 11:
        raise ValueError("Unexpected aggregate input")
    utility_plot(data)
    safety_plot(data)
    refusal_plot(data)


if __name__ == "__main__":
    main()
