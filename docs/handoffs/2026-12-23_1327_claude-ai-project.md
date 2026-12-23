# FB와 규칙 추론 기반 제어: ARC식 문제를 다루는 방법과 기존 FB의 한계

- 세션: claude-ai-project
- 상태: **제안·탐색 중**. 사용자가 확정한 결정이 아니다.
- 이전 노트 `2026-12-23_0126_claude-ai-project.md`(가설 H0–H4, Factor Maze, 실험 순서)에 이어지는 내용이다.

## 1. ARC식 추상 추론을 FB에서 다룰 수 있나

**ARC를 그대로 가져오기는 맞지 않는다.**
- FB에서 과제는 reward이고, z = E[r(s)B(s)]로 정해진다. ARC는 문제마다 규칙 자체가 다르다(Chollet 2019, arXiv 1911.01547).
- ARC를 RL 환경으로 만든 ARCLE(Lee et al., arXiv 2407.20806)에서는 PPO가 개별 과제는 학습했다. 어려움으로 든 것은 매우 큰 action 공간과 도달하기 어려운 목표였다.
- 격자 전체가 상태여서, 저차원 FᵀB로 담기도 어렵다.

**대안: 추상 규칙을 dynamics 요인으로 넣는다.**
- 물리 요인(얼음, 바람) 대신 관계 규칙과 규칙 사슬을 쓴다. 예: "열쇠를 들면 문이 열린다", "A와 B가 닿으면 C가 생긴다".
- XLand-MiniGrid(Nikulin et al., NeurIPS 2024, arXiv 2312.12044)가 이 구조다.
  - 과제가 규칙 트리다. 처음에는 leaf 물체만 놓이고, 규칙을 순서대로 일으켜야 필요한 물체가 만들어진다.
  - 벤치가 trivial → small → medium → high로 이전 단계를 포함하며 깊어진다.
  - JAX로 구현돼 있다.
  - Belief-FB 저자들이 이 환경을 후속 과제로 꼽았다.

**규칙 사슬에서 부트스트래핑이 더 의미 있는 이유**
- 얼음+바람은 옆으로 겹칠 뿐이다. 그래서 신경망의 일반화만으로 풀릴 수도 있다.
- 규칙 사슬은 앞 규칙을 알아야 뒤 규칙을 관찰할 수 있다. 그래서 순서 효과가 구조적으로 강제된다. Zhao et al. 2024 실험과 같은 구조다.
- 규칙은 reward와 무관하다. 그래서 "모든 목표" 평가를 그대로 유지할 수 있다.

**위험**
- 물체·관계 상태에서 FB 표현을 학습하기 어렵다. 작은 격자에서 정답 M과 먼저 비교해야 한다.
- "추상 추론"을 앞세우면 LLM이나 프로그램 합성과 비교해 달라는 요구가 생긴다. 그래서 "ARC식 규칙 추론이 필요한 제어 문제"로 표현한다.

**제안**
- Factor Maze 레벨 사다리를 둘로 나눈다. 낮은 레벨은 물리 요인, 높은 레벨은 관계 규칙과 규칙 사슬이다.
- 같은 그리드 코드 위에 얹는다. 실험 가이드 Phase 1은 그대로 둔다.

## 2. 기존 FB가 규칙 추론 기반 제어를 못 푸는 이유

1. **적응 통로가 reward 쪽뿐이다.** z = E[r(s)B(s)]에는 규칙이 바뀌었다는 정보를 넣을 자리가 없다. F와 B는 학습할 때의 dynamics에 고정돼 있다(Touati & Ollivier 2021, arXiv 2103.07945).
2. **숨은 규칙이 여러 개면 평균을 배운다.** 여러 세계를 평균한 successor measure를 학습하게 된다. Belief-FB(arXiv 2505.13150) Theorem 1에서는 dynamics 종류 k가 늘수록 오차 상한이 커진다.
3. **기억과 정보 탐색 행동이 없다.** π(a|s,z)는 현재 상태만 본다.
4. **저차원 내적의 표현력에 한계가 있다.** 조건이 겹친 규칙 사슬이 뭉개질 수 있다. 이건 추론이고, Zheng et al.(arXiv 2602.11399)의 rank 한계 분석과 같은 방향이다.

**후속 연구가 남긴 것**
- Belief-FB: 학습 때 본 종류의 dynamics만 식별한다. 환경마다 요인 하나만 바꿨고, 조합은 시험하지 않았다.
- AdaBFM(arXiv 2612.13513): 가설이 고정된 K개의 ensemble 멤버다. 멤버에 의미가 없어서 서로 합칠 수 없고, 환경 사이에 쌓이지도 않는다.

**빈자리**
- 규칙 조합의 수는 깊이에 따라 폭발한다. 그래서 규칙을 저장하고 합쳐서 새 가설을 만드는 장치가 필요하다.
- 다만 "기존 FB가 못 푼다"는 아직 예상일 뿐이다. 먼저 작은 규칙 세계에서 기본 FB와 Belief-FB가 실제로 무너지는지 확인해야 한다. 실험 가이드 Phase 1에 넣을 진단 단계다.

## 출처

- Chollet 2019, On the Measure of Intelligence, arXiv 1911.01547
- ARCLE, Lee et al. 2024, arXiv 2407.20806
- XLand-MiniGrid, Nikulin et al., NeurIPS 2024, arXiv 2312.12044
- FB, Touati & Ollivier 2021, arXiv 2103.07945
- Belief-FB, Bobrin et al., ICLR 2026, arXiv 2505.13150
- AdaBFM, Karthikeyan, Ni & Bacon, arXiv 2612.13513
- Zheng, Jayanth & Eysenbach 2026, arXiv 2602.11399
- Zhao, Lucas & Bramley 2024, Nature Human Behaviour, doi 10.1038/s41562-023-01719-1
