# FB × 개념적 부트스트래핑: 가설, Factor Maze 벤치, 실험 순서 가이드

- 세션: claude-ai-project (claude.ai 프로젝트 스레드)
- 상태: **제안 단계**. 사용자가 확정한 결정이 아니다. 환경 세팅은 아직 하지 않았다.
- 이전 노트(Dexterous BFM, 2026-12-20)의 방향은 2026-12-21에 폐기됐다. 새 방향은 Adaptive FB(AdaBFM 계열) + 개념적 부트스트래핑(Zhao, Lucas & Bramley 2024)이다.

## 1. 한 줄 요약

부트스트래핑의 단위를 "과제(task program)"가 아니라 **reward와 무관한 국소 dynamics 요인**(얼음, 바람, 일방통행, 늪)으로 둔다. 요인을 캐시하고 조합하면, 새 환경의 **모든 reward/goal**에 대해 적은 상호작용으로 적응할 수 있다는 것을 보인다. 이 방식은 FB의 "모든 reward" 목적과 맞는다.

## 2. 근거 (원문 확인)

- **Belief-FB** (Bobrin et al., ICLR 2026, arXiv 2505.13150)
  - Theorem 1: 섞인 dynamics로 학습한 FB의 오차 상한은 dynamics 종류 수 k에 따라 커진다. Rotation-FB를 쓰면 상한이 가장 큰 cluster 크기에 의존한다.
  - 실험은 환경마다 요인 하나만 바꾼다. 요인 조합은 시험하지 않았다.
  - 환경 ID로 조건화한 Oracle-ID는 Four-Rooms에서 train 0.90, test 0.10이다.
  - F만 context로 조건화한다(B를 조건화하면 성능이 떨어졌다고 보고).
  - 저자들이 든 한계는 "좁은 dynamics 불일치"이고, future work로 XLand-MiniGrid를 꼽았다.
- **AdaBFM** (Karthikeyan, Ni & Bacon, arXiv 2612.13513)
  - PointMaze PM-rand30, unseen layout hard에서 zero-shot 15.0%, reward-free 적응 뒤 56.7%다.
  - 저자들이 든 원인은 긴 경로, 국소적으로 갇힘, 커버리지다. 식별 실패인지 horizon 문제인지는 진단하지 않았다.
  - 적응은 환경마다 따로 하고, 환경 사이에 누적되는 것은 없다.
- **FB 특성**
  - 정책 집합 {π_z}는 사전학습 때 고정된다. 그래서 적응이 바꿀 수 있는 것은 z 선택, dynamics context c, 가중치뿐이다.
  - successor measure는 dynamics에 전역적으로 의존한다. 국소 요인 하나만 바뀌어도 M 전체가 바뀐다.
  - rank가 유한해서 긴 horizon에서 오차가 생긴다(Zheng et al., arXiv 2602.11399).

## 3. 가설

| ID | 가설 | 반증 조건 / 판단 기준 |
|---|---|---|
| H0 (진단) | AdaBFM의 hard 실패는 식별 병목이다 | AdaBFM에 정답 context를 넣었을 때 hard가 크게 오르지 않으면 horizon 병목이다. 그러면 요인 라인은 hard를 못 올리고, 과제 쪽 seq 조합(FBπ-Switch, arXiv 2605.13207)이 따로 필요하다 |
| H1 (재등장) | 요인이 반복 등장하는 스트림에서, 같은 budget N으로 held-out goal 성공률이 리셋 AdaBFM과 가중치를 이어 가는 AdaBFM보다 높다. 이득은 단계 t와 재등장률 p에 따라 커진다 | 음성 대조: p=0(매번 새 요인)에서 이득이 0이어야 한다 |
| H2′ (FB에서 조합) | 요인을 하나씩만 본 뒤, k개가 겹친 환경에서 요인 라이브러리로 조합한 context를 쓰면 held-out reward 전체에서 zero-shot 성능이 나온다 | 격차가 k에 따라 커져야 한다. construct 순서(단일→조합)에서만 이득이 나야 한다. "Belief-FB + DOMINO식 요인 분해 context" baseline을 이겨야 한다 |
| H3′ (간섭) | 스트림이 길어져도 요인별 라이브러리는 이전 환경 성능이 떨어지지 않는다. 가중치를 이어 가는 FB는 떨어진다(Belief-FB Thm 1의 k 효과) | 스트림 뒤에 이전 환경을 다시 평가해서 망각량을 비교한다 |
| H4 (모든 reward) | 이득이 적응 중 한 번도 쓰지 않은 goal과 reward에서도 같다. 과제 program 라이브러리는 이걸 못 한다 | 평균과 worst-10% 성공률을 함께 보고한다 |

가장 큰 리스크는 정책 π(a|s,c,z)가 조합된 c에 대해 조합적으로 일반화해 줘야 한다는 점이다. 고정된 π에 대한 measure 보정만으로는 새 정책이 생기지 않는다.

## 4. 신규성 점검 요약

"요인별 dynamics를 조합하면 처음 보는 조합에 일반화된다" 자체는 새롭지 않다.

- MOLe (arXiv 1812.07671): CRP로 늘어나는 모델 라이브러리. 조합은 없다.
- CoDA / MoCoDA (arXiv 2007.02863 / 2210.11287): 국소적으로 분해된 dynamics로 OOD에 일반화한다.
- DOMINO (arXiv 2210.04209): confounder마다 context를 따로 둔다. 조합 test 설계는 부록 미확인이다.
- AdaRL (arXiv 2107.02729): 바뀐 요인만 찾아서 적응한다.
- Mendez et al. (arXiv 2207.00429): lifelong 모듈 조합. reward 기반 PPO다.
- Wang & Huang (arXiv 2505.08361): 조합 가능한 causal component. 집합이 고정돼 있다.
- Robust SF (arXiv 2609.31016): SF에서 dynamics 가중치를 분리한다. 3×4 그리드에서만 실험했다.

빈칸은 다음이다. **FB 안에서, reward 없이, 모든 reward에 대해 zero-shot을 유지한 채로, 스트림을 따라 요인 라이브러리가 자라는 것.** 그리고 construct/deconstruct 순서 효과는 이 연구들 중 아무도 재지 않았다.

## 5. 벤치: Factor Maze

FB 논문들이 주로 쓰는 미로 계열 안에서, 가벼운 것부터 순서대로 간다.

- **B1 이산 그리드** (CPU): Four-Rooms(11×11)에 요인 타일 4종을 넣는다.
  - 얼음: 벽에 닿을 때까지 미끄러진다.
  - 바람: 한 칸 밀린다.
  - 일방통행: 한 방향으로만 지나갈 수 있다.
  - 늪: 확률 q로 제자리에 머문다.
  - 정확한 successor measure를 계산할 수 있어서 oracle 검증용이다.
- **B2 연속 PointMaze** (GPU): AdaBFM PM-randN 설정에 같은 요인을 구역(마찰 패치, 바람 구역, 일방 게이트)으로 넣는다.
- **B3 AntWind** (선택): Belief-FB AntWind에 바람과 마찰을 조합한다.

단계 구성(0–10):

- 0단계: 요인 없음. 사전학습 분포다.
- 1–4단계: 요인이 하나씩 등장한다. 위치는 무작위다.
- 5–7단계: 요인 2개 조합. 위치를 바꿔 재등장한다.
- 8–10단계: 3–4개 조합, 더 큰 레이아웃, 처음 보는 요인 1개.

budget N은 8–10단계에서 리셋/단일 context 방식은 실패하고 oracle context는 성공하도록 맞춘다.

## 6. 실험 순서 가이드 (환경 설정 → 테스트)

원칙(CLAUDE.md 3절): 한 번에 한 모듈만 바꾼다. 가능하면 oracle 검증을 먼저 한다. 결과를 공유할 때는 바꾼 것과 고정한 것을 같이 적는다.

### Phase 0. 환경 설정과 baseline 재현

**0-1. 기반 코드: [maxsbob/BeliefConditionedFB](https://github.com/maxsbob/BeliefConditionedFB)**
- JAX로 구현한 FB, Belief-FB, Rotation-FB가 들어 있고 라이선스는 Apache-2.0이다. Belief-FB 1저자(Bobrin)의 재현·확장 저장소이며, 저장소 스스로 "모든 논문 결과를 재현했다는 주장은 아니다"라고 밝힌다.
- 들어 있는 것: Four-Rooms 그리드(IID, slip, remap, obstacles suite), 경량 point-mass 진단 환경(숨은 회전, gain, 바람), AntWind.
- 설치: Python 3.10–3.12와 uv가 필요하다.
  ```bash
  uv sync --locked
  JAX_PLATFORMS=cpu uv run pytest -q
  ```
- 이 저장소를 fork하거나 vendor할지는 정해야 한다(아래 8절).

**0-2. Four-Rooms baseline 재현**
```bash
uv run scripts/train_fourrooms.py agent=fb  num_train_layouts=30 out_dir=runs/grid_fb
uv run scripts/train_fourrooms.py agent=bfb num_train_layouts=30 out_dir=runs/grid_bfb
uv run scripts/train_fourrooms.py agent=rfb num_train_layouts=30 out_dir=runs/grid_rfb
uv run scripts/benchmark_grid.py --run runs/grid_bfb --suites iid --protocols greedy_static greedy_online
```
- 통과 기준: 저장소의 `results/summary.csv` 시드 분산 안에 들어와야 한다. 참고로 논문 Table 2 Four-Rooms test는 BFB 0.4, RFB 0.61이다.

**0-3. AdaBFM 코드**
- 공식 코드는 찾지 못했다(GitHub에는 슬라이드 저장소만 있다).
- Phase 2 전에 저자에게 문의하거나, 핵심 부분을 재구현한다. 핵심은 LCL context, successor ensemble belief(Eq. 4–6), reward-free continual training이다.

### Phase 1. B1 그리드 (CPU로 대부분 가능)

1. **요인 환경 구현**
   - `bfb/envs/grid_suites.py`를 확장해 요인 타일 4종을 국소 영역 마스크로 넣는다.
   - 테스트: 요인별 전이표 P가 의도대로인지 단위 테스트로 확인한다.
2. **정확 계산 oracle (학습 없음)**
   - 각 정책에 대해 M = (I − γP_π)⁻¹를 계산한다.
   - 요인 보정식 M_new = M_old + γ·M_old·ΔP·M_new를 수치로 검증한다. 목표 오차는 1e-8 수준이다.
   - 최단경로 oracle로 goal별 성공률 상한을 구한다.
3. **FB 근사 검증**
   - 바꾸는 것: 없음. 요인 없는 그리드에서 FB만 학습한다.
   - 측정: FᵀB와 정확한 M의 오차, 성공률. FB 모듈 자체가 되는지 먼저 확인하는 단계다.
4. **oracle context 상한**
   - F를 진짜 요인 지도로 조건화한다. 이 값이 Phase 1의 상한이다.
5. **context 모듈만 바꾸는 비교**
   - 고정: FB backbone, 데이터, budget.
   - 바꾸는 것: (a) context 없음(FB) → (b) Belief-FB 단일 context → (c) DOMINO식 요인별 분해 context → (d) 요인 라이브러리(제안). 한 번에 하나씩 바꾼다.
6. **스트림/커리큘럼 실험 (가설 검정)**
   - 단계 0–10을 construct, deconstruct, shuffle 순서로 돌린다. shuffle은 시드 5개다.
   - 재등장률 p ∈ {0, 0.5, 1}.
   - 판단:
     - H1: 리셋·가중치 이어가기 대비 이득. p=0에서 이득 ≈ 0이어야 한다.
     - H2′: k = 2, 3, 4에서 격차가 커지는지. construct에서만 이득이 나는지.
     - H3′: 스트림이 끝난 뒤 이전 단계 재평가.
     - H4: 적응에 쓰지 않은 goal에서의 평균과 worst-10%.
   - budget 보정: 8–10단계에서 리셋 방식은 20% 미만, oracle context는 80% 이상이 되도록 N을 정한다. 리셋 방식은 10×N에서도 돌려서 "budget 안에 못 한다"와 "아예 못 한다"를 구분한다.

### Phase 2. B2 PointMaze (GPU)

1. **AdaBFM 재현**: PM-rand30 hard에서 zero-shot ≈15.0%, 적응 후 ≈56.7%가 나오는지 확인한다.
2. **H0 진단**: AdaBFM에 정답 context(실제 레이아웃)를 넣고 hard를 다시 잰다.
   - 크게 오르면(예: +25pt 이상) 식별 병목이다. 요인 라인을 계속 간다.
   - 오르지 않으면 horizon 병목이다. 과제 쪽 seq 모듈을 별도 라인으로 추가한다.
   - 임계값은 시드 분산을 보고 확정한다.
3. **요인 구역 추가**: 마찰 패치, 바람 구역, 일방 게이트를 넣고, Phase 1의 5–6을 같은 방식으로 반복한다.

### Phase 3. B3 AntWind (선택)

- 기반 저장소의 `scripts/fetch_antwind.py`로 공식 데이터를 받는다.
- 바람 방향과 마찰을 조합한 환경에서 H2′, H4를 확인한다.

## 7. 측정·보고 규칙

- 지표
  - Success@N
  - bootstrapping gain: 리셋 대비 차이
  - 적응 속도: AUC, 최종 성능의 80%까지 걸린 상호작용 수
  - 순서 효과: construct − deconstruct
  - 라이브러리 재사용률과 유지율
  - 망각
  - (B1만) M 오차
- 메인 결과는 시드 5개 이상, ablation은 3개 이상으로 돌린다.
- 대표 그림: 단계(0–10) × 고정 budget 성공률 사다리 그림. 방법별로 선을 하나씩 그린다.
- baseline 목록:
  - 리셋 AdaBFM
  - 가중치를 이어 가는 AdaBFM(Continual FB)
  - Belief-FB / Rotation-FB
  - Belief-FB + 분해 context
  - 검색만 하는 라이브러리(CRP)
  - 커리큘럼 없이 바로 n단계(direct-path control)
  - 모듈형 world model + 계획(plain RL 대안)

## 8. 열린 결정

- backbone을 FB(기반 저장소, JAX)로 할지, TD-JEPA(AdaBFM의 기반)로 할지.
- 기반 저장소를 fork할지, 필요한 부분만 이 레포에 가져올지.
- plain RL로 먼저 요인 조합을 검증하고 FB로 올릴지. B1에서 모듈형 world model + value iteration으로 짧게 확인할 수 있다.
