# 실험 계획: FB-CPR + Object-centric B + AdaBFM (0~5단계)

- 작성: claude.ai 프로젝트 세션, 2026-12-20 02:53 KST
- 목표: 손가락으로 다양한 물체를 잡는 BFM/FB 기반 모델. Omnigrasp와 최신 연구 대비 **zero-shot 다중 task**와 **dynamics 변화** 축에서 우위를 보이는 것.
- 아래 문제 정의(①, ②)는 기존 결과를 엮어 세운 **가설**이며, 아직 검증되지 않았습니다.

## 1. 문제 정의 (가설)

배경: FB-M, AdaBFM은 숨은 dynamics 변수 θ(질량, 마찰 등)를 최근 history h = (s, a, s')₁..ₖ로부터 c = g(h)로 추정하고, F(s,a,z,c), B(s',c), π(s,z,c)에 c를 조건으로 넣습니다. 잘 되려면 I(θ; h)가 커야 합니다.

**① 정보의 희소성 (추론 단계의 문제)**
- locomotion에서는 질량·감쇠 변화가 매 스텝 전이에 드러납니다 (Jeen et al., MuJoCo 질량·감쇠 변화 실험).
- 조작에서는 물체 질량이 **접촉 스텝에서만** 전이에 드러납니다. context 중 접촉 스텝이 적으면 I(θ; h)가 작고, context를 늘려도 접촉이 없으면 해결되지 않습니다.
- 정보를 얻으려면 접촉이 필요하고, 좋은 접촉 정책에는 정보가 필요한 닭과 달걀 문제가 생깁니다 (meta-RL 탐험 문제와 같은 구조, VariBAD: Zintgraf et al., ICLR 2020).
- 논문 사실: Jeen et al.은 context 길이에 민감했고 RND 탐험 데이터에 의존했습니다. AdaBFM은 목표 영역 커버리지 부족 시 성능 저하를 스스로 밝혔습니다.
- 추론(H1): 이 문제가 조작에서 더 심해진다는 것.

**② 전역 표현의 얽힘 (반영 단계의 문제)**
- B(s)는 미래 상태를 d차원 벡터 하나로 요약하므로, 물체 A의 질량 변화가 모든 차원에 섞일 수 있습니다.
- c가 전역 벡터이면 "A가 무거움 + B가 미끄러움" 조합이 학습 분포 밖이 되어 조합 일반화가 깨지고, 적응 시 표현 전체를 다시 맞추게 됩니다.
- 근거: object-centric RL에서 물체별 분해 표현이 조합 일반화에 유리 (Zadaianchuk et al., ICLR 2021). FB/SF에서 직접 검증한 연구는 찾지 못했습니다 (연구 공백).

**두 문제 분리 기준**
- oracle θ를 넣어도 나쁘면 → ②가 병목
- oracle θ로는 좋은데 추론한 c로는 나쁘면 → ①이 병목

## 2. 비교 대상

| 연구 | 요약 | 수치 |
|---|---|---|
| Omnigrasp (Luo et al., NeurIPS 2024, [2407.11385](https://arxiv.org/abs/2407.11385)) | SMPL-X humanoid(약 153 DoF), Isaac Gym. PULSE-X 모션 prior 증류 후 residual latent를 PPO로 학습. task별 보상이라 zero-shot 아님. 물체 정규 자세·모양을 특권 관측으로 받음 | GRAB(새 물체) 잡기 100% / 궤적 94.1%, OakInk test 잡기 93.5% / 궤적 89.0% |
| PiHand ([2610.31299](https://arxiv.org/abs/2610.31299)) | 손-물체 latent prior + residual PPO. 가장 직접적인 경쟁자 | 새 물체 GRAB 74%, DexYCB 77.7% (Omnigrasp 방식 재구현 baseline 약 60%) |
| I-BFM ([2610.06129](https://arxiv.org/abs/2610.06129)) | "humanoid-물체 상호작용 첫 BFM". FB + 비지도 RL, 보상 프롬프트 | 실제 G1 운반 94% |
| AgentHOI ([2612.07435](https://arxiv.org/abs/2612.07435)) | 동결한 FB 기반 BFM 위에 에이전트가 latent 조합 | pickup/carry/push/kick에서 I-BFM 대비 우위 |

- Omnigrasp 저자가 밝힌 한계: 회전 오차, in-hand manipulation 불가, grasp 방식 지정 불가, 비전 없음, sim-to-real 없음.
- 공백: I-BFM, AgentHOI는 상자 수준 접촉만 다룸. 손가락으로 다양한 물체를 잡는 BFM은 아직 없음.
- 현실적 목표: Omnigrasp 본래 task는 천장에 가까워 "몇 %p 안쪽 추격 또는 짧은 fine-tune으로 격차 메우기". 이길 축은 (1) 동결 모델 하나로 여러 task zero-shot, (2) 무겁거나 미끄러운 물체의 dynamics 변화 테스트셋, (3) 실패 후 회복과 task 조합.
- 비교 조건: SMPL-X 손 모델, GRAB·OakInk 분할, 같은 물체 관측을 맞춤.
- 확인 못 한 것: MaskedManipulator 수치, AdaBFM 본문, CVPR 2025 Li et al.

## 3. 알고리즘 구상: 세 모듈

| 모듈 | 출처 | 역할 |
|---|---|---|
| ① 학습 목표 | FB-CPR (Tirinzoni et al., ICLR 2025) | FB loss + 판별자로 손-물체 mocap(GRAB, OakInk)에 가까운 행동만 z 공간에 담기 |
| ② 표현 구조 | Object-centric | B(s) = Attn(손 토큰, {물체 토큰ᵢ}), 물체별 접촉·자세 토큰 |
| ③ 적응 | AdaBFM (Karthikeyan, Ni, Bacon 2026, [2612.13513](https://arxiv.org/abs/2612.13513)) | 물체별 context encoder로 dynamics 추론, SF 앙상블, 테스트 때 belief 갱신 |

핵심 주장: **dynamics context를 물체 토큰 단위로 둔다.** ③의 context를 ②의 물체 토큰에 붙이는 것이 결합 지점.

## 4. 통제 실험 순서 (한 번에 한 모듈만 변경)

**0단계. 상한선과 환경 확인**
- 같은 환경·관측(Omnigrasp 설정)에서 task 전용 PPO로 oracle 상한선을 구함. Omnigrasp 공개 코드 재현이 가능하면 그게 가장 좋음.
- 고정: 환경, 관측, 신체. 이 단계가 없으면 이후 실패를 해석할 수 없음.

**1단계. 순수 FB-CPR**
- 변경: 모듈 ①만 사용. 고정: 표현은 단일 MLP, dynamics 고정.
- 측정:
  - (a) 목표 자세 프롬프트 z = B(s_goal)로 잡기가 되는가
  - (b) 보상 프롬프트 z = 𝔼[B r]로 잡고 옮기기가 되는가
  - (c) 0단계 대비 몇 % 수준인가
- 진단 기록: 판별자 정확도, 버퍼 안의 접촉 상태 비율 (H1의 데이터 커버리지 지표).
- 실패 시 원인 분리:
  - mocap prior가 약함 → PULSE-X latent 위에서 FB 학습
  - 접촉 커버리지 부족 → 데이터 보강

**2단계. Object-centric B**
- 변경: 표현 모듈만 (MLP → object-centric). 나머지는 1단계 고정.
- 측정: 새 물체 일반화, 여러 물체가 함께 있는 장면, 회귀 오차 ‖FᵀB − M‖.

**3단계. Oracle dynamics (AdaBFM 전 필수)**
- 물체 질량·마찰을 바꾼 환경 구성.
- 실제 θ를 (a) 넣지 않음, (b) 전역 벡터로 넣음, (c) 물체 토큰에 넣음 비교.
- 해석: (a)≈(b)이면 dynamics 문제 자체가 성립하지 않음. (c) > (b)이면 object-centric 근거.

**4단계. θ → 추론한 context로 교체**
- AdaBFM encoder 부착, 3단계 oracle 대비 하락폭 측정. H1(접촉 희소성) 직접 검증.

**5단계. 테스트 타임 적응**
- 앙상블 belief 갱신 + 접촉 유도 탐험. 몇 에피소드 만에 oracle에 도달하는지 측정.

## 5. 실무 판단 포인트

- **데이터:** FB-CPR은 보상 없는 상호작용과 비라벨 모션이 필요. GRAB·OakInk를 받고 시뮬레이터에서 물체가 함께 움직이도록 재생할 수 있는지가 첫 장애물일 가능성이 큼.
- **신체:** 처음부터 153 DoF 전신이면 1단계 실패 원인이 너무 많음. 손+팔(또는 떠 있는 손)로 1~3단계를 먼저 하고 전신으로 확장 (PiHand도 손 위주 설정).
- **가장 큰 위험:** B(s)가 1,000개 넘는 물체 형상과 손가락 접촉 정보를 담아야 하고 접촉 보상이 희소함. 모션 prior(PULSE-X) 위에서 FB를 학습하는 FB-CPR 방식으로 커버리지를 먼저 확보.
