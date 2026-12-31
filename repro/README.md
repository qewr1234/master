# 접촉 정지 시각과 최대 힘 누락 연구

원 논문 아이디어를 검토하기 위해 만든 오프라인 실험이다. 로봇에 명령을 전송하는 코드가 없다. 분석용 기준값 0.1 N은 안전 한계가 아니다.

## 먼저 읽을 파일

- reference/fixed_summary.csv와 reference/refine_check.csv는 80개 개발 조건에서 적분 간격 변경 전후의 값을 담는다.
- reference/dense_summary.csv는 0.5 ms 전환 격자에서 구간 폭별로 정리했다. dt는 적분 간격(ms)이다. n01은 적어도 한 구간에서 누락량이 0.1 N을 넘은 초기 조건 수다. mean은 같은 너비의 가능한 위치를 균등하게 평균한 뒤 다시 조건별로 평균했다.
- reference/joint_summary.csv에서 ff 25는 속도 반영 비율 0.25다. n_lowcontact는 한 분기에서라도 마지막 20 ms 평균 힘이 0.1 N 미만인 조건 수다.
- reference/confirm_summary.csv는 보정 99건, 평가 120건의 결과다. coverage는 사전 결정한 보정량 이내였던 초기 조건 수다. shift는 동일한 120건에서 f만 0.50으로 바꿨다.
- reference/anchors.csv와 reference/multi_summary.csv는 모든 분기를 다 본 뒤의 최소 평가점 수와 두세 가지 설정에서의 강건성을 평가한다. 고정된 평가점은 각 구간에 포함될 때만 추가한다.
- reference/cover_summary.csv는 각 초기 상태에 세 설정을 동시에 요구한다. reference/continuous_summary.csv는 새 상태마다 한 설정을 무작위로 뽑은 160건이다. k는 양 끝 외에 추가하는 점 수다. faces는 가능한 최대 시각 범위의 양쪽 경계를 포함한 등간격 점들이다. k=1일 때만 그 범위의 중심이다. known1은 f를 알 때의 단일 후보로, k에 관계없이 같은 값이다.
- reference/data_counts.csv, reference/comparison.csv, reference/cria_summary.csv와 reference/cria_transfer_summary.csv는 공개 기록의 선별과 예측 결과다. comparison.csv의 양의 diff는 residual_increments의 오차가 baseline보다 작다는 뜻이다. 에피소드들을 같은 비중으로 평균했다. 4번째 작업의 주 비교는 baseline=residual이다.
- 본문에 채택하지 않은 선형계획, 선형 감속, 접선 운동과 실패 사례도 reference에 남겼다.

## 실행

Python 3.12를 기준으로 압축을 푼 폴더에서 실행한다. 결과는 out에 쓴다. reference의 원래 결과는 그대로 둔다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_results.py
```

verify_results.py는 배포된 표와 분기 궤적의 요약량으로 주요 계산을 다시 한다. 시뮬레이션을 새로 돌리거나 원본 로그를 가져오지 않는다. numpy와 scipy만 있어도 된다. simulation_checks.txt는 탐색 시점의 콘솔 기록이며 실행 시간 값은 장비마다 달라진다.

```bash
python run.py arm
python run.py logs
```

첫 명령은 로컬 MuJoCo 실험과 이론 검산을 차례로 수행한다. 두 번째는 공개 Hugging Face 데이터 원본 600개(약 144 MiB)를 가져와 개별 파일의 SHA-256을 확인하고 모델을 학습한다. run.py all은 두 작업을 모두 한다. 다운로드 오류가 나면 이미 검증된 파일은 유지한 채 다시 실행할 수 있다. 원본의 구조를 검토한 check_data.py는 공개 메타데이터 점검용 선택 절차다. 실행하면 out/source_audit.json을 쓴다. 먼저 out을 생성한다.

주 검사의 최소 실행 경로는 아래와 같다.

```bash
mkdir -p out
python continuous.py
python continuous_check.py
```

## 구분과 한계

모든 격자 분기의 실제 최대 힘을 시뮬레이터에서 얻은 후, 일부 시점만 평가했다면 얼마를 놓쳤을지 비교한다. 절대 접촉력 오차, 실제 실행시간 개선, 실물 안전성, 접촉 이탈 이후 작업 성공률은 측정하지 않았다. 시간창은 분기별 전환 시각에 고정하지 않고 모든 분기에 공통인 기준 시각에서 시작한다. 제어기 정지 규칙에 따라 효과가 크게 달라진다.

초기 탐색과 후속 검사를 파일로 분리했다. protocol.md는 플러그 3 데이터용이다. fixed_plan.md, dense_plan.md, joint_plan.md, confirm_plan.md, multi_plan.md, continuous_plan.md는 각각의 추가 검사 계획이다. 파일 해시가 있는 경우 변경 여부를 확인할 수 있다. 외부 기관에 등록한 실험은 아니다. 120건의 중간 설정 실험은 동일한 초기 상태를 다시 사용했다. 시뮬레이션과 CRIA 실험은 서로 다른 로봇, 힘 정의, 개입을 사용한다. 명령 이력으로 미래 힘을 예측하는 실험만으로 제동 방법의 인과 효과를 식별할 수 없다.

review.py는 표와 본문에 숫자를 직접 기록한 보고서 원본이다. 업데이트된 CSV를 자동으로 문장에 반영하지 않는다. 실행할 때 out/fixed.csv와 Linux 시스템의 Noto Sans CJK Regular/Bold, PyMuPDF 1.26.6, matplotlib 3.10.8, fonttools 4.61.1이 추가로 필요하다. 같은 폴더에 contact_review_ko.pdf를 생성한다.

## 출처

- Yi Qiao, Maolin Zheng, Haoran Sun, Lujia Dong, Wenzhao Lian. CRIA / MAIA, 2026. https://huggingface.co/datasets/Joringell/CRIA 및 https://arxiv.org/abs/2610.21686 . CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . 원시 에피소드나 영상을 동봉하지 않았다. 에피소드 선별, 원시 힘 크기 계산, 특징 추출, 학습과 통계 요약은 자체 분석이다. 사용한 경로와 원본 지문은 cria_manifest.json을 참조한다.
- Google DeepMind, MuJoCo Menagerie, Franka Emika Panda. https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda . 재배포한 panda.xml은 원본이며 license.txt에 Apache License 2.0을 포함한다. arm.py는 실행 시 메모리에서 손가락, 원래 접촉 형상과 시각 형상을 제외하고 중력 보상, 구형 끝단, 평면 및 센서를 추가한다. 실제 Panda 드라이버나 커넥터의 물성 모델을 재현하지 않았다.
- ROS 1 Noetic 경계조건은 https://github.com/ros-controls/ros_controllers/blob/noetic-devel/joint_trajectory_controller/include/joint_trajectory_controller/stop_trajectory_builder.h 에서 확인했다. ROS 2의 일정 감속 비교는 https://control.ros.org/jazzy/doc/ros2_controllers/joint_trajectory_controller/doc/decelerate_on_cancel.html 을 참고했다. 수치 실험은 이들 명령 규칙의 독립적인 단순화다.
