<div align="center">

# 씬그래프 기반 환경 변화 인식 및 자기일관성을 고려한 작업 재수립 SW

### Scene Graph-Based Environment Change Recognition and Self-Consistent Task Replanning

**RIRO Lab, KAIST**

[![Dataset](https://img.shields.io/badge/Dataset-existence--aware--sg--replanning--dataset-2ea44f)](https://github.com/rirolab/existence-aware-sg-replanning-dataset)
![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-22314E)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

## 개요

로봇이 작업하는 동안 사람이 물체를 놓고, 치우고, 옮기고, 가립니다. 이 저장소는 RGB-D 관측으로 이런 변화를 장면 그래프에 반영합니다. 그리고 갱신된 그래프로 남은 작업을 다시 계획합니다.

- **확률적 노드 존재 추정:** 물체 노드마다 존재 확률(log-odds)을 둡니다. 저장된 물체 지도와 현재 depth 관측 사이의 residual로 geometric score를 계산하고, 프레임마다 누적해 확률을 갱신합니다. 확률이 기준보다 낮아지면 노드를 삭제합니다.
- **임무 관련 부분 장면 그래프:** 작업에 필요한 물체와 구조물만 open-vocabulary 인식으로 찾습니다. 각 물체는 가장 가까운 부모 하나와의 관계(on, in)만 유지합니다.
- **수행 가능성 검증 기반 LLM 재계획:** LLM이 여러 후보 계획을 병렬로 만듭니다. 기호 검사기가 PDDL 행동 규칙대로 각 계획을 한 단계씩 실행해 보며 전제조건과 목표 달성을 확인하고, 다수결(자기일관성)로 최종 계획을 고릅니다. 정해진 시점마다 장면 그래프를 보고 계획을 유지할지 다시 만들지 판단합니다.

## 설치

Ubuntu 22.04, ROS 2 Humble, Python 3.10에서 테스트했습니다.

```bash
git clone https://github.com/rirolab/existence-aware-sg-replanning-code && cd existence-aware-sg-replanning-code
source /opt/ros/humble/setup.bash

# (optional) Fast Downward: only for the classical planner path in task_planner/plan_monitor.py
git clone https://github.com/aibasel/downward vendor/fast-downward
(cd vendor/fast-downward && git checkout 824499f && ./build.py)
```

인식 서버용 모델과 Python 환경은 `model_weights/`, `runtime/envs/`에 둡니다(패키지 목록: `runtime/environments/`, LLM 서버용 vLLM 환경은 `llm`). 준비 상태는 `./scripts/check_runtime.sh --profile workstation`으로 확인합니다.

| 역할 | 모델 |
| --- | --- |
| Open-vocabulary 검출 | GroundingDINO (Swin-T OGC) |
| 분할 / 추적 | MobileSAM, [MASA](https://github.com/siyuanliii/masa) |
| 물체 재연결 특징 | DINOv3 ViT-S/16 |
| 작업 계획 | Qwen3.5-27B (vLLM) |

## 장면 그래프 실행

녹화(rosbag) 하나를 재생하면서 장면 그래프를 만들고, 브라우저에서 RGB 영상, 2D·3D 박스, 장면 그래프, 물체별 존재 확률을 봅니다. 녹화는 [existence-aware-sg-replanning-dataset](https://github.com/rirolab/existence-aware-sg-replanning-dataset)의 `recordings/`에 있습니다. 실시간 카메라 입력은 `scripts/start_oak_camera.sh`로 받습니다.

```bash
./scripts/start_perception_servers.sh --profile workstation configs/scenes/eval2_t02.json
./scripts/start_live_system.sh --profile workstation --input-config live_oak_rectified configs/scenes/eval2_t02.json
./scripts/start_web_visualization.sh --profile workstation   # http://127.0.0.1:8091
./scripts/play_rosbag_input.sh --profile workstation --input-config live_oak_rectified <bags>/T02_C10_1105_183137
```

실행 기록(프레임별 장면 그래프, 존재 확률)은 `outputs/debug_runs/run_*/status.jsonl`에 저장됩니다. 존재 추정 설정은 `configs/belief/object_existence.json`에 있습니다.

## 작업 재계획

LLM 서버를 띄운 뒤, 저장된 실행 기록의 장면 그래프로 계획을 세웁니다. 작업 지시문과 장소별 가능한 관계는 `configs/llm_replanner/`, `configs/planning/`에 있습니다.

```bash
scripts/llm_replanner/serve_vllm.sh /path/to/Qwen3.5-27B qwen3.5-27b 28101 0

PYTHONPATH=src python3 scripts/llm_replanner/plan_on_run.py --task T02 \
  --run-dir outputs/debug_runs/run_<id> --at-s 5 30 60 \
  --llm-url http://127.0.0.1:28101/v1/chat/completions --llm-model qwen3.5-27b
```

`--at-s`로 준 시각마다 그때의 장면 그래프를 읽습니다. 첫 시각에는 지시문에서 목표를 정하고 계획을 만들고, 이후에는 계획을 유지하거나 다시 만듭니다. 로봇이 이미 끝낸 행동은 입력으로 받지 않으므로, 처음 계획이 그 시각의 장면에서도 실행 가능하면 그대로 유지합니다. 냉장고처럼 문이 있는 장소는 닫혀 있다고 보며, 열려 있으면 `--open`으로 알려 줍니다. LLM에 실제로 들어가는 프롬프트는 `scripts/llm_replanner/render_prompts.py`로 확인할 수 있습니다.

## 저장소 구성

```text
src/probabilistic_voxel_sg/   ROS 2 scene graph node (perception, mapping, object existence, relations) and offline LLM task planner
src/robot_mask/               robot body masks for depth gating
web_visualization/            read-only scene graph web view
configs/                      scenes, existence model, relations, PDDL tasks, LLM prompts
scripts/                      launchers, LLM server, planner entry point
tests/                        PYTHONPATH=.:src python3 -m pytest -q
```

## 감사의 글

[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO), [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), [MASA](https://github.com/siyuanliii/masa), [DINOv3](https://github.com/facebookresearch/dinov3), [Fast Downward](https://github.com/aibasel/downward), [Qwen](https://github.com/QwenLM)의 코드와 모델을 사용합니다. 각 코드와 모델은 자기 라이선스를 따릅니다(Fast Downward GPL-3.0, GroundingDINO·MASA Apache-2.0, DINOv3 DINOv3 License, Ultralytics 모델 AGPL-3.0).

## 라이선스

이 저장소의 코드는 [MIT 라이선스](LICENSE)를 따릅니다. 위의 외부 코드와 모델 가중치는 이 저장소에 들어 있지 않으며, 각자의 라이선스를 따릅니다.
