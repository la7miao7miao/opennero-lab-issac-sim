# OpenNero Lab Isaac Sim (`opennero-lab-issac-sim`)

Standalone, reproducible NVIDIA Isaac Sim workcell & dual-arm OpenNero 16-DoF simulation environment.

本仓库将优化后的 **OpenNero 双臂桌面/货架工作站仿真场景** 打包为完全独立、可复现的开源 Python 包，内含全套 USD/URDF 资产、贴图纹理、静态与物理校验套件以及 USD 导出工具。

<p align="center">
  <img src="docs/images/overview_frame.png" alt="Workcell Overview" width="48%" />
  <img src="docs/images/room_architecture.png" alt="Lab Room Architecture" width="48%" />
</p>
<p align="center">
  <img src="docs/images/bottles_lineup.png" alt="Bottles Lineup" width="48%" />
  <img src="docs/images/overview_top.png" alt="Top-Down View" width="48%" />
</p>

## Highlights / 场景特性

- **Dual-Arm OpenNero 16-DoF Contract (`DofMap`)**:
  - Clean 16D state/action interface (`left.joint1..7.rad`, `left.gripper.m`, `right.joint1..7.rad`, `right.gripper.m`) mapped onto the 19-DoF `dual_nero_isaac` URDF/USD articulation.
  - Tuned gripper rubber physics material, prismatic drive stiffness/damping, and contact offsets.
- **3 Calibrated Policy Cameras (`CAMERAS`)**:
  - `top` (848×480 @ 30 Hz, RealSense D435 on stand hinge chain)
  - `left_wrist` & `right_wrist` (640×480 @ 30 Hz, RealSense D405 with CAD bracket `nero_d405_mount_isaac.usda` + `d405.stl` housing)
- **5-Tier Industrial Rack & Lab Room Shell**:
  - 5-tier rack workcell (`white_shelf_room_v2.usd` + custom upper/lower shelf tiers & decor props) inside a 4.23×3.90×3.20 m PBR architectural lab shell (`lab_room_shell.usd`) with 4 ceiling lights, key/fill lights, and window portal light.
- **Manipulated Props & Domain Randomization**:
  - 3 meter-scale PET beverage bottle variants (`ganten` 570 mL, `mizone` 600 mL, `nongfu` 550 mL) with coupled water-column mass & center-of-mass sampling (`sample_bottle_mass_and_com`).
  - Measured kraft cardboard tray (`brown_cardboard_tray.usda`) with non-overlapping collision plates and textured visual panels/labels.
  - Built-in visual lighting, material tint, and pose randomization hooks in `OpenNeroSimEnv`.

## Repository Structure

```text
opennero-lab-issac-sim/
├── opennero_sim/
│   ├── __init__.py        # Public API exports
│   ├── asset_spec.py      # 16-DoF contract, camera intrinsics/extrinsics, bottle specs
│   ├── kinematics.py      # Joint limits, ready pose, RPY-to-rotation helper
│   ├── scene_builder.py   # OpenUSD scene composer & OpenNeroSimEnv (Isaac Sim)
│   ├── build_bottles.py   # Procedural OpenUSD generator for the 3 PET bottles
│   ├── export_scene.py    # Export standalone composed USD without launching Kit
│   └── verify_asset.py    # Static OpenUSD audit + live Isaac Sim PhysX/RTX verification
├── assets/
│   ├── robot/             # dual_nero_isaac.usd/.urdf, D405 bracket USDA, extrinsics, d405.stl
│   ├── workcell/          # white_shelf_room_v2.usd + textures
│   └── scene/             # lab_room_shell.usd, brown_cardboard_tray.usda, bottles & textures
├── tests/
│   └── test_asset_spec.py # Unit tests for kinematics, DofMap, rack clearances, USD composition
├── docs/images/           # Preview renders
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Quickstart

### 1. Environment Setup

**Option A — Full NVIDIA Isaac Sim (for live physics & RTX camera rendering):**
Use your Isaac Sim 5.x/6.x Python environment (which provides `isaacsim` and `pxr`), then install this package in editable mode:

```bash
pip install -e .
```

**Option B — OpenUSD only (for static verification, USD export, and unit tests without Isaac Sim):**

```bash
pip install -r requirements.txt usd-core
pip install --no-deps -e .
```

### 2. Run Unit Tests & Static Verification (No GPU / Isaac Sim Required)

```bash
# Run unit tests (DofMap, URDF contract, rack clearance, bottle specs, camera mounts)
python -m unittest discover -s tests -v

# Run full static OpenUSD geometry, collider, texture, and lighting audit
python -m opennero_sim.verify_asset --static-only
```

### 3. Export a Standalone Composed USD Scene

```bash
python -m opennero_sim.export_scene --output outputs/opennero_workcell.usd --bottle ganten
```

### 4. Run Live Isaac Sim Verification & Render Previews

Requires an NVIDIA Isaac Sim Python environment and GPU:

```bash
python -m opennero_sim.verify_asset --gpu 0 --output-dir outputs/verify_preview
```

### 5. Use `OpenNeroSimEnv` in Python

```python
from opennero_sim import OpenNeroSimEnv, READY_Q16

with OpenNeroSimEnv(active_gpu=0, bottle_variant="ganten") as env:
    obs_q16 = env.reset(READY_Q16)
    frames = env.get_camera_rgb()  # {"top": (480,848,3), "left_wrist": (480,640,3), "right_wrist": (480,640,3)}
    state_q16 = env.step(READY_Q16)
```

## License

Released under the [MIT License](LICENSE).
