# Arm 3-Point IK + SNN PoC Design Plan

## 1. Goal

肩+肘を対象に、上位IKと下位SNNを分離した2層制御をPoCとして実装する。

- Upper layer: 3点情報を用いたIKで関節参照を生成
- Lower layer: SNNで追従・保持・安定化を担当
- Scope外: hand/finger制御（Future Work）

## Arm PoC (3D) 実行手順

前提:

- env: `myoArmReachFixed-v0`
- 4DoF: `shoulder1_r2` / `shoulder_elv` / `shoulder_rot` / `elbow_flexion`
- IK: `SpatialArmIK` (DLS)
- 軸ブレンド: `--yaw-mix --pitch-mix --roll-mix`

### 1. 学習 (manual baseline)

```bash
python -W ignore body/arm/train.py \
    --episodes 180 \
    --rollout-steps 220 \
    --eval-episodes 3 \
    --seed 2026 \
    --bias-gain 0.3318813348193963 \
    --intent-bonus 0.11975176867860461 \
    --lambda-early 0.1610604984187854 \
    --lambda-mid 0.5933054508866646 \
    --lambda-late 0.753683677232776 \
    --hand-weight 0.98315598209266 \
    --elbow-weight 0.6597104570539309 \
    --yaw-mix 0.27036250484919117 \
    --pitch-mix 0.4167801622396212 \
    --roll-mix 0.4680364073884512 \
    --residual-scale 0.2418999332974685 \
    --eval-progress 0.7114567874645794 \
    --save-best temp/arm_best_3d_opt24.json
```

### 2. 評価 (3-seed gate)

```bash
python -W ignore body/arm/train.py \
    --eval-only \
    --eval-model temp/arm_best_3d_opt24.json \
    --eval-seeds 3 \
    --eval-episodes 3 \
    --eval-rollout-steps 220 \
    --eval-progress 0.7114567874645794 \
    --reach-gate 0.60 \
    --hold-gate 0.40
```

### 3. トレース出力

```bash
python -W ignore body/arm/train.py \
    --eval-only \
    --eval-model temp/arm_best_3d_opt24.json \
    --eval-seeds 1 \
    --eval-episodes 1 \
    --eval-rollout-steps 220 \
    --eval-progress 0.7114567874645794 \
    --trace-out temp/arm_trace_3d_eval.json
```

### 4. 可視化

manim (3D動画):

```bash
python -W ignore playground/visual.py \
    --backend manim \
    --input temp/arm_trace_3d_eval.json \
    --out temp/arm_trace_3d_eval_r3.mp4 \
    --quality l \
    --fps 24
```

matplotlib (静止画):

```bash
python -W ignore playground/visual.py \
    --backend matplotlib \
    --input temp/arm_trace_3d_eval.json \
    --out temp/arm_trace_3d_eval_plot.png
```

### 5. 合格基準 (PoC)

- `ee_success_rate_mean >= 0.60`
- `ee_hold_success_mean >= 0.40`
- `gate_pass_all = 1.0`

補足:

- `--eval-seeds` は seed値の列挙ではなく seed数を指定する整数引数です。
- `--hold-tol` のデフォルトは `0.20` です。

## 探索 (Optional)

manual再現を標準運用とし、探索は補助用途です。

```bash
python -W ignore body/arm/exploration.py \
    --n-trials 4 \
    --train-episodes 4 \
    --rollout-steps 120 \
    --objective-seeds 2 \
    --residual-scale-min 0.10 \
    --residual-scale-max 0.30 \
    --eval-progress-min 0.45 \
    --eval-progress-max 0.75 \
    --model-out temp/arm_optuna_tuned.json
```

## MyoSuite調査メモ (肩+肘 PoC)

- shoulder単独env IDは見つからず、腕系候補は `myoArmReachFixed-v0` / `myoArmReachRandom-v0`

肩関連joint（`myoArmReachFixed-v0`）:

- `sternoclavicular_r2`, `sternoclavicular_r3`
- `acromioclavicular_r1`, `acromioclavicular_r2`, `acromioclavicular_r3`

肩関連actuator (`myoArmReachFixed-v0`):

- `DELT1`, `DELT2`, `DELT3`
- `SUPSP`, `INFSP`, `SUBSC`
- `TMIN`, `TMAJ`
- `PECM1`, `PECM2`, `PECM3`
- `LAT1`, `LAT2`, `LAT3`
- `CORB`, `TRIlong`

肘関連actuator (`myoArmReachFixed-v0`):

- `TRIlong`, `TRIlat`, `TRImed`, `ANC`
- `BIClong`, `BICshort`, `BRA`, `BRD`

設計メモ:

- `TRIlong` は肩と肘にまたがる二関節筋のため、肩群/肘群の完全分離は不安定化しやすい
- PoCでは actuator を「肩主担当」「肘主担当」「共有 (biarticular)」で扱う
- 高位はIK、低位はSNN residualに分離して進める