# import numpy as np
# import json
# from typing import Any, Mapping, Sequence
# from snn.spike import AbstractLIFNeuron, AbstractMuscleSpikeLearner


# class LIFNeuron(AbstractLIFNeuron):
#     def __init__(self, weight_dim: int, threshold: float = 1.0, decay: float = 0.95) -> None:
#         super().__init__(weight_dim=weight_dim, threshold=threshold, decay=decay)
#         # 初期重みを少し高めに設定し、探索を促す
#         self.weights = np.random.uniform(0.08, 0.28, size=weight_dim)
#         self.adaptive_threshold = 0.0
#         self.threshold_increment = 0.15
#         self.threshold_recovery = 0.96

#     def update(self, stimuli: np.ndarray) -> float:
#         self.weights = self.safe_array(self.weights, nan_val=0.1, posinf_val=1.2, neginf_val=0.001)
#         self.potential = self.safe_scalar(self.potential, nan_val=0.0, posinf_val=0.0, neginf_val=0.0)
#         self.adaptive_threshold = self.safe_scalar(self.adaptive_threshold, nan_val=0.0, posinf_val=0.0, neginf_val=0.0)
#         # 内部電位の更新
#         self.potential += np.dot(stimuli, self.weights)

#         current_threshold = self.threshold + self.adaptive_threshold
#         if self.potential >= current_threshold:
#             self.potential = 0.0  # 発火後はリセット
#             # 発火後はしきい値を一時的に上げて連打を抑える
#             self.adaptive_threshold += self.threshold_increment
#             return 1.0

#         # 時間経過でしきい値を回復させる
#         self.adaptive_threshold *= self.threshold_recovery
#         self.potential *= self.decay  # 時間減衰
#         return 0.0

#     def to_dict(self) -> dict[str, float | list[float]]:
#         safe_w = self.safe_array(self.weights, nan_val=0.1, posinf_val=1.2, neginf_val=0.001)
#         return {
#             "threshold": self.threshold,
#             "adaptive_threshold": self.safe_scalar(self.adaptive_threshold, nan_val=0.0, posinf_val=0.0, neginf_val=0.0),
#             "decay": self.decay,
#             "weight": safe_w.tolist(),
#             "potential": self.safe_scalar(self.potential, nan_val=0.0, posinf_val=0.0, neginf_val=0.0)
#         }

#     def reset_state(self) -> None:
#         self.potential = 0.0
#         self.adaptive_threshold = 0.0


# class MyoSpikeLearner(AbstractMuscleSpikeLearner):
#     def __init__(self, num_muscles: int = 6, sensors_per_type: int = 64) -> None:
#         super().__init__(num_muscles=num_muscles, sensors_per_type=sensors_per_type, sensor_channels=2)
#         # 入力は error と velocity の2軸に抽象化
#         self.traces = [np.zeros(self.num_sensors) for _ in range(num_muscles)]
#         self.spike_memory = np.zeros(num_muscles)
#         self.neurons = [LIFNeuron(weight_dim=self.num_sensors) for _ in range(num_muscles)]

#         # 筋肉の役割定義 (MyoSuiteのインデックスに基づく)
#         # 0,1,2: 三頭筋群(伸筋) / 3,4,5: 二頭筋・上腕筋(屈筋)
#         self.set_muscle_groups(extensors=[0, 1, 2], flexors=[3, 4, 5])

#         self.err_centers = np.linspace(-2.2, 2.2, sensors_per_type)
#         self.vel_centers = np.linspace(-3.0, 3.0, sensors_per_type)
#         self.target_angle = 0.0
#         self.prev_vel = 0.0
#         self.weight_min = 0.001
#         self.weight_max = 1.2
#         self.weight_homeostasis_target = 0.22
#         self.trace_min = 0.0
#         self.trace_max = 2.0

#     def set_target(self, angle: float) -> None:
#         self.target_angle = angle

#     def _get_sensor_activities(self, current_angle: float, velocity: float) -> np.ndarray:
#         """error と velocity のみを符号付きでエンコード"""
#         sigma = 0.18
#         err = self.target_angle - current_angle
#         act_err = np.exp(-((self.err_centers - err) ** 2) / (2 * sigma**2))
#         act_vel = np.exp(-((self.vel_centers - velocity) ** 2) / (2 * sigma**2))

#         # 確率サンプリングではなく連続値を使って、保持時の揺らぎを抑える
#         probs = np.concatenate([act_err, act_vel])
#         return np.clip(probs, 0.0, 1.0)

#     def _apply_reciprocal_inhibition(
#         self,
#         spikes: Sequence[float] | np.ndarray,
#         error: float,
#         velocity: float,
#     ) -> np.ndarray:
#         return self.apply_reciprocal_inhibition(spikes, error, velocity, deadband=0.02)

#     def get_action(self, current_angle: float, velocity: float) -> np.ndarray:
#         sensors = self._get_sensor_activities(current_angle, velocity)
#         out_spikes = np.zeros(self.num_muscles, dtype=float)
#         for i, neuron in enumerate(self.neurons):
#             out_spikes[i] = neuron.update(sensors)
#         error = self.target_angle - current_angle
#         self.prev_vel = velocity
#         return self._apply_reciprocal_inhibition(out_spikes, error, velocity)

#     def get_intent(self, current_angle: float, velocity: float) -> Mapping[str, Any]:
#         """高レベル命令を返す: 到達(reach)か保持(hold)かをSNN活動から判断する。"""
#         snn_spikes = self.get_action(current_angle, velocity)
#         error = float(self.target_angle - current_angle)
#         dist = abs(error)
#         speed = abs(float(velocity))
#         moving_away = np.sign(velocity) == np.sign(current_angle - self.target_angle)
#         ext_level, flex_level = self.muscle_group_levels(snn_spikes)
#         drive_level = max(ext_level, flex_level) / max(1.0, len(self.EXTENSORS))
#         co_activation = min(ext_level, flex_level) / max(1.0, len(self.EXTENSORS))

#         mode = "reach"
#         if (dist < 0.12 and speed < 0.35) or (dist < 0.08 and moving_away) or (co_activation > 0.35 and dist < 0.2):
#             mode = "hold"

#         intent = {
#             "mode": mode,
#             "effort": float(np.clip(0.15 + 0.75 * drive_level + 0.35 * dist, 0.10, 1.0)),
#             "damping": float(np.clip(0.25 + 0.8 * speed + 0.5 * co_activation, 0.25, 1.0)),
#             "direction": 1 if error >= 0.0 else -1,
#             "snn_spikes": snn_spikes.tolist(),
#         }
#         self.prev_vel = velocity
#         return intent

#     def update_weights(
#         self,
#         current_angle: float,
#         velocity: float,
#         last_spikes: Sequence[float] | np.ndarray,
#         reward_signal: float,
#     ) -> None:
#         """
#         相反抑制を考慮した重み更新
#         """
#         lr = 0.01
#         self.prev_vel = velocity
#         sensors = self._get_sensor_activities(current_angle, velocity)
#         last_spikes = self.safe_vector(last_spikes, nan_val=0.0, posinf_val=1.0, neginf_val=0.0)
#         # 最近の発火履歴を残し、報酬との時間的な結びつきを補強
#         self.spike_memory = 0.8 * self.spike_memory + 0.2 * last_spikes
#         self.spike_memory = self.safe_vector(self.spike_memory, nan_val=0.0, posinf_val=1.0, neginf_val=0.0)
        
#         # ターゲットまでの距離と方向
#         error = self.target_angle - current_angle

#         for i, neuron in enumerate(self.neurons):
#             # 1. 資格トレースの更新（どのセンサーがこの筋肉を動かしたか）
#             safe_trace = self.safe_trace(self.traces[i], self.trace_min, self.trace_max)
#             base_trace = 0.6 * safe_trace + 0.4 * sensors
#             # 直近で発火した筋のトレースを強調
#             self.traces[i] = np.clip(
#                 base_trace * (1.0 + 0.25 * self.spike_memory[i]),
#                 self.trace_min,
#                 self.trace_max,
#             )

#             if last_spikes[i] > 0:
#                 # 2. 役割に応じた報酬の補正（方向性の学習を加速）
#                 # error > 0 ならば「もっと曲げたい」 -> 屈筋(FLEXORS)を褒める
#                 if error > 0:
#                     role_bonus = 1.0 if i in self.FLEXORS else -1.5
#                 # error < 0 ならば「もっと伸ばしたい」 -> 伸筋(EXTENSORS)を褒める
#                 else:
#                     role_bonus = 1.0 if i in self.EXTENSORS else -1.5

#                 # 3. 相反抑制のシミュレート
#                 # ターゲットに近い時(誤差小)、反対側の筋肉が発火したらペナルティ
#                 if abs(error) < 0.2:
#                     if (error > 0 and i in self.EXTENSORS) or (error < 0 and i in self.FLEXORS):
#                         role_bonus -= 1.5  # ブレーキが強すぎるのを防ぐ

#                 # 重み更新の適用
#                 update_val = lr * reward_signal * role_bonus * self.traces[i]
#                 update_val = np.clip(update_val, -0.03, 0.03)
#                 neuron.weights += update_val

#             # 4. ウェイトの恒常性維持（死滅と暴走の防止）
#             # L1正則化的な減衰を加え、重要なシナプス以外を削ぎ落とす
#             neuron.weights = neuron.apply_weight_homeostasis(
#                 neuron.weights,
#                 decay_rate=0.0001,
#                 homeostasis_rate=0.0005,
#                 target=self.weight_homeostasis_target,
#                 min_w=self.weight_min,
#                 max_w=self.weight_max,
#             )

#     def supervised_update(
#         self,
#         current_angle: float,
#         velocity: float,
#         target_spikes: Sequence[float] | np.ndarray,
#         lr: float = 0.02,
#     ) -> None:
#         """教師スパイクに合わせるための単純なデルタ学習"""
#         sensors = self._get_sensor_activities(current_angle, velocity)
#         target_spikes = np.asarray(target_spikes, dtype=float)

#         pred_spikes = np.zeros(self.num_muscles, dtype=float)
#         for i, neuron in enumerate(self.neurons):
#             pred_spikes[i] = neuron.update(sensors)

#         for i, neuron in enumerate(self.neurons):
#             err = target_spikes[i] - pred_spikes[i]
#             update_val = lr * err * sensors
#             update_val = np.clip(update_val, -0.03, 0.03)
#             neuron.weights += update_val
#             neuron.weights = neuron.apply_weight_homeostasis(
#                 neuron.weights,
#                 decay_rate=0.0001,
#                 homeostasis_rate=0.0005,
#                 target=self.weight_homeostasis_target,
#                 min_w=self.weight_min,
#                 max_w=self.weight_max,
#             )

#     def _rescue_if_saturated(self) -> None:
#         all_w = np.concatenate([
#             n.safe_array(n.weights, nan_val=0.1, posinf_val=self.weight_max, neginf_val=self.weight_min)
#             for n in self.neurons
#         ])
#         low_ratio = float(np.mean(all_w <= (self.weight_min + 1e-6)))
#         high_ratio = float(np.mean(all_w >= (self.weight_max - 1e-6)))
#         # どちらかに35%以上張り付いていたら再初期化して学習回復を優先
#         if low_ratio > 0.35 or high_ratio > 0.35:
#             for neuron in self.neurons:
#                 neuron.weights = np.random.uniform(0.08, 0.28, size=neuron.weights.shape)
#                 neuron.potential = 0.0
#                 neuron.adaptive_threshold = 0.0

#     def save_brain(self, filepath: str = "final_brain_model.json") -> None:
#         for neuron in self.neurons:
#             neuron.weights = neuron.safe_array(
#                 neuron.weights,
#                 nan_val=self.weight_homeostasis_target,
#                 posinf_val=self.weight_max,
#                 neginf_val=self.weight_min,
#                 min_clip=self.weight_min,
#                 max_clip=self.weight_max,
#             )
#             neuron.potential = neuron.safe_scalar(neuron.potential, nan_val=0.0, posinf_val=0.0, neginf_val=0.0)
#             neuron.adaptive_threshold = neuron.safe_scalar(neuron.adaptive_threshold, nan_val=0.0, posinf_val=0.0, neginf_val=0.0)

#         self.traces = [self.safe_trace(t, self.trace_min, self.trace_max) for t in self.traces]
#         self.spike_memory = self.safe_vector(self.spike_memory, nan_val=0.0, posinf_val=1.0, neginf_val=0.0)
#         self.prev_vel = self.safe_scalar(self.prev_vel, nan_val=0.0, posinf_val=0.0, neginf_val=0.0)

#         states = [n.to_dict() for n in self.neurons]
#         data = {
#             "neurons": states,
#             "target": self.target_angle,
#             "num_sensors": self.num_sensors,
#             "traces": [t.tolist() for t in self.traces],
#             "spike_memory": self.spike_memory.tolist(),
#             "prev_vel": self.prev_vel,
#             "muscle_map": self.muscle_map(),
#         }
#         self.safe_json_dump(filepath, data)

#     def load_brain(self, filepath: str = "final_brain_model.json") -> None:
#         with open(filepath, "r") as f:
#             data = json.load(f)
#             for n, state in zip(self.neurons, data["neurons"]):
#                 loaded_w = np.array(state.get("weight", []), dtype=float)
#                 loaded_w = self.safe_array(
#                     loaded_w,
#                     nan_val=self.weight_homeostasis_target,
#                     posinf_val=self.weight_max,
#                     neginf_val=self.weight_min,
#                 )
#                 if loaded_w.shape == n.weights.shape:
#                     n.weights = loaded_w
#                 elif loaded_w.size > 0:
#                     copy_dim = min(loaded_w.size, n.weights.size)
#                     n.weights[:copy_dim] = loaded_w[:copy_dim]
#                 n.weights = np.clip(n.weights, self.weight_min, self.weight_max)
#                 n.potential = n.safe_scalar(state.get("potential", 0.0), nan_val=0.0, posinf_val=0.0, neginf_val=0.0)
#                 n.adaptive_threshold = n.safe_scalar(
#                     state.get("adaptive_threshold", 0.0),
#                     nan_val=0.0,
#                     posinf_val=0.0,
#                     neginf_val=0.0,
#                 )
#             loaded_traces = data.get("traces", [])
#             if len(loaded_traces) == self.num_muscles:
#                 for i, trace in enumerate(loaded_traces):
#                     trace_arr = np.array(trace, dtype=float)
#                     trace_arr = self.safe_trace(trace_arr, self.trace_min, self.trace_max)
#                     if trace_arr.shape == self.traces[i].shape:
#                         self.traces[i] = trace_arr
#                     elif trace_arr.size > 0:
#                         copy_dim = min(trace_arr.size, self.traces[i].size)
#                         self.traces[i][:copy_dim] = trace_arr[:copy_dim]
#             loaded_mem = np.array(data.get("spike_memory", []), dtype=float)
#             loaded_mem = self.safe_vector(loaded_mem, nan_val=0.0, posinf_val=1.0, neginf_val=0.0)
#             if loaded_mem.shape == self.spike_memory.shape:
#                 self.spike_memory = loaded_mem
#             self.prev_vel = self.safe_scalar(data.get("prev_vel", 0.0), nan_val=0.0, posinf_val=0.0, neginf_val=0.0)
#         self._rescue_if_saturated()

#     def reset_dynamics(self, reset_traces: bool = False) -> None:
#         self.prev_vel = 0.0
#         self.spike_memory = np.zeros(self.num_muscles)
#         if reset_traces:
#             self.traces = [np.zeros(self.num_sensors) for _ in range(self.num_muscles)]
#         self.reset_neuron_states(self.neurons)
