# /// script
# dependencies = [
#   "manim",
#   "numpy",
#   "myosuite",
# ]
# ///

from manim import *
import json
import numpy as np

class MyoVisualizer(Scene):
    def construct(self):
        # 1. データの読み込み
        try:
            with open("data.json", "r") as f:
                data = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError("data.json が見つかりません。main.py を実行してデータを生成してください。")

        # 2. 座標とパーツの定義
        shoulder_pos = LEFT * 2 + UP
        elbow_pos = shoulder_pos + DOWN * 2
        hand_pos = elbow_pos + DOWN * 2
        
        shoulder = Dot(shoulder_pos)
        upper_arm = Line(shoulder_pos, elbow_pos, color=BLUE)
        Elbow = Dot(elbow_pos)
        # 初期位置は肘から垂直下向きにしておきます
        forearm = Line(elbow_pos, elbow_pos + DOWN * 2, color=RED)
        Hand = Dot(hand_pos)

        arm_group = VGroup(upper_arm, forearm, shoulder, Elbow)

        # 3. 筋肉バーの作成
        muscle_bars = VGroup(*[
            Rectangle(width=0.4, height=0.1, fill_opacity=0.8, fill_color=GRAY)
            .shift(RIGHT * (1 + i * 0.6) + DOWN * 2)
            for i in range(len(data[0]["muscles"]))
        ])

        self.add(arm_group, muscle_bars)

        # --- ラベルの定義 ---
        # 1. 小さめのフォントサイズを指定
        s_label = Text("Shoulder", font_size=20).next_to(shoulder, UP)
        e_label = Text("Elbow", font_size=20)
        h_label = Text("Hand", font_size=20)

        # 2. アップデーター（追従設定）を追加
        # これにより、HandやElbowがrotateで動いても自動で付いていきます
        e_label.add_updater(lambda m: m.next_to(Elbow, UR, buff=0.1))
        h_label.add_updater(lambda m: m.next_to(Hand, RIGHT, buff=0.2))

        self.add(s_label, e_label, h_label)

# --- アニメーションループ ---
        fps = 60
        last_angle = 0
        
        for frame_data in data:
            new_angle = frame_data["angle"]
            diff = new_angle - last_angle

            # run_time を wait の時間と合わせることで、連続した動きになります
            self.play(
                # 前腕を回転させる
                Rotate(
                    forearm, 
                    angle=diff, 
                    about_point=elbow_pos, 
                    axis=OUT
                ),
                Rotate(
                    Hand, 
                    angle=diff, 
                    about_point=elbow_pos, 
                    axis=OUT
                ),

                *[
                    muscle_bars[i].animate.stretch_to_fit_height(
                        max(frame_data["muscles"][i] * 3, 0.1), 
                        about_edge=DOWN
                    ).set_color(interpolate_color(GRAY, RED, frame_data["muscles"][i]))
                    for i in range(len(frame_data["muscles"]))
                ],
                run_time=1/fps,    # 1フレーム分の時間で動かす
                rate_func=linear   # カクつかないように線形で動かす
            )

            last_angle = new_angle
