# Matia

Matiaは、SNNを用いて筋肉へ指令を出し、人体運動を再現するプロジェクトです。

## プロジェクト構成

```text
.
├── body/
│   ├── arm/        # 腕制御PoC（IK + SNN residual）
│   ├── neck/
│   └── voice/
├── muscle/         # 筋肉制御の基盤
├── playground/     # 実験・可視化
└── snn/            # 汎用SNN基盤
```

## アーキテクチャ概要

```mermaid
graph TD
        subgraph World_Space [World Space]
                Target[Target / 障害物]
                RenderedHand[Rendered Self-Hand]
    end

        subgraph Perception_Space [Perception Space]
                Vision[Vision Sensor / Camera]
                Proprio[Proprioception / 深部感覚]
                SelfEst[Self Estimator]
    end

        subgraph Brain_System [Brain System]
                Router[Intent Router]
                SNN[SNN Controller]
    end

        subgraph Body_Space [Body Space]
                Body[FK / 関節状態]
    end

        subgraph Rendering_Process [Visual Entity Construction]
                PMX[PMX Model / Renderer]
        end

        Target --> Vision
        RenderedHand --> Vision
        Body --> Proprio
        Body --> SelfEst

        Vision --> Router
        Proprio --> Router
        SelfEst --> Router
        Router --> SNN

        SNN --> Body
        Body -- "角度データ" --> PMX
    PMX -- "描画・実体化" --> RenderedHand
```