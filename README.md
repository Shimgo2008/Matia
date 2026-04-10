# Title

<@title>は、SNNを用いて筋肉に指令を出して、人体を再現するためのプロジェクトです。

# 構成
```sh
❯ tree
.
├── body
│   ├── arm  # 腕全般を管理するSNN
│   │   ├── elbow
│   │   ├── hand
│   │   └── shoulder
│   ├── neck # 首を管理するSNN
│   ├── lower_body # 下半身全般を管理. 自立むずそうだからSNNは使わない
│   ├── spine # 背骨を管理するSNN
│   └── voice # 声帯を管理するSNN. 横隔膜もここで管理. 
├── data
├── models
├── muscle  # 筋肉を管理するAbstract Classなど. Myusuite使う.
│   ├── __init__.py
│   └── main.py
├── playground  # 実験用
│   ├── hoge.py
│   ├── test.py
│   └── visual.py  # manimありがとう
└── snn
    ├── __init__.py
    ├── spike.py  # SNNのABCなど
    └── train.py  # SNNの学習のためのABCなど
```

voice吹子にモデル化してeffectorとして声帯かなぁ... 最後にボイチェンかけてそれっぽく聞こえれば御の字