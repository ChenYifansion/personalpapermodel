window.reviewArchitecture = {
  "name": "IFTT",
  "description": "历史观测进入编码器。辅助预测网络用历史风速生成伪未来风速，和已知未来变量一起送入解码器。两路依次进行 VAN、DFTA 和 LSTM 建模，再经掩码多头注意力融合，输出功率分位数。虚线标示编码器状态传递及训练损失。",
  "source": "据 Liu 等（Applied Energy，2024）图 1 与 §2.1–2.2 重绘",
  "height": 510,
  "nodes": [
    {
      "id": "past",
      "x": 20,
      "y": 32,
      "w": 176,
      "h": 56,
      "lines": [
        "历史输入",
        "多变量观测 → 输入变换"
      ],
      "kind": "input",
      "stages": [
        "input"
      ]
    },
    {
      "id": "future",
      "x": 266,
      "y": 32,
      "w": 176,
      "h": 56,
      "lines": [
        "未来输入",
        "已知变量 → 输入变换"
      ],
      "kind": "input",
      "stages": [
        "input"
      ]
    },
    {
      "id": "afn",
      "x": 524,
      "y": 32,
      "w": 176,
      "h": 56,
      "lines": [
        "AFN 辅助预测",
        "LSTM 编解码 → 前馈"
      ],
      "kind": "aux",
      "stages": [
        "afn"
      ]
    },
    {
      "id": "past-van",
      "x": 20,
      "y": 100,
      "w": 176,
      "h": 56,
      "lines": [
        "VAN 变量加权",
        "门控残差与 Softmax"
      ],
      "kind": "process",
      "stages": [
        "van"
      ]
    },
    {
      "id": "future-van",
      "x": 266,
      "y": 100,
      "w": 176,
      "h": 56,
      "lines": [
        "VAN 变量加权",
        "门控残差与 Softmax"
      ],
      "kind": "process",
      "stages": [
        "van"
      ]
    },
    {
      "id": "past-feature",
      "x": 20,
      "y": 168,
      "w": 176,
      "h": 56,
      "lines": [
        "DFTA 变量注意力",
        "同一时刻的变量关联"
      ],
      "kind": "process",
      "stages": [
        "feature"
      ]
    },
    {
      "id": "future-feature",
      "x": 266,
      "y": 168,
      "w": 176,
      "h": 56,
      "lines": [
        "DFTA 变量注意力",
        "同一时刻的变量关联"
      ],
      "kind": "process",
      "stages": [
        "feature"
      ]
    },
    {
      "id": "past-temporal",
      "x": 20,
      "y": 236,
      "w": 176,
      "h": 56,
      "lines": [
        "DFTA 时间注意力",
        "同一变量的时间依赖"
      ],
      "kind": "process",
      "stages": [
        "temporal"
      ]
    },
    {
      "id": "future-temporal",
      "x": 266,
      "y": 236,
      "w": 176,
      "h": 56,
      "lines": [
        "DFTA 时间注意力",
        "同一变量的时间依赖"
      ],
      "kind": "process",
      "stages": [
        "temporal"
      ]
    },
    {
      "id": "encoder",
      "x": 20,
      "y": 304,
      "w": 176,
      "h": 56,
      "lines": [
        "LSTM 编码器",
        "门控残差与 GRN"
      ],
      "kind": "process",
      "stages": [
        "fusion"
      ]
    },
    {
      "id": "decoder",
      "x": 266,
      "y": 304,
      "w": 176,
      "h": 56,
      "lines": [
        "LSTM 解码器",
        "门控残差与 GRN"
      ],
      "kind": "process",
      "stages": [
        "fusion"
      ]
    },
    {
      "id": "masked-attention",
      "x": 154,
      "y": 372,
      "w": 288,
      "h": 56,
      "lines": [
        "掩码多头注意力",
        "融合历史与解码状态 · 门控残差与 GRN"
      ],
      "kind": "process",
      "stages": [
        "fusion"
      ]
    },
    {
      "id": "power",
      "x": 154,
      "y": 440,
      "w": 288,
      "h": 56,
      "lines": [
        "功率分位数预测",
        "前馈输出 P10 / P50 / P90"
      ],
      "kind": "output",
      "stages": [
        "output"
      ]
    },
    {
      "id": "loss",
      "x": 524,
      "y": 440,
      "w": 176,
      "h": 56,
      "lines": [
        "联合损失（仅训练）",
        "分位数损失 + 风速误差"
      ],
      "kind": "aux",
      "stages": [
        "output"
      ]
    }
  ],
  "paths": [
    {
      "d": "M 108 32 V 19 H 612 V 32",
      "kind": "aux"
    },
    {
      "d": "M 524 60 H 442",
      "kind": "aux"
    },
    {
      "d": "M 108 88 V 100"
    },
    {
      "d": "M 354 88 V 100"
    },
    {
      "d": "M 108 156 V 168"
    },
    {
      "d": "M 354 156 V 168"
    },
    {
      "d": "M 108 224 V 236"
    },
    {
      "d": "M 354 224 V 236"
    },
    {
      "d": "M 108 292 V 304"
    },
    {
      "d": "M 354 292 V 304"
    },
    {
      "d": "M 196 329 H 266",
      "kind": "skip"
    },
    {
      "d": "M 108 360 V 400 H 154"
    },
    {
      "d": "M 354 360 V 372"
    },
    {
      "d": "M 298 428 V 440"
    },
    {
      "d": "M 442 468 H 524",
      "kind": "skip"
    },
    {
      "d": "M 612 88 V 440",
      "kind": "skip"
    }
  ],
  "labels": [
    {
      "x": 360,
      "y": 14,
      "text": "历史风速",
      "anchor": "middle"
    },
    {
      "x": 483,
      "y": 53,
      "text": "伪未来风速",
      "anchor": "middle"
    },
    {
      "x": 231,
      "y": 321,
      "text": "初始状态",
      "anchor": "middle"
    },
    {
      "x": 626,
      "y": 264,
      "text": "风速误差",
      "anchor": "start"
    }
  ]
};
