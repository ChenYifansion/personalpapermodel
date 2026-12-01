window.reviewArchitecture = {
  "name": "t-PatchGNN",
  "description": "各变量按等时长切片，经 TTCN 编码后，Transformer 学习同一变量的时间关系。窗内特征和静态变量嵌入生成动态邻接矩阵，图神经网络据此聚合跨变量信息，最后结合未来时刻产生预测。",
  "source": "据 Zhang 等（ICML 2024）论文图 2 与 §4.1–4.3 重绘",
  "height": 472,
  "nodes": [
    {
      "id": "observations",
      "x": 30,
      "y": 24,
      "w": 180,
      "h": 58,
      "lines": [
        "不规则多变量观测",
        "各变量按自身时刻采样"
      ],
      "kind": "input",
      "stages": []
    },
    {
      "id": "windows",
      "x": 270,
      "y": 24,
      "w": 180,
      "h": 58,
      "lines": [
        "固定时间窗",
        "等时长，观测数可变"
      ],
      "kind": "process",
      "stages": [
        "0"
      ]
    },
    {
      "id": "ttcn",
      "x": 510,
      "y": 24,
      "w": 180,
      "h": 58,
      "lines": [
        "TTCN 编码",
        "连续时间嵌入与时间卷积"
      ],
      "kind": "process",
      "stages": [
        "1"
      ]
    },
    {
      "id": "transformer",
      "x": 30,
      "y": 177,
      "w": 180,
      "h": 58,
      "lines": [
        "Transformer",
        "同一变量的时间注意力"
      ],
      "kind": "process",
      "stages": [
        "2"
      ]
    },
    {
      "id": "static",
      "x": 30,
      "y": 266,
      "w": 180,
      "h": 58,
      "lines": [
        "静态变量嵌入",
        "训练学习，推理时固定"
      ],
      "kind": "aux",
      "stages": []
    },
    {
      "id": "graph",
      "x": 270,
      "y": 266,
      "w": 180,
      "h": 58,
      "lines": [
        "动态邻接矩阵",
        "每个时窗学习一张图"
      ],
      "kind": "aux",
      "stages": [
        "3"
      ]
    },
    {
      "id": "gnn",
      "x": 510,
      "y": 177,
      "w": 180,
      "h": 58,
      "lines": [
        "GNN 消息传递",
        "同一时窗的跨变量聚合"
      ],
      "kind": "process",
      "stages": [
        "4"
      ]
    },
    {
      "id": "query",
      "x": 30,
      "y": 392,
      "w": 180,
      "h": 58,
      "lines": [
        "未来查询时刻",
        "连续时间嵌入"
      ],
      "kind": "input",
      "stages": []
    },
    {
      "id": "decoder",
      "x": 270,
      "y": 392,
      "w": 180,
      "h": 58,
      "lines": [
        "未来查询解码",
        "展平投影与 MLP"
      ],
      "kind": "process",
      "stages": [
        "5"
      ]
    },
    {
      "id": "forecast",
      "x": 510,
      "y": 392,
      "w": 180,
      "h": 58,
      "lines": [
        "预测值",
        "对应变量与未来时刻"
      ],
      "kind": "output",
      "stages": []
    }
  ],
  "paths": [
    {
      "d": "M 15 146 H 705 V 338 H 15 Z",
      "kind": "skip",
      "arrow": false
    },
    {
      "d": "M 210 53 H 270"
    },
    {
      "d": "M 450 53 H 510"
    },
    {
      "d": "M 600 82 V 116 H 120 V 177"
    },
    {
      "d": "M 210 198 H 510"
    },
    {
      "d": "M 210 218 H 237 V 279 H 270",
      "kind": "aux"
    },
    {
      "d": "M 210 295 H 270",
      "kind": "aux"
    },
    {
      "d": "M 450 295 H 578 V 235",
      "kind": "aux"
    },
    {
      "d": "M 648 235 V 360 H 360 V 392"
    },
    {
      "d": "M 210 421 H 270",
      "kind": "aux"
    },
    {
      "d": "M 450 421 H 510"
    }
  ],
  "labels": [
    {
      "x": 369,
      "y": 110,
      "text": "补丁嵌入",
      "anchor": "middle"
    },
    {
      "x": 360,
      "y": 164,
      "text": "时序与变量关系建模块（可堆叠 K 次）",
      "anchor": "middle"
    },
    {
      "x": 360,
      "y": 191,
      "text": "同一时窗的特征",
      "anchor": "middle"
    },
    {
      "x": 512,
      "y": 288,
      "text": "邻接矩阵 Aₚ",
      "anchor": "middle"
    },
    {
      "x": 504,
      "y": 354,
      "text": "每个变量的补丁表示",
      "anchor": "middle"
    }
  ]
};
