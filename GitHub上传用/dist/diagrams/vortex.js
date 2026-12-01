window.reviewArchitecture = {
  "name": "VORTEX",
  "description": "气象历史先经 3D 卷积嵌入，再通过两组带残差的 MG-CRM、后置 3D 卷积、DEM 和六小时预测头。由历史风速与气压计算的波动隶属度同时用于递归路由和训练损失加权。",
  "source": "改绘自 Aslam 等（2026）图 2，并补充论文 §2.1、§2.2 和 §2.4",
  "height": 434,
  "nodes": [
    {
      "id": "history",
      "x": 24,
      "y": 24,
      "w": 164,
      "h": 56,
      "lines": [
        "气象历史",
        "3×3 网格 · 24 小时"
      ],
      "kind": "input",
      "stages": [
        "embedding"
      ]
    },
    {
      "id": "proxy",
      "x": 24,
      "y": 108,
      "w": 164,
      "h": 56,
      "lines": [
        "物理波动代理",
        "气压梯度与实测变化"
      ],
      "kind": "aux",
      "stages": [
        "proxy"
      ]
    },
    {
      "id": "membership",
      "x": 24,
      "y": 192,
      "w": 164,
      "h": 56,
      "lines": [
        "模糊隶属度",
        "低 / 中 / 高波动权重"
      ],
      "kind": "aux",
      "stages": [
        "membership"
      ]
    },
    {
      "id": "embedding",
      "x": 278,
      "y": 24,
      "w": 184,
      "h": 56,
      "lines": [
        "3D 卷积嵌入",
        "提取局部时空特征"
      ],
      "kind": "process",
      "stages": [
        "embedding"
      ]
    },
    {
      "id": "mg-a",
      "x": 278,
      "y": 108,
      "w": 184,
      "h": 56,
      "lines": [
        "MG-CRM 第 1、2 层",
        "低 / 中 / 高三路递归"
      ],
      "kind": "process",
      "stages": [
        "recurrent"
      ]
    },
    {
      "id": "residual-a",
      "x": 518,
      "y": 108,
      "w": 178,
      "h": 56,
      "lines": [
        "第一组残差相加",
        "卷积嵌入 + 第 2 层输出"
      ],
      "kind": "process",
      "stages": [
        "residual"
      ]
    },
    {
      "id": "mg-b",
      "x": 278,
      "y": 192,
      "w": 184,
      "h": 56,
      "lines": [
        "MG-CRM 第 3、4 层",
        "低 / 中 / 高三路递归"
      ],
      "kind": "process",
      "stages": [
        "recurrent"
      ]
    },
    {
      "id": "residual-b",
      "x": 518,
      "y": 192,
      "w": 178,
      "h": 56,
      "lines": [
        "第二组残差相加",
        "第一组输出 + 第 4 层输出"
      ],
      "kind": "process",
      "stages": [
        "residual"
      ]
    },
    {
      "id": "rear-conv",
      "x": 518,
      "y": 276,
      "w": 178,
      "h": 56,
      "lines": [
        "后置 3D 卷积",
        "整理时空特征"
      ],
      "kind": "process",
      "stages": [
        "residual"
      ]
    },
    {
      "id": "dem",
      "x": 278,
      "y": 276,
      "w": 184,
      "h": 56,
      "lines": [
        "DEM 特征混合",
        "并行 LFT + Softmax 加权"
      ],
      "kind": "process",
      "stages": [
        "mixture"
      ]
    },
    {
      "id": "forecast",
      "x": 24,
      "y": 276,
      "w": 164,
      "h": 56,
      "lines": [
        "未来 6 小时风速",
        "展平 + 全连接"
      ],
      "kind": "output",
      "stages": [
        "prediction"
      ]
    },
    {
      "id": "vah",
      "x": 24,
      "y": 360,
      "w": 164,
      "h": 56,
      "lines": [
        "VAH 损失",
        "仅训练时比较预测与真值"
      ],
      "kind": "aux",
      "stages": [
        "prediction"
      ]
    }
  ],
  "paths": [
    {
      "d": "M188 52 H278"
    },
    {
      "d": "M106 80 V108",
      "kind": "aux"
    },
    {
      "d": "M106 164 V192",
      "kind": "aux"
    },
    {
      "d": "M370 80 V108"
    },
    {
      "d": "M188 220 H221 V136 H278",
      "kind": "aux"
    },
    {
      "d": "M221 220 H278",
      "kind": "aux"
    },
    {
      "d": "M462 136 H518"
    },
    {
      "d": "M462 52 H607 V108",
      "kind": "skip"
    },
    {
      "d": "M607 164 V178 H370 V192"
    },
    {
      "d": "M462 220 H518"
    },
    {
      "d": "M696 136 H710 V220 H696",
      "kind": "skip"
    },
    {
      "d": "M607 248 V276"
    },
    {
      "d": "M518 304 H462"
    },
    {
      "d": "M278 304 H188"
    },
    {
      "d": "M106 332 V360",
      "kind": "aux"
    },
    {
      "d": "M24 220 H9 V388 H24",
      "kind": "aux"
    }
  ]
};
