(() => {
  "use strict";

  function node(id, x, y, w, title, detail, kind, stages) {
    return { id, x, y, w, h: 54, lines: [title, detail], kind, stages };
  }

  window.reviewArchitecture = {
    name: "Frequency-Informed Learning",
    description: "历史风场经傅里叶掩码分成两个频带，分别进行时间注意力。压力和分频表征进入物理嵌入的 NS 算子，之后合并风场。训练时还根据真实目标确定损失权重。",
    source: "改绘自 Xu 等，ICLR 2026 图 1，参考 §3.1、§3.3–3.4。",
    height: 344,
    nodes: [
      node("wind", 16, 40, 116, "历史风场", "空间场序列", "input", ["filter"]),
      node("filter", 160, 40, 116, "傅里叶分频", "低、高频掩码", "process", ["filter"]),
      node("low-time", 316, 8, 138, "低频时间注意力", "较疏时间采样", "process", ["temporal"]),
      node("high-time", 316, 90, 138, "高频时间注意力", "较密时间采样", "process", ["temporal"]),
      node("pressure", 16, 156, 116, "历史压力场", "压力梯度输入", "input", ["ns"]),
      node("ns", 482, 49, 222, "NS Operator", "平流 · 黏性 · 压力 · 体力", "process", ["ns"]),
      node("combine", 482, 150, 222, "合并两条支路", "下一时刻风场", "output", ["forecast"]),
      node("target", 16, 258, 116, "真实目标场", "训练时提供", "input", ["loss"]),
      node("weights", 220, 234, 184, "损失权重确定", "训练真值输入 · 图 1", "aux", ["loss"]),
      node("loss", 482, 258, 222, "MSE + 梯度惩罚", "训练阶段", "aux", ["loss"]),
    ],
    paths: [
      { d: "M132 67 H160" },
      { d: "M276 67 H295 V35 H316" },
      { d: "M295 67 V117 H316" },
      { d: "M454 35 H467 V64 H482" },
      { d: "M454 117 H467 V88 H482" },
      { d: "M132 183 H474 V119 H497 V103", kind: "aux" },
      { d: "M552 103 V150" },
      { d: "M633 103 V150" },
      { d: "M593 204 V258", kind: "aux" },
      { d: "M132 275 H191 V261 H220", kind: "aux" },
      { d: "M404 261 H442 V276 H482", kind: "aux" },
      { d: "M132 299 H482", kind: "aux" },
    ],
    labels: [
      { x: 284, y: 24, text: "低频" },
      { x: 282, y: 139, text: "高频" },
      { x: 537, y: 129, text: "低频预测", anchor: "end" },
      { x: 647, y: 129, text: "高频预测", anchor: "start" },
    ],
  };
})();
