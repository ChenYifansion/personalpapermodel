(() => {
  "use strict";

  function node(id, x, y, w, title, detail, kind, stages) {
    return { id, x, y, w, h: 54, lines: [title, detail], kind, stages };
  }

  window.reviewArchitecture = {
    name: "Cross-Unet",
    description: "历史观测与已发布天气预报组成通道，经切片进入多尺度编码器和瓶颈。P-Corr 用较早窗口提供通道先验，解码器沿跳接从粗到细读取历史上下文，再加总各层的预测。",
    source: "改绘自 Zhang 等，Nature Communications 17, 7613（2026）图 9，参考式（3）–（21）。",
    height: 480,
    nodes: [
      node("input", 16, 8, 182, "输入通道", "历史观测 · 已发布预报", "input", ["patches"]),
      node("patch", 16, 90, 182, "切片与位置编码", "投影 + 固定和学习位置", "process", ["patches"]),
      node("enc1", 16, 174, 182, "MC Encoder 1", "序列与通道注意力", "process", ["encoder"]),
      node("enc2", 16, 258, 182, "MC Encoder 2 … l", "合并相邻片 · 多尺度", "process", ["encoder"]),
      node("bottleneck", 16, 342, 182, "MA Bottleneck", "深层历史上下文", "process", ["bottleneck"]),
      node("forecast", 518, 8, 186, "光伏功率预测", "各层投影后逐时刻相加", "output", ["forecast"]),
      node("prior", 270, 8, 158, "过去两个窗口", "历史观测与归档预报", "input", ["pcorr"]),
      node("pcorr", 270, 90, 158, "P-Corr", "Pearson → 通道矩阵", "aux", ["pcorr", "decoder"]),
      node("decoder-final", 518, 174, 186, "MC Decoder l+1", "细尺度编码作为 K / V", "process", ["decoder", "forecast"]),
      node("decoder-mid", 518, 258, 186, "MC Decoder 2 … l", "同尺度编码作为 K / V", "process", ["decoder", "forecast"]),
      node("decoder-first", 518, 342, 186, "MC Decoder 1", "瓶颈与时间嵌入供 K / V", "process", ["decoder", "forecast"]),
      node("decoder-time", 270, 414, 158, "时间嵌入", "首层查询 · 加入键值", "input", ["decoder"]),
    ],
    paths: [
      { d: "M107 62 V90" },
      { d: "M107 144 V174" },
      { d: "M107 228 V258" },
      { d: "M107 312 V342" },
      { d: "M198 369 H518" },
      { d: "M198 201 H518", kind: "skip" },
      { d: "M198 285 H518", kind: "skip" },
      { d: "M349 62 V90" },
      { d: "M428 117 H476 V381 H518", kind: "aux" },
      { d: "M476 213 H518", kind: "aux" },
      { d: "M476 297 H518", kind: "aux" },
      { d: "M428 441 H611 V396" },
      { d: "M611 342 V312" },
      { d: "M611 258 V228" },
      { d: "M611 174 V62" },
      { d: "M704 369 H714 V35 H704", kind: "aux" },
      { d: "M704 285 H714", kind: "aux", arrow: false },
    ],
    labels: [
      { x: 358, y: 192, text: "同尺度跳接" },
      { x: 359, y: 276, text: "同尺度跳接" },
      { x: 356, y: 359, text: "瓶颈输出" },
    ],
  };
})();
