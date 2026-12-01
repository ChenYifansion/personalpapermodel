(() => {
  "use strict";

  const node = (id, x, y, lines, kind, stages) => ({ id, x, y, w: 145, h: 55, lines, kind, stages });

  window.reviewArchitecture = {
    name: "exPreCast",
    description: "雷达补丁经 3D Swin 编码和瓶颈后进入 CDU 双路上采样。解码器结合跳连恢复空间网格，TE 映射到目标预测帧。",
    source: "改绘自 Song 等（ICLR 2026）图 1、§3.1–3.3 和附录 C.1。",
    height: 337,
    nodes: [
      node("radar", 24, 22, ["历史雷达回波", "多帧时空体"], "input", ["patches"]),
      node("patches", 200, 22, ["3D Patch Partition", "非重叠时空补丁"], "process", ["patches"]),
      node("encoder", 376, 22, ["3D Swin 编码器", "下采样 · Patch Merging"], "process", ["encoder"]),
      node("bottleneck", 552, 22, ["瓶颈 Transformer", "两层 3D Swin"], "process", ["encoder"]),
      node("ti", 552, 116, ["三线性插值", "CDU 连续背景分支"], "process", ["cdu"]),
      node("ps", 552, 190, ["3D Pixel Shuffle", "CDU 细节分支"], "process", ["cdu"]),
      node("fuse", 376, 153, ["CDU 卷积融合", "拼接双路特征"], "process", ["cdu"]),
      node("decoder", 200, 153, ["3D Swin 解码器", "多尺度恢复 · 跳连"], "process", ["decode"]),
      node("expanding", 24, 153, ["Patch Expanding", "3D 转置卷积"], "process", ["decode"]),
      node("te", 24, 257, ["TE 时间提取器", "时间通道数 T → T*"], "process", ["forecast"]),
      node("forecast", 200, 257, ["未来雷达回波", "目标预报帧"], "output", ["forecast"]),
    ],
    paths: [
      { d: "M169 49.5 H200" }, { d: "M345 49.5 H376" }, { d: "M521 49.5 H552" },
      { d: "M624.5 77 V116" }, { d: "M647 77 V94 H705 V217.5 H697" },
      { d: "M552 143.5 H536 V173 H521" }, { d: "M552 217.5 H536 V188 H521" },
      { d: "M376 180.5 H345" }, { d: "M200 180.5 H169" },
      { d: "M448.5 77 V100 H272.5 V153", kind: "skip" },
      { d: "M96.5 208 V257" }, { d: "M169 284.5 H200" },
    ],
    labels: [{ x: 341, y: 95, text: "编码端时空特征" }, { x: 625, y: 272, text: "双路 CDU" }],
  };
})();
