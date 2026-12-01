(() => {
  "use strict";

  const node = (id, x, y, lines, kind, stages) => ({ id, x, y, w: 184, h: 56, lines, kind, stages });

  window.reviewArchitecture = {
    name: "SWTSD-MI-LSTM-BO",
    description: "固定窗口内先经 ICEEMDAN，首个高频 IMF 再用 VMD 分解。原始风速与保留及新增分量一起馈入 MI-LSTM，多路注意力后再汇总历史时间步。TPE 在训练阶段共同选择分解与预测超参数。",
    source: "改绘自 Yang 等（Applied Energy，2024，124057）图 3–5 和 §2.1–2.4。",
    height: 402,
    nodes: [
      node("window", 24, 24, ["历史滑窗", "固定长度 · 截止于 t"], "input", ["window"]),
      node("iceemdan", 268, 24, ["ICEEMDAN", "分离快慢变化"], "process", ["decomposition"]),
      node("vmd", 512, 24, ["VMD", "仅再分解首个 IMF"], "process", ["decomposition"]),
      node("raw", 24, 111, ["原始风速 xₜ", "直接进入预测层"], "input", ["gates"]),
      node("remaining", 268, 111, ["剩余原始分量", "绕过第二阶段"], "aux", ["decomposition"]),
      node("modes", 512, 111, ["VMD 模态", "拆分后的高频成分"], "aux", ["decomposition"]),
      node("gates", 24, 213, ["MI-LSTM 多路门控", "原始风速控制输入门"], "process", ["gates"]),
      node("channels", 268, 213, ["分量注意力", "加权并更新记忆"], "process", ["channels"]),
      node("temporal", 512, 213, ["时间注意力", "汇总历史隐藏状态"], "process", ["forecast"]),
      node("tpe", 24, 318, ["TPE 训练调参", "联合选择两组超参数"], "aux", ["tuning"]),
      node("forecast", 512, 318, ["全连接预测", "输出未来风速"], "output", ["forecast"]),
    ],
    paths: [
      { d: "M208 52 H268" }, { d: "M452 52 H512" },
      { d: "M116 80 V111" }, { d: "M360 80 V111" }, { d: "M604 80 V111" },
      { d: "M116 167 V213" },
      { d: "M360 167 V181 H150 V213" }, { d: "M604 167 V195 H184 V213" },
      { d: "M208 241 H268" }, { d: "M452 241 H512" }, { d: "M604 269 V318" },
      { d: "M24 346 H12 V11 H360 V24", kind: "skip" },
      { d: "M208 346 H360 V269", kind: "skip" },
    ],
    labels: [
      { x: 481, y: 43, text: "高频 IMF" },
      { x: 277, y: 337, text: "调参", kind: "edge" },
    ],
  };
})();
