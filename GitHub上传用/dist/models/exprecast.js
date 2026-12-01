(() => {
  "use strict";

  const sum = values => values.reduce((total, value) => total + value, 0);
  const mean = values => sum(values) / values.length;
  const result = (caption, columns, rows, label, value) => ({
    table: { caption, columns, rows }, metrics: [{ label, value }],
  });
  const frame = (height, width, value) => Array.from({ length: height }, (_, i) =>
    Array.from({ length: width }, (_, j) => value(i, j)),
  );
  const at = (grid, i, j) => grid[i][j];
  const point = (i, j) => "(" + (i + 1) + ", " + (j + 1) + ")";

  const radar = [0, 1].map(t => frame(4, 8, (i, j) =>
    4 + 2 * t + ((i + 2 * j) % 4) + (j >= 4 ? 4 + t : 0),
  ));

  function windowAttention(tokens) {
    const queries = tokens.map(value => value / 8);
    return queries.map(query => {
      const scores = queries.map(key => query * key);
      const largest = Math.max(...scores);
      const weights = scores.map(score => Math.exp(score - largest));
      return sum(weights.map((weight, i) => weight * tokens[i])) / sum(weights);
    });
  }

  const steps = [
    {
      id: "patches",
      title: "三维雷达切块",
      summary: "把历史雷达体切成不重叠补丁，得到可供编码器处理的时空网格。",
      reference: "§3.1 · 图 1 · 附录 C.1",
      equations: [{
        label: "原文补丁设置 · 附录 C.1",
        tex: String.raw`(M_t,M_h,M_w)=(2,4,4)`,
        paperNote: "Mₜ、Mₕ、M𝓌 是时间、高度和宽度方向的补丁尺寸，原文沿三轴切出等形的不重叠雷达块。",
        note: "固定教学算例输入为 2 帧 × 4 × 8 格。使用 1×2×2 的小补丁，并以补丁内均值表示一个嵌入通道。回波强度为合成数值，单位任意。",
      }],
    },
    {
      id: "encoder",
      title: "3D Swin 编码与瓶颈",
      summary: "窗口内先融合局部信息，Patch Merging 再降低空间分辨率。瓶颈继续处理压缩后的特征。",
      reference: "§3.1 · 图 1 · 附录 C.1",
      equations: [{
        label: "窗口内点积注意力 · §3.1 记号示意",
        tex: String.raw`\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\left(QK^\top/\sqrt{d}\right)V`,
        paperNote: "论文的 3D Swin 在时空窗口内建模局部相关，交替移动窗口以交换跨窗信息。编码器跨尺度执行 Patch Merging，瓶颈含两个 3D Swin 块。",
        note: "小算例以四个相邻补丁计算一头注意力，用均值替代训练得到的 Patch Merging 投影。瓶颈仅演示压缩网格一次注意力，省略移窗和多层堆叠。",
      }],
    },
    {
      id: "cdu",
      title: "CDU 双分支上采样",
      summary: "三线性插值提供连续的低频背景，3D Pixel Shuffle 以通道重排补充局部细节。",
      reference: "§3.2 · 图 1 · 式 (1)–(3)",
      equations: [
        {
          label: "两路上采样 · 式 (1)、(2)",
          tex: String.raw`\begin{aligned}z_{\mathrm{ti}}&=\operatorname{Conv3D}(\operatorname{TI}(\sigma(z'_{\mathrm{ti}})))\\z_{\mathrm{ps}}&=\operatorname{Conv3D}(\operatorname{PS}(\sigma(z'_{\mathrm{ps}})))\end{aligned}`,
          paperNote: "两路的 z′ 皆由输入卷积得到。σ 为 PReLU，TI 为三线性插值，PS 将扩展后的通道搬到不同的高分辨率时空位置。",
        },
        {
          label: "拼接后卷积融合 · 式 (3)",
          tex: String.raw`z_{\mathrm{out}}=\operatorname{Conv3D}(z_{\mathrm{ti}}\oplus z_{\mathrm{ps}})`,
          paperNote: "⊕ 是沿通道的拼接。末端 3D 卷积联合两路信息，以恢复局地降水细节并缓解棋盘伪影。",
          note: "算例采用时间倍率 1、空间倍率 2。粗图仅一行，三线性插值退化成宽轴线性插值。Pixel Shuffle 把固定通道系数生成的四项排入 2×2 子块，最后以固定 1×1×1 权重合并两路。",
        },
      ],
    },
    {
      id: "decode",
      title: "跳连与 Patch Expanding",
      summary: "配对编码特征补回细节，再经解码器和 Patch Expanding 恢复雷达网格。",
      reference: "§3.1 · 图 1 · 附录 C.1",
      equations: [{
        label: "1 小时模型的跳连加法 · 附录 C.1 记号示意",
        tex: String.raw`z_{\mathrm{skip}}=z_{\mathrm{dec}}+z_{\mathrm{enc}}`,
        paperNote: "编码端向解码端传递同尺度时空特征。原文的 1 小时模型用逐元素加法，6 小时模型改用通道拼接。末端 Patch Expanding 用 3D 转置卷积恢复分辨率。",
        note: "算例展示固定投影后的跳连相加，以及空间轴核与步幅均为 2 的小型转置卷积。解码端 Swin 在真实网络中重复运行，示例只展开重建路径。",
      }],
    },
    {
      id: "forecast",
      title: "TE 调整预测时长",
      summary: "Temporal Extractor 将解码器提供的时间特征投影到目标帧数。",
      reference: "§3.3 · 式 (4) · 附录 C.1",
      equations: [{
        label: "解码时间轴映射 · 式 (4)",
        tex: String.raw`Y=\operatorname{Conv3D}^{(T)}(Z_{\mathrm{decoder}})\in\mathbb R^{B\times T^*\times H\times W\times C}`,
        paperNote: "TE 把原时间轴当作通道，由 3D 卷积将 T 个解码特征映射到 T* 个目标帧。附录中的 1 小时模型为 8→6 帧，6 小时模型为 60→36 帧。",
        note: "算例使用空间核 1×1、固定时间权重 0.2 和 0.8，将 2 帧映射成 1 帧。原文的 TE 空间核为 3×3，可以利用邻近格点。",
      }],
    },
  ];

  function calculate() {
    const patches = radar.map(grid => frame(2, 4, (i, j) => mean([
      grid[2 * i][2 * j], grid[2 * i][2 * j + 1],
      grid[2 * i + 1][2 * j], grid[2 * i + 1][2 * j + 1],
    ])));
    const merged = patches.map(grid => [0, 1].map(j => mean(windowAttention([
      at(grid, 0, 2 * j), at(grid, 0, 2 * j + 1),
      at(grid, 1, 2 * j), at(grid, 1, 2 * j + 1),
    ]))));
    const bottleneck = merged.map(windowAttention);
    const interpolate = (line, j) => line[0] * (1 - j / 3) + line[1] * j / 3;
    const shuffle = [0.90, 1.05, 0.95, 1.10];
    const ti = bottleneck.map(line => frame(2, 4, (_, j) => interpolate(line, j)));
    const ps = bottleneck.map(line => frame(2, 4, (i, j) =>
      line[Math.floor(j / 2)] * shuffle[2 * i + j % 2],
    ));
    const cdu = ti.map((grid, t) => frame(2, 4, (i, j) =>
      0.55 * at(grid, i, j) + 0.45 * at(ps[t], i, j),
    ));
    const skip = patches.map(grid => frame(2, 4, (i, j) => 0.2 * at(grid, i, j)));
    const decoder = cdu.map((grid, t) => frame(4, 8, (i, j) => {
      const y = Math.floor(i / 2);
      const x = Math.floor(j / 2);
      return at(grid, y, x) + at(skip[t], y, x);
    }));
    const prediction = frame(4, 8, (i, j) => 0.2 * at(decoder[0], i, j) + 0.8 * at(decoder[1], i, j));

    return { steps: {
      patches: result("两帧中各抽查两个补丁", ["补丁", "输入回波", "嵌入均值"], [0, 1].flatMap(t =>
        [0, 2].map(j => ["帧 " + (t + 1) + " · " + point(0, j), [
          radar[t][0][2 * j], radar[t][0][2 * j + 1],
          radar[t][1][2 * j], radar[t][1][2 * j + 1],
        ].join(" / "), patches[t][0][j]]),
      ), "补丁网格 T×H×W", "2×2×4"),
      encoder: result("合并前每帧有 2×4 个补丁，合并后保留左右两个位置", ["帧 · 空间位置", "合并后特征", "瓶颈输出"], merged.flatMap((line, t) =>
        line.map((value, j) => ["帧 " + (t + 1) + " · " + (j === 0 ? "左" : "右"), value, bottleneck[t][j]]),
      ), "瓶颈网格 T×H×W", "2×1×2"),
      cdu: result("抽查第 2 帧的高分辨率特征", ["格点 (H, W)", "插值分支", "重排分支", "融合后"], [0, 1].flatMap(i =>
        [0, 1, 2, 3].map(j => [point(i, j), ti[1][i][j], ps[1][i][j], cdu[1][i][j]]),
      ), "CDU 后网格 T×H×W", "2×2×4"),
      decode: result("抽查第 2 帧的跳连和展开结果", ["补丁 (H, W)", "CDU", "跳连贡献", "展开后左上格"], [0, 1, 2, 3].map(j =>
        [point(0, j), cdu[1][0][j], skip[1][0][j], decoder[1][0][2 * j]],
      ), "解码体 T×H×W", "2×4×8"),
      forecast: result("同一网格位置在两个解码帧上的融合", ["雷达格点 (H, W)", "解码帧 1", "解码帧 2", "预测帧"], [0, 2, 4, 6].map(j =>
        [point(0, j), decoder[0][0][j], decoder[1][0][j], prediction[0][j]],
      ), "预测 T*×H×W", "1×4×8"),
    } };
  }

  window.reviewModel = { id: "exprecast", name: "exPreCast", controls: [], steps, calculate };
})();
