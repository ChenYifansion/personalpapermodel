(() => {
  "use strict";

  const granularity = [2, 4];
  const regionSize = 4;
  const dimension = 2;
  const tokensPerRegion = regionSize / granularity[0];
  const channels = [
    { name: "通道 A", history: [0.1, 0.1, 0.2, 0.2, 0.0, 0.9, 0.2, 1.0], truth: [0.7, 0.6, 0.55, 0.5] },
    { name: "通道 B", history: [-0.2, 0.6, -0.5, 0.5, 0.3, 0.4, 0.4, 0.45], truth: [0.4, 0.35, 0.32, 0.3] },
  ];
  const segments = [
    { name: "短期", prompt: [0.15, 0.8], weights: [[0.8, 0.6], [0.9, 0.3]], bias: [0.1, 0.08] },
    { name: "长期", prompt: [0.55, -0.5], weights: [[1.0, -0.2], [0.85, -0.25]], bias: [0.15, 0.12] },
  ];

  const sum = values => values.reduce((total, value) => total + value, 0);
  const mean = values => sum(values) / values.length;
  const dot = (left, right) => sum(left.map((value, index) => value * right[index]));
  const vector = values => "[" + values.map(value => Number(value.toFixed(3))).join(", ") + "]";
  const split = (values, size) => Array.from(
    { length: values.length / size }, (_, index) => values.slice(index * size, (index + 1) * size),
  );

  function classify(region) {
    const differences = region.slice(1).map((value, index) => value - region[index]);
    const hidden = differences.flatMap(value => [Math.max(value, 0), Math.max(-value, 0)]);
    const contrast = sum(hidden) / differences.length - 0.24;
    return [contrast, -contrast];
  }

  function encode(history) {
    return split(history, regionSize).map(values => {
      const logits = classify(values);
      const size = granularity[logits[0] >= logits[1] ? 0 : 1];
      const patches = split(values, size);
      const embeddings = patches.map(patch => [mean(patch), patch.at(-1) - patch[0]]);
      const aligned = embeddings.flatMap(embedding => Array(tokensPerRegion / embeddings.length).fill(embedding));
      return { values, logits, size, patches, embeddings, aligned };
    });
  }

  function attend(tokens, prompt) {
    const memory = [prompt, ...tokens];
    return tokens.map(query => {
      const scores = memory.map(key => dot(query, key) / Math.sqrt(dimension));
      const peak = Math.max(...scores);
      const masses = scores.map(score => Math.exp(score - peak));
      const total = sum(masses);
      const weights = masses.map(mass => mass / total);
      const value = [0, 1].map(axis => sum(memory.map((token, index) => weights[index] * token[axis])));
      return { weights, value };
    });
  }

  function calculate() {
    const examples = channels.map(channel => {
      const regions = encode(channel.history);
      const tokens = regions.flatMap(region => region.aligned).map((token, index) => [
        token[0] + 0.04 * index,
        token[1] + 0.02 * (index % 2),
      ]);
      const outputs = segments.map(segment => {
        const attention = attend(tokens, segment.prompt);
        const feature = [0, 1].map(axis => mean(attention.map(row => row.value[axis])));
        const predictions = segment.weights.map((weights, index) => dot(weights, feature) + segment.bias[index]);
        return { attention, feature, predictions };
      });
      return { ...channel, regions, tokens, outputs };
    });
    const selectedSizes = examples.flatMap(channel => channel.regions.map(region => region.size));
    const fineShare = selectedSizes.filter(size => size === granularity[0]).length / selectedSizes.length;
    const desiredFineShare = 0.375;
    const budgetLoss = (desiredFineShare - fineShare) ** 2;
    const forecastLoss = sum(examples.flatMap(channel => channel.outputs.flatMap(output => output.predictions)
      .map((prediction, index) => (prediction - channel.truth[index]) ** 2)));
    const budgetWeight = 0.3;
    const table = (caption, columns, rows) => ({ caption, columns, rows });
    const metric = (label, value) => ({ label, value });
    const perRegion = callback => examples.flatMap(channel => channel.regions.flatMap((region, index) => callback(channel, region, index)));
    const regionLabel = (channel, index) => channel.name + " · 区域 " + (index + 1);

    return { steps: {
      granularity: {
        metrics: [metric("候选长度", "2、4"), metric("输入形状", "1 × 2 × 8")],
        table: table("同一合成样本的区域分类", ["通道与区域", "历史值", "细粒度分数", "粗粒度分数", "块长"],
          perRegion((channel, region, index) => [[regionLabel(channel, index), vector(region.values), ...region.logits, region.size]])),
      },
      embedding: {
        metrics: [metric("嵌入维度 d", dimension)],
        table: table("区内切块和各块的嵌入", ["通道与区域", "块号", "块内数据", "二维嵌入"],
          perRegion((channel, region, index) => region.patches.map((patch, j) => [
            regionLabel(channel, index), j + 1, vector(patch), vector(region.embeddings[j]),
          ]))),
      },
      alignment: {
        metrics: [metric("每区对齐长度 N", tokensPerRegion), metric("编码输入形状", "2 × 4 × 2")],
        table: table("复制对齐与位置编码", ["通道与区域", "复制对齐后", "加上位置编码后"],
          perRegion((channel, region, index) => [[regionLabel(channel, index),
            region.aligned.map(vector).join("  "),
            channel.tokens.slice(index * tokensPerRegion, (index + 1) * tokensPerRegion).map(vector).join("  "),
          ]])),
      },
      prompt: {
        metrics: [metric("每段查询数", 4), metric("每段键值数", 5)],
        table: table("每段提示对同一组历史块的作用", ["通道与分段", "提示向量", "首个查询给提示的权重", "首个编码向量"],
          examples.flatMap(channel => channel.outputs.map((output, index) => [
            channel.name + " · " + segments[index].name, vector(segments[index].prompt),
            output.attention[0].weights[0], vector(output.attention[0].value),
          ]))),
      },
      decode: {
        metrics: [metric("预测形状", "1 × 4 × 2")],
        table: table("分段预测按时间拼接", ["通道与分段", "预测步", "送入教学预测头的向量", "分段预测"],
          examples.flatMap(channel => channel.outputs.map((output, index) => [
            channel.name + " · " + segments[index].name, index === 0 ? "1–2" : "3–4",
            vector(output.feature), vector(output.predictions),
          ]))),
      },
      loss: {
        metrics: [metric("预测损失", forecastLoss), metric("预算损失", budgetLoss), metric("总损失", forecastLoss + budgetWeight * budgetLoss)],
        table: table("同一预测的训练损失演算", ["项目", "算例量", "结果"], [
          ["细粒度使用比例", "目标 " + desiredFineShare, fineShare],
          ["粗粒度使用比例", "目标 " + (1 - desiredFineShare), 1 - fineShare],
          ["联合训练目标", "λ = " + budgetWeight, forecastLoss + budgetWeight * budgetLoss],
        ]),
      },
    }};
  }

  window.reviewModel = {
    id: "timemosaic",
    title: "TimeMosaic",
    controls: [],
    calculate,
    steps: [
      {
        id: "granularity", title: "区域粒度选择",
        summary: "每个区域独立选择粒度，波动较强的区域在这个算例中会选较短的块。",
        reference: "论文 §3.1 · 式（1）–（2）",
        equations: [{
          label: "候选块长与区域分类",
          tex: "\\mathcal F=\\{f_1,\\dots,f_K\\},\\quad R=L/f_{\\max},\\quad g_r=G_\\theta(x_r),\\quad \\theta_r=\\arg\\max_k g_{r,k}",
          paperNote: "R 是历史序列切出的等长区域数，gᵣ 是各候选块长的分数。论文用跨通道和区域共享的两层 MLP，并在训练时用 Gumbel-Softmax 处理选择。",
          note: "算例以两通道各 8 个合成数值为输入，用固定两层网络权重演示确定性选块。",
        }],
      },
      {
        id: "embedding", title: "切块与线性嵌入",
        summary: "同一大小的块使用同一个线性层，不同块长映射到相同的二维空间。",
        reference: "论文 §3.1 · 式（3）",
        equations: [{
          label: "区内切块投影",
          tex: "z_r=\\mathrm{Linear}_{f_{\\theta_r}}(\\mathrm{Unfold}(x_r;f_{\\theta_r}))\\in\\mathbb R^{N_r\\times d},\\quad N_r=f_{\\max}/f_{\\theta_r}",
          paperNote: "区域采用 fθᵣ 作块长，每块经过对应的线性层。Nᵣ 随区域粒度改变，嵌入维度 d 在所有块之间相同。",
          note: "算例的线性层用块均值及末值减首值作为两个坐标。",
        }],
      },
      {
        id: "alignment", title: "复制对齐与位置编码",
        summary: "粗粒度块通过复制对齐到相同长度，再按区域顺序拼接。",
        reference: "论文 §3.1 · 式（4）–（5）",
        equations: [{
          label: "对齐及编码器输入",
          tex: "\\widetilde z_r=\\mathrm{RepeatPad}(z_r;N),\\quad N=f_{\\max}/f_{\\min},\\qquad Z=\\mathrm{PE}(\\mathrm{Concat}(\\widetilde z_1,\\ldots,\\widetilde z_R))",
          paperNote: "RepeatPad 用现有块的嵌入填齐区域长度，以保持时间对齐。PE 在拼接后的序列中补充位置线索。",
          note: "算例使用固定的二维位置偏置，并将每个通道作为单独的编码序列。",
        }],
      },
      {
        id: "prompt", title: "提示词与掩码注意力",
        summary: "不同预测段分别用自己的提示；同一组历史块作为两个分段的查询数据。",
        reference: "论文图 3(b) · §3.2 · 式（10）–（11）",
        equations: [{
          label: "提示拼接与查询、键、值",
          tex: "\\widetilde X_k=\\mathrm{Concat}(\\phi_k,X),\\quad Q_k=XW^Q,\\quad K_k=\\widetilde X_kW^K,\\quad V_k=\\widetilde X_kW^V",
          paperNote: "φₖ 为第 k 段学习的提示向量。查询只取历史数据令牌，提示只进入键和值，各段借此改变注意力权重。",
          note: "算例用单头缩放点积、单位投影和固定提示；表中展示每个分段的首个查询。",
        }],
      },
      {
        id: "decode", title: "分段解码与拼接",
        summary: "短期和长期分别给出两步预测，再按时间顺序拼成四步。",
        reference: "论文图 3(d) · §3.2 · 式（12）",
        equations: [{
          label: "分段预测头",
          tex: "\\widehat Y^{(k)}=f_k(H_k;\\theta_k)\\in\\mathbb R^{m_k\\times C}",
          paperNote: "Hₖ 是共享编码器在第 k 段提示下的输出。该段的预测头 fₖ 输出长度为 mₖ 的多通道预测。",
          note: "算例对各通道的编码令牌取均值，再用每段各自的固定线性头。",
        }],
      },
      {
        id: "loss", title: "预算约束与训练目标",
        summary: "训练时同时比较预测误差和粒度使用比例；粒度预算鼓励不同块长参与。",
        reference: "论文 §3.1 · 式（6）–（9）",
        equations: [{
          label: "预算损失与总损失",
          tex: "\\mathcal L_{\\mathrm{budget}}=\\sum_{k=1}^{K-1}(r_k-\\widehat r_k)^2,\\qquad \\mathcal L_{\\mathrm{total}}=\\mathcal L_{\\mathrm{forecast}}+\\lambda\\mathcal L_{\\mathrm{budget}}",
          paperNote: "rₖ 是期望粒度比例，r̂ₖ 是当前批次的实际比例。最后一种粒度由比例和为 1 得到，λ 控制预算项权重。",
        }, {
          label: "批内预测误差",
          tex: "\\mathcal L_{\\mathrm{forecast}}=\\frac{1}{B}\\sum_{i=1}^{B}\\left\\Vert\\widehat y^{(i)}-y^{(i)}\\right\\Vert_2^2",
          paperNote: "论文按样本的预测与真值计算平方误差，再对批内 B 个样本取平均。预算项和真值只用于训练目标。",
          note: "算例 B = 1，直接按式（9）计算该样本预测向量的平方误差之和。",
        }],
      },
    ],
  };
})();
