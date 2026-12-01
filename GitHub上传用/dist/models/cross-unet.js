(() => {
  "use strict";

  const historyPower = [0.18, 0.31, 0.51, 0.62, 0.55, 0.44, 0.36, 0.25];
  const historyCloud = [0.77, 0.68, 0.32, 0.19, 0.22, 0.47, 0.54, 0.67];
  const futureIrradiance = [0.24, 0.41, 0.58, 0.66, 0.63, 0.54, 0.45, 0.35];
  const priorPower = [0.10, 0.20, 0.38, 0.48, 0.52, 0.40, 0.31, 0.17];
  const priorCloud = [0.82, 0.75, 0.49, 0.31, 0.27, 0.42, 0.55, 0.72];
  const archivedForecast = [0.23, 0.36, 0.48, 0.61, 0.56, 0.49, 0.39, 0.29];
  const channels = ["历史功率", "历史云量", "未来辐照预报"];
  const input = [historyPower, historyCloud, futureIrradiance];
  const patchSize = 2;
  const stride = 2;
  const dimensions = 4;
  const count = Math.floor((historyPower.length - patchSize) / stride) + 1;
  const round = value => Number(value.toFixed(4));
  const sum = values => values.reduce((total, value) => total + value, 0);
  const mean = values => sum(values) / values.length;
  const sigmoid = value => 1 / (1 + Math.exp(-value));
  const add = (a, b) => a.map((value, index) => value + b[index]);
  const multiply = (a, factor) => a.map(value => value * factor);
  const dot = (a, b) => sum(a.map((value, index) => value * b[index]));
  const describe = vector => "[" + vector.map(round).join(", ") + "]";

  function softmax(values) {
    const peak = Math.max(...values);
    const shifted = values.map(value => Math.exp(value - peak));
    const total = sum(shifted);
    return shifted.map(value => value / total);
  }

  function weightedVector(vectors, weights) {
    return vectors[0].map((_, index) => sum(vectors.map((vector, row) => vector[index] * weights[row])));
  }

  function attention(queries, memory) {
    return queries.map(query => weightedVector(memory, softmax(
      memory.map(key => dot(query, key) / Math.sqrt(query.length))
    )));
  }

  function normalize(vector) {
    const average = mean(vector);
    const scale = Math.sqrt(mean(vector.map(value => (value - average) ** 2)) + 0.00001);
    return vector.map(value => (value - average) / scale);
  }

  function residual(source, attended) {
    const first = normalize(add(source, attended));
    return normalize(add(first, multiply(first, 0.2)));
  }

  function patchInput() {
    return input.map((values, channel) => Array.from({ length: count }, (_, index) => {
      const [a, b] = values.slice(index * stride, index * stride + patchSize);
      const projected = [a, b, (a + b) / 2, b - a];
      const position = [Math.sin(index), Math.cos(index), Math.sin(index / 100), Math.cos(index / 100)];
      const learned = [0.02 * channel, 0.03 * index, 0, 0.01 * channel];
      return add(add(projected, position), learned);
    }));
  }

  function encoder(tensor) {
    const flatten = tensor.map(channel => channel.flat());
    const channelAttention = attention(flatten, flatten);
    return tensor.map((channel, c) => attention(channel, channel).map((vector, j) => {
      const channelVector = channelAttention[c].slice(j * dimensions, (j + 1) * dimensions);
      return residual(channel[j], add(vector, channelVector));
    }));
  }

  function merge(tensor) {
    return tensor.map(channel => Array.from({ length: channel.length / 2 }, (_, index) =>
      multiply(add(channel[2 * index], channel[2 * index + 1]), 0.5)
    ));
  }

  function pearson(a, b) {
    const meanA = mean(a);
    const meanB = mean(b);
    const x = a.map(value => value - meanA);
    const y = b.map(value => value - meanB);
    return dot(x, y) / Math.sqrt(dot(x, x) * dot(y, y));
  }

  function channelPrior() {
    const proxy = [priorPower, priorCloud, archivedForecast];
    const coefficients = proxy.map(values => pearson(values, historyPower));
    const projected = coefficients.map(value => 2 * sigmoid(value) - 1);
    const beforeMask = projected.map(row => projected.map(column => 2 * sigmoid(2 * column + 0.15 * row) - 1));
    const weights = beforeMask.map(row => softmax(row.map(score => Math.max(0, score))));
    return { coefficients, beforeMask, weights };
  }

  function decoder(query, memory, weights) {
    const afterSelf = query.map((channel, c) => attention(channel, channel).map((vector, i) => {
      const weightedChannels = weightedVector(query.map(values => values[i]), weights[c]);
      return residual(channel[i], add(weightedChannels, vector));
    }));
    return afterSelf.map((channel, c) => attention(channel, memory[c]).map(
      (vector, index) => residual(channel[index], vector)
    ));
  }

  function rowResult(caption, columns, rows, metrics = []) {
    return { table: { caption, columns, rows }, metrics };
  }

  function calculate() {
    const patches = patchInput();
    const layer1 = encoder(patches);
    const layer2 = encoder(merge(layer1));
    const bottleneck = layer2.map(channel => attention(channel, channel).map(
      (vector, index) => residual(channel[index], vector)
    ));
    const prior = channelPrior();
    const embedding = channels.map((_, channel) => [0, 1].map(index => [
      0.1 + 0.13 * index, 0.16 + 0.04 * channel, -0.08 + 0.03 * index, 0.02 * channel,
    ]));
    const initialMemory = bottleneck.map((channel, c) => channel.map((token, i) => add(token, embedding[c][i])));
    const decoded1 = decoder(embedding, initialMemory, prior.weights);
    const decoded2 = decoder(decoded1, layer2, prior.weights);
    const decoded3 = decoder(decoded2, layer1, prior.weights);
    const predictions = [decoded1, decoded2, decoded3].map((stage, index) => stage[0].map(
      token => 0.15 + index * 0.02 + 0.055 * token[0] + 0.035 * token[1]
    ));
    const predicted = [0, 1].map(i => sum(predictions.map(stage => stage[i])));

    return {
      steps: {
        patches: rowResult("历史功率通道的切片及位置嵌入",
          ["时间片", "原值（归一化）", "投影与位置编码后"],
          patches[0].map((patch, i) => [
            "片 " + (i + 1), describe(historyPower.slice(i * stride, i * stride + patchSize)), describe(patch),
          ]),
          [{ label: "通道 × 片段 × 嵌入维", value: "3 × 4 × 4" }]),
        encoder: rowResult("两级 MC Encoder 的尺度变化",
          ["尺度", "片段数", "历史功率首片表示"],
          [
            ["输入嵌入", count, describe(patches[0][0])],
            ["MC Encoder 1", layer1[0].length, describe(layer1[0][0])],
            ["合并后 MC Encoder 2", layer2[0].length, describe(layer2[0][0])],
          ], [{ label: "每个片的特征数", value: dimensions }]),
        bottleneck: rowResult("最深层历史功率嵌入经过 MA Bottleneck",
          ["粗尺度片段", "编码器输出", "瓶颈输出"],
          bottleneck[0].map((token, i) => ["片 " + (i + 1), describe(layer2[0][i]), describe(token)]),
          [{ label: "瓶颈输出形状", value: "3 × 2 × 4" }]),
        pcorr: rowResult("向过去平移一个窗口得到的通道先验",
          ["模型通道", "与已知功率的代理 r", "投影分数（功率行）", "归一化权重"],
          channels.map((label, i) => [label, round(prior.coefficients[i]), round(prior.beforeMask[0][i]), round(prior.weights[0][i])]),
          [{ label: "相关矩阵", value: "4 × 4 → 3 × 3" }]),
        decoder: rowResult("由深到浅读取编码上下文",
          ["解码层", "查询来源", "K / V 来源", "功率通道首片表示"],
          [
            ["MC Decoder 1", "时间嵌入", "瓶颈输出 + 时间嵌入", describe(decoded1[0][0])],
            ["MC Decoder 2", "上一解码层", "MC Encoder 2", describe(decoded2[0][0])],
            ["MC Decoder 3", "上一解码层", "MC Encoder 1", describe(decoded3[0][0])],
          ],
          [{ label: "每层通道注意力", value: "复用同一 P-Corr 权重矩阵" }]),
        forecast: rowResult("各解码层投影后逐预测时刻汇总",
          ["预测时刻", "解码层 1", "解码层 2", "解码层 3", "功率预测"],
          predicted.map((value, i) => ["t+" + (i + 1), ...predictions.map(stage => round(stage[i])), round(value)]),
          [{ label: "预测量", value: "归一化光伏功率" }]),
      },
    };
  }

  window.reviewModel = {
    controls: [],
    steps: [
      {
        id: "patches",
        title: "多通道切片与位置编码",
        summary: "叠放历史光伏功率、历史天气和预测时已发布的未来天气，在时间轴上切片并添加位置编码。",
        reference: "Zhang 等（Nature Communications 2026）图 9a、式（3）–（5）",
        equations: [
          {
            label: "式（3） · 片段数",
            tex: "N=\\left\\lfloor\\frac{L-p}{s}\\right\\rfloor+1",
            paperNote: "L 是每条输入序列的长度，p 是时间片长度，s 是滑动步长。各通道沿时间轴使用同一套切片。",
          },
          {
            label: "式（4）–（5） · 输入表示",
            tex: "\\widetilde X=X^{\\mathrm{patch}}+\\mathrm{PE}+E^{\\mathrm{patch}},\\quad\\mathrm{PE}(i,2k)=\\sin\\!\\left(\\frac{i}{10000^{2k/d_{\\rm model}}}\\right)",
            paperNote: "i 是片段索引，正弦和余弦位置编码与可学习位置编码一起加入片段表示。",
            note: "下表和后续步骤使用 3 通道、8 个时间点的合成数据。所有投影权重与可学习位置参数都用固定教学系数代替。",
          },
        ],
      },
      {
        id: "encoder",
        title: "多尺度 MC Encoder",
        summary: "编码器同时做序列注意力和通道注意力。合并相邻片段后，下一层可读取更长的历史跨度。",
        reference: "图 9a–b、式（6）、式（14）–（18）",
        equations: [
          {
            label: "式（15） · 单个注意力头",
            tex: "\\operatorname{head}_j=\\operatorname{Softmax}\\!\\left(\\frac{Q_jK_j^\\top}{\\sqrt{d_h}}\\right)V_j",
            paperNote: "序列注意力在各片段间比较，通道注意力先展平每条通道的片段和特征再比较。两路输出相加并经过残差、归一化与前馈层。",
          },
          {
            label: "式（17） · 合并后的双路注意力（简写）",
            tex: "W_i=\\operatorname{FFC}(\\operatorname{Merge}(EZ^{i-1})),\\qquad Z_i^{\\rm in}=Z_c(W_i)+Z_s(W_i)",
            paperNote: "从第二层起，相邻片段先拼接，再由 FFC 投影回原嵌入维。序列变短，单个片段覆盖的历史跨度变长。",
            note: "算例采用两个尺度和单头注意力。合并后的投影对两片取同维平均，前馈层用固定线性映射。",
          },
        ],
      },
      {
        id: "bottleneck",
        title: "MA Bottleneck",
        summary: "最深层编码表示经额外的自注意力和前馈变换，形成第一层解码器使用的历史上下文。",
        reference: "图 9a、式（7）、式（19）",
        equations: [{
          label: "式（19） · 瓶颈自注意力（分步写法）",
          tex: "R=\\operatorname{LN}(\\operatorname{MHA}(EZ^lW)+EZ^l),\\qquad MZ=\\operatorname{LN}(\\operatorname{FFC}(R)+R)",
          paperNote: "EZ^l 是第 l 层编码器输出。瓶颈保持最深尺度的张量形状，同时更新粗尺度的特征表示。",
          note: "算例设置 W 为单位映射，用一头序列注意力和固定前馈系数展示两次残差与归一化。",
        }],
      },
      {
        id: "pcorr",
        title: "P-Corr 通道先验",
        summary: "利用较早一个窗口的历史输入与已知功率，估计对解码有用的通道相关关系。",
        reference: "图 9e、式（10）–（13）",
        equations: [
          {
            label: "式（10） · Pearson 相关",
            tex: "r_{ij}=\\frac{\\operatorname{cov}(X_m^i,X_m^j)}{\\sigma_{X_m^i}\\sigma_{X_m^j}}",
            paperNote: "X_m 由历史及上一历史窗口的已知观测或已归档预测拼接。相关矩阵最后一列给出各输入通道与对应已知光伏功率的相关。",
          },
          {
            label: "式（11）–（13） · 通道权重",
            tex: "M_{\\mathrm{pre}}'=f_{\\mathrm{proj},2}(f_{\\mathrm{proj},1}(r_{1:C,C+1})),\\qquad M_c=\\operatorname{Softmax}(M')",
            paperNote: "两级非线性映射将相关列变成 C×C 矩阵，负分先置零再归一化，供各层解码器调节通道重要性。",
            note: "算例以固定 sigmoid 投影示意两级变换，展示历史功率这一行。相关系数采用已知功率与过去时段的归档天气预报计算。",
          },
        ],
      },
      {
        id: "decoder",
        title: "相关引导的逐层解码",
        summary: "P-Corr 权重调整通道自注意力。交叉注意力先读取瓶颈，然后按对应尺度读取编码层。",
        reference: "图 9a、9c–d、式（8）、式（20）–（21）",
        equations: [
          {
            label: "式（20） · 解码器自注意力首层",
            tex: "DZ_1^{\\rm in}=M_c DE^{\\rm patch}+Z_s(DE^{\\rm patch})",
            paperNote: "第一项按通道矩阵混合可学习时间嵌入，第二项保留沿片段的序列注意力。后续层将前一解码层输出作为输入。",
          },
          {
            label: "式（21） · 交叉注意力的上下文",
            tex: "K,V\\ \\leftarrow\\ \\begin{cases} MZ+DE^{\\rm patch}, & i=1 \\\\ EZ^{l-i+2}, & i\\geq 2 \\end{cases}",
            paperNote: "首层用瓶颈加时间嵌入提供键和值，之后的层用同尺度编码器输出。查询由当前解码层的自注意力输出产生。",
            note: "算例保留首层和两级跳接，使用单头、固定投影与两片查询，体现键值可来自不同长度的历史尺度。",
          },
        ],
      },
      {
        id: "forecast",
        title: "多层投影和功率预测",
        summary: "把各级解码表示投影到相同的预测长度，在每个未来时刻求和。",
        reference: "图 9a、式（8）–（9）",
        equations: [{
          label: "式（9） · 汇总解码输出",
          tex: "\\widehat Y_{[t+1,t+t_p]}=\\sum_{i=1}^{l+1}DZ^i",
          paperNote: "DZ^i 已沿时间维投影到预测长度 t_p。各层预测加和后得到最终光伏功率序列。",
          note: "算例仅展示功率通道，用固定线性读出生成两个预测时刻，表中数值均为无量纲的归一化教学值。",
        }],
      },
    ],
    calculate,
  };
})();
