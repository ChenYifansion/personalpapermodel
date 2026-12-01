(() => {
  "use strict";

const times = ["t−2", "t−1", "t"];
const quantiles = [0.1, 0.5, 0.9];
const quantileLabels = ["P10", "P50", "P90"];
const historyFeatures = ["风速", "功率"];
const sigmoid = value => 1 / (1 + Math.exp(-value));
const round = value => Number(value.toFixed(3));

function dot(left, right) {
  return left.reduce((sum, value, index) => sum + value * right[index], 0);
}

function add(left, right) {
  return left.map((value, index) => value + right[index]);
}

function softmax(scores) {
  const highest = Math.max(...scores);
  const exponents = scores.map(score => Math.exp(score - highest));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  return exponents.map(value => value / total);
}

function lstmCell(x, { h, c }) {
  const retain = sigmoid(0.3 * x + 0.3 * h + 0.2);
  const write = sigmoid(0.5 * x + 0.2 * h + 0.1);
  const expose = sigmoid(0.6 * x + 0.1 * h);
  const nextC = retain * c + write * Math.tanh(0.8 * x + 0.2 * h - 0.2);
  return { c: nextC, h: expose * Math.tanh(nextC) };
}

function encodeSequence(sequence) {
  let state = { h: 0, c: 0 };
  return sequence.map(value => {
    state = lstmCell(value, state);
    return state;
  });
}

function gatedResidual(vector) {
  const mixed = vector.map(value => {
    const hidden = 0.6 * value - 0.12;
    const eta = 0.75 * (hidden >= 0 ? hidden : Math.expm1(hidden)) + 0.03;
    return value + sigmoid(0.8 * eta) * eta;
  });
  const mean = mixed.reduce((sum, value) => sum + value, 0) / mixed.length;
  const variance = mixed.reduce((sum, value) => sum + (value - mean) ** 2, 0) / mixed.length;
  return mixed.map(value => (value - mean) / Math.sqrt(variance + 0.0001));
}

function variableSelection([wind, other]) {
  const embedded = [
    [wind, 0.3 + 0.1 * wind, 0.9 - 0.7 * wind],
    [other, 0.3 + 0.5 * other, 0.6 - 0.7 * other],
  ];
  const transformed = embedded.map(gatedResidual);
  // This projection reads both embeddings before the GRN that produces logits.
  const logits = gatedResidual([0.28 * wind - 0.1 * other, 0.17 * wind + 0.15 * other]);
  const weights = softmax(logits);
  return { weights, tokens: transformed.map((vector, index) => vector.map(value => value * weights[index])) };
}

function residualAttention(tokens) {
  const scale = Math.sqrt(tokens[0].length);
  const weights = tokens.map(query => softmax(tokens.map(key => dot(query, key) / scale)));
  const output = tokens.map((token, query) =>
    token.map((original, coordinate) => original + tokens.reduce(
      (sum, value, key) => sum + weights[query][key] * value[coordinate], 0
    ))
  );
  return { weights, output };
}

function decouple(sequence) {
  // Here each projected Q/K/V and output matrix is an identity matrix.
  const feature = sequence.map(row => residualAttention(row.tokens));
  const temporal = feature[0].output.map((_, variable) =>
    residualAttention(feature.map(row => row.output[variable]))
  );
  const readout = sequence.map((_, time) => {
    const fused = add(temporal[0].output[time], temporal[1].output[time]);
    return dot(fused, [0.62, 0.30, -0.28]);
  });
  return { feature, temporal, readout };
}

function calculate({ wind = 6.4, temperature = 19 } = {}) {
  const windMps = [5.2, 5.8, wind];
  const historyPower = [0.18, 0.24, 0.33];
  const windInput = windMps.map(value => value / 10);
  const afnHistory = encodeSequence(windInput);
  const afnFuture = lstmCell(windInput.at(-1), afnHistory.at(-1));
  const futureWind = 4.35 + 16 * afnFuture.h;
  const history = windInput.map((value, index) => variableSelection([value, historyPower[index]]));
  const future = variableSelection([futureWind / 10, (temperature + 10) / 50]);
  const historicalDfta = decouple(history);
  const futureDfta = decouple([future]);
  const historicalStates = encodeSequence(historicalDfta.readout);
  const futureState = lstmCell(futureDfta.readout[0], historicalStates.at(-1));
  const keyStates = [...historicalStates, futureState].map(state => state.h);
  const maskWeights = softmax(keyStates.map(key => 4 * futureState.h * key));
  const context = dot(maskWeights, keyStates);
  const fused = futureState.h + context;
  const output = [0.33, 0.47, 0.63].map(bias => bias + 0.14 * fused);
  const truePower = 0.50;
  const trueWind = 7.0;
  const powerLosses = output.map((predicted, index) => {
    const residual = truePower - predicted;
    return Math.max(quantiles[index] * residual, (quantiles[index] - 1) * residual);
  });
  const primary = powerLosses.reduce((sum, loss) => sum + loss, 0);
  const auxiliary = ((trueWind - futureWind) / 10) ** 2;
  const total = primary + 0.6 * auxiliary;
  const feature = historicalDfta.feature.at(-1);
  const temporal = historicalDfta.temporal[0];
  const vectorText = vector => "[" + vector.map(round).join(", ") + "]";

  return {
    prediction: { label: "下一小时 P50", value: round(output[1] * 100), unit: "%" },
    steps: {
      input: {
        metrics: [{ label: "历史观测", value: "3 时刻 × 2 变量" }, { label: "已知未来气温", value: temperature, unit: "°C" }],
        table: {
          caption: "同一组演示输入",
          columns: ["时点", "观测风速（m/s）", "历史功率（%）", "已知气温（°C）"],
          rows: [...times.map((time, index) => [time, windMps[index], round(historyPower[index] * 100), "—"]), ["t+1", "待 AFN 计算", "—", temperature]],
        },
      },
      afn: {
        metrics: [{ label: "伪未来风速", value: round(futureWind), unit: "m/s" }, { label: "解码隐藏状态", value: round(afnFuture.h) }],
        table: {
          caption: "固定权重下的 AFN 编码与解码",
          columns: ["时点", "输入风速（m/s）", "记忆 c", "隐藏 h"],
          rows: [...times.map((time, i) => [time, windMps[i], round(afnHistory[i].c), round(afnHistory[i].h)]), ["t+1 解码", wind, round(afnFuture.c), round(afnFuture.h)]],
        },
        chart: { label: "AFN 输入历史和预测（m/s）", labels: [...times, "t+1"], series: [{ label: "风速", values: [...windMps, round(futureWind)] }] },
      },
      van: {
        metrics: [{ label: "最近时刻风速权重", value: round(history.at(-1).weights[0]) }, { label: "预测时刻气温权重", value: round(future.weights[1]) }],
        table: {
          caption: "同一时刻的两个变量权重之和为 1",
          columns: ["时点", "风速权重", "第二变量", "第二变量权重"],
          rows: [...times.map((time, i) => [time, round(history[i].weights[0]), "历史功率", round(history[i].weights[1])]), ["t+1", round(future.weights[0]), "已知气温", round(future.weights[1])]],
        },
      },
      feature: {
        metrics: [{ label: "当前注意力轴", value: "变量" }, { label: "示例权重矩阵", value: "2 × 2" }],
        table: {
          caption: "固定在历史时刻 t，比较风速和功率",
          columns: ["查询变量", "看风速", "看功率", "残差输出（3 维）"],
          rows: historyFeatures.map((name, i) => [name, ...feature.weights[i].map(round), vectorText(feature.output[i])]),
        },
        chart: { label: "同一时刻的特征注意力", labels: historyFeatures, series: feature.weights.map((weights, i) => ({ label: historyFeatures[i] + "查询", values: weights })) },
      },
      temporal: {
        metrics: [{ label: "当前注意力轴", value: "时间" }, { label: "历史权重矩阵", value: "3 × 3" }],
        table: {
          caption: "固定在风速这一变量轴，读取 3 个历史时刻",
          columns: ["查询时点", "看 t−2", "看 t−1", "看 t", "残差输出（3 维）"],
          rows: times.map((time, i) => [time, ...temporal.weights[i].map(round), vectorText(temporal.output[i])]),
        },
        chart: { label: "最近历史时刻如何读回风速", labels: times, series: [{ label: "t 查询", values: temporal.weights.at(-1) }] },
      },
      fusion: {
        metrics: [{ label: "解码隐藏状态", value: round(futureState.h) }, { label: "注意力上下文", value: round(context) }, { label: "残差融合结果", value: round(fused) }],
        table: {
          caption: "t+1 查询可读取的时点",
          columns: ["时点", "LSTM 隐藏 h", "t+1 的关注权重"],
          rows: [...times, "t+1"].map((time, i) => [time, round(keyStates[i]), round(maskWeights[i])]),
        },
      },
      output: {
        metrics: [{ label: "主任务分位数损失", value: round(primary) }, { label: "辅助风速损失", value: round(auxiliary) }, { label: "联合损失（λ=0.6）", value: round(total) }],
        table: {
          caption: "功率输出与单个分位数的损失",
          columns: ["分位数", "预测（%）", "示例真实功率（%）", "分位数损失"],
          rows: quantileLabels.map((label, i) => [label, round(output[i] * 100), truePower * 100, round(powerLosses[i])]),
        },
        chart: { label: "下一小时功率分位数（额定容量 %）", labels: quantileLabels, series: [{ label: "预测", values: output.map(value => round(value * 100)) }] },
      },
    },
  };
}

window.reviewModel = {
  id: "iftt",
  meeting: "组会1",
  title: "IFTT",
  paperTitle: "Interpretable feature-temporal transformer for short-term wind power forecasting with multivariate time series",
  reference: { label: "Applied Energy · 2024 · 124035", url: "https://doi.org/10.1016/j.apenergy.2024.124035" },
  subtitle: "短时风电功率预测。先选择变量，再分别沿变量轴和时间轴计算注意力。",
  scenario: "调节最近观测风速和已知的下一小时气温，追踪同一组输入怎样变成 P10、P50 和 P90。示例用 3 个历史时刻、固定教学权重和单头计算，论文实验使用过去 24 小时预测未来 1 小时。",
  controls: [
    { key: "wind", label: "最近观测风速", min: 3, max: 12, step: 0.1, value: 6.4, unit: "m/s" },
    { key: "temperature", label: "下一小时气温预报", min: 6, max: 34, step: 1, value: 19, unit: "°C" },
  ],
  steps: [
    {
      id: "input", title: "历史与未来输入", summary: "历史窗口进入编码器，可在预测时获得的外生变量进入解码器。", reference: "原文 §2.1.1、表 2",
      equations: [
        { label: "式（1）离散变量的嵌入维度", tex: String.raw`D_i^d=\min\big(\operatorname{round}(A n_i^B),\,\widetilde{D}_i^d\big)`, paperNote: "nᵢ 是第 i 个离散变量的取值数，A 和 B 是可调参数。经验公式将嵌入维度取整，再受预设上限约束。", note: "原文对连续变量使用线性映射，对离散变量查表嵌入，再投影到统一维度。这里仅展示连续量。" },
      ],
      explanation: ["论文历史侧包含功率、风速、温度、风向、气压和三个日历字段。例子只保留风速和功率。", "未来侧包含可用气象与日历信息，以及下一步生成的伪未来风速。这里用气温预报作为已知量。"],
    },
    {
      id: "afn", title: "AFN 伪未来风速", summary: "独立的轻量 LSTM 编码器和解码器从历史风速生成未来风速输入。", reference: "原文 §2.1.7、式（19）",
      equations: [
        { label: "式（19）辅助预测", tex: String.raw`\widehat{x}^{pf}_{t:t+\tau}=\operatorname{AFN}(x^{pf}_{t-\tau:t})`, paperNote: "下标标出输入的历史区间和输出的未来区间。AFN 用历史风速生成伪未来风速，作为 IFTT 解码器的一项输入。" },
        { label: "示例的前馈读出", tex: String.raw`\widehat{v}_{t+1}=4.35+16h_{\mathrm{dec}}`, paperNote: "原文由两层 LSTM 编解码，再通过前馈网络得到伪未来风速。式中的读出系数为本站算例设定。" },
      ],
      explanation: ["编码器顺序读入 3 次历史风速，最后的隐藏状态和记忆初始化风速解码器。例子把最近观测作为解码器种子。", "训练时可以用真实未来风速监督 AFN。推理时，主模型从此处收取预测风速。"],
    },
    {
      id: "van", title: "VAN 变量权重", summary: "每个变量各自通过门控残差网络。联合表示再生成各变量的选择权重。", reference: "原文 §2.1.2–2.1.3、式（2）–（7）",
      equations: [
        { label: "式（2）门控残差", tex: String.raw`\operatorname{GRN}(\xi)=\operatorname{Norm}\big(\xi+\operatorname{GLU}(\eta)\big)`, paperNote: "ξ 是输入，η 是经 ELU 和线性变换得到的中间表示。GLU 用 sigmoid 门筛选信息，门控结果与 ξ 相加后归一化。" },
        { label: "式（5）–（7）变量表示与加权", tex: String.raw`\widetilde{\phi}^{(i)}_k=\operatorname{GRN}_i(\phi^{(i)}_k),\quad W_k=\operatorname{Softmax}(\operatorname{GRN}(\Psi_k)),\quad \Phi_k=\sum_i W^{(i)}_k\widetilde{\phi}^{(i)}_k`, paperNote: "φ 的时间下标 k 和变量上标 i 对应第 k 步第 i 个变量，Ψₖ 汇集该步的全部变量嵌入。原式以 Softmax 得到的 Wₖ 对各变量表示加权求和。", note: "式（6）直接求和会丢失独立的变量轴。示例采用本地复现的连接约定，将求和移到 DFTA 之后。" },
      ],
      explanation: ["表中的权重决定每个变量 token 进入后续网络之前的缩放程度。历史侧比较风速与功率，未来侧比较伪未来风速与气温。"],
    },
    {
      id: "feature", title: "DFTA 变量注意力", summary: "固定一个时刻，每个变量在同一时刻的变量集合里查找有用信息。", reference: "原文 §2.1.4、式（11）–（13）",
      equations: [
        { label: "式（11）–（12）特征投影与注意力", tex: String.raw`Q_F(t)=X(t)W_F^Q(t),\quad K_F(t)=X(t)W_F^K(t),\quad V_F(t)=X(t)W_F^V(t)`, paperNote: "X(t) 包含时刻 t 的各个变量。三个线性投影分别生成查询 Q、键 K 和值 V，为同一时刻的变量注意力提供输入。" },
        { label: "式（12）–（13）归一化权重与残差", tex: String.raw`A_F(t)=\operatorname{softmax}\!\left(\frac{Q_F(t)K_F(t)^\top}{\sqrt{H}}\right),\quad Y_F(t)=X(t)+A_F(t)V_F(t)W_F^O`, paperNote: "H 是隐藏维度，A_F(t) 记录同一时刻各变量间的注意力权重。加权结果经输出投影后与 X(t) 相加。" },
      ],
      explanation: ["示例令投影矩阵为单位阵，保留缩放点积、逐行 softmax 和残差。表中的每一行是一个查询变量，它对两个变量的关注权重之和为 1。"],
    },
    {
      id: "temporal", title: "DFTA 时间注意力", summary: "固定对应的变量位置，让同一位置跨历史时刻交换信息。", reference: "原文 §2.1.4、式（14）–（16）",
      equations: [
        { label: "式（14）–（15）时间投影与权重", tex: String.raw`Q_T=Y_FW_T^Q,\quad K_T=Y_FW_T^K,\quad V_T=Y_FW_T^V,\qquad A_T(f)=\operatorname{softmax}\!\left(\frac{Q_T(f)K_T(f)^\top}{\sqrt{H}}\right)`, paperNote: "时间注意力以变量注意力的输出 Y_F 为输入。固定变量 f 时，A_T(f) 的行列都是时间位置。" },
        { label: "式（16）的残差解释", tex: String.raw`Y_T(f)=Y_F(f)+A_T(f)V_T(f)W_T^O`, paperNote: "A_T(f)V_T(f) 汇集变量 f 在不同时间位置的信息，W_T^O 将结果投影回残差分支所用的表示空间。", note: "原文式（16）右侧复用了输出符号 Y_T。这里以时间层的实际输入 Y_F 执行残差相加。" },
      ],
      explanation: ["表固定在风速对应的位置。它的输入已经包含上一步同一时刻的特征混合。DFTA 完成后，示例将两条变量表示求和再交给 LSTM。"],
    },
    {
      id: "fusion", title: "LSTM 与掩码融合", summary: "历史编码状态初始化未来解码器。未来查询读取允许访问的编码和解码状态。", reference: "原文图 1、§2.1.5–2.1.6、式（17）–（18）",
      equations: [
        { label: "式（17）–（18）多头融合", tex: String.raw`\operatorname{MultiHead}(Q,K,V)=\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_H)W^H`, paperNote: "H 在这里表示注意力头数，各头分别投影 Q、K 和 V。拼接各头的结果后，再由 W^H 线性组合。" },
        { label: "示例单头采用的掩码", tex: String.raw`a=\operatorname{softmax}\!\left(\frac{qK^\top}{\sqrt{d_k}}+M\right),\qquad M_j=0\ (j\le t+1),\quad M_j=-\infty\ (j>t+1)`, paperNote: "原文要求解码时只访问截至当前步的已知信息。示例用 0 保留允许位置，用 −∞ 令后续位置的权重为 0。" },
      ],
      explanation: ["这个单步例子里只提供历史位置和当前解码位置。示例用一个头演示融合，将注意力上下文与解码状态相加。图 1 的门控残差与 GRN 增强层没有展开。"],
    },
    {
      id: "output", title: "功率分位数", summary: "功率头预测三个分位数。训练时用分位数损失主任务和风速回归辅助任务共同监督。", reference: "原文 §2.2、式（20）–（23）、表 3",
      equations: [
        { label: "式（20）–（21）分位数损失", tex: String.raw`e=y-\widehat{y}_q,\quad L_q=\max(qe,(q-1)e),\quad L_{\mathrm{pri}}=\sum_t\sum_{q\in\{0.1,0.5,0.9\}}L_q`, paperNote: "e 是实测功率减去分位数预测的误差，低估与高估分别按 q 与 1−q 加权。论文累加所有预测时刻在 q = 0.1、0.5、0.9 下的损失。" },
        { label: "式（22）–（23）联合损失", tex: String.raw`L_{\mathrm{aux}}=\| v-\widehat v\|_2^2,\qquad L_{\mathrm{IFTT}}=L_{\mathrm{pri}}+\lambda L_{\mathrm{aux}}`, paperNote: "辅助任务计算真实与预测风速的平方误差。λ 控制辅助损失在联合训练目标中的权重。" },
      ],
      explanation: ["P50 是中位数预测，P10–P90 给出模型预测分布的中心区间。示例的损失用固定标签计算，风速标签取 7.0 m/s 并与预测同步缩放。"],
    },
  ],
  calculate,
};

})();
