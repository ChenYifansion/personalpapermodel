(() => {
  "use strict";

  const observations = [[0.3, 1.2], [1.2, 1.05], [3.5, 1.7], [5.4, 2.8], [7.4, 2.6]];
  const offsets = [-0.15, 0.25, -0.35];
  const logScales = [Math.log(2.65), Math.log(2.15), Math.log(2.9)];
  const query = [0.6, -0.3];
  const times = [8.5, 9.4];
  const targets = [2.4, 2.75];
  const historySpan = 8;
  const temperature = 0.45;
  const epsilon = 1e-8;
  const timeEmbedding = time => [time / historySpan, Math.sin(2 * Math.PI * time / historySpan)];
  const sigmoid = value => 1 / (1 + Math.exp(-value));
  const dot = (a, b) => a.reduce((total, value, index) => total + value * b[index], 0);
  const add = (a, b) => a.map((value, index) => value + b[index]);
  const relu = value => Math.max(0, value);
  const rounded = value => Number(value.toFixed(4));
  const vector = values => "[" + values.map(rounded).join(", ") + "]";
  const patchName = index => "窗 " + (index + 1);

  function table(caption, columns, rows, metrics = []) {
    return { table: { caption, columns, rows }, metrics };
  }

  function calculate() {
    const initialWidth = historySpan / offsets.length;
    const windows = offsets.map((offset, index) => {
      const center = (index + 0.5) * initialWidth;
      const left = center - initialWidth / 2 + offset;
      const width = Math.exp(logScales[index]);
      return { center, left, width, right: left + width };
    });
    const inputs = observations.map(([time, value]) => [value, ...timeEmbedding(time)]);
    const weights = windows.map(({ left, right }) => observations.map(([time]) =>
      sigmoid((right - time) / temperature) * sigmoid((time - left) / temperature)
    ));
    const weightSums = weights.map(row => row.reduce((total, value) => total + value, 0));
    const averages = weights.map((row, patch) =>
      inputs[0].map((_, dim) =>
        inputs.reduce((total, item, index) => total + row[index] * item[dim], 0)
          / (weightSums[patch] + epsilon)
      )
    );
    const representations = averages.map(([value, trend, harmonic]) => [value, 0.35 * trend + 0.65 * harmonic]);
    const positionAware = representations.map((features, patch) => add(features, [Math.sin(patch), Math.cos(patch)]));
    const scores = positionAware.map(features => dot(query, features) / Math.sqrt(query.length));
    const scoreMax = Math.max(...scores);
    const masses = scores.map(value => Math.exp(value - scoreMax));
    const normalizer = masses.reduce((total, value) => total + value, 0);
    const attention = masses.map(value => value / normalizer);
    const context = [0, 1].map(dim => dot(attention, positionAware.map(features => features[dim])));
    const mean = (context[0] + context[1]) / 2;
    const variance = ((context[0] - mean) ** 2 + (context[1] - mean) ** 2) / 2;
    const normalized = context.map(value => (value - mean) / Math.sqrt(variance + 1e-5));
    const forecasts = times.map(time => {
      const [trend, harmonic] = timeEmbedding(time);
      const input = [...normalized, trend, harmonic];
      const first = relu(dot(input, [0.35, -0.2, 0.7, -0.15]) + 0.35);
      const second = relu(dot(input, [-0.1, 0.35, -0.25, 0.6]) + 0.75);
      return { input, value: 0.9 * first + 0.55 * second + 0.6 };
    });
    const mse = forecasts.reduce((total, estimate, index) => total + (estimate.value - targets[index]) ** 2, 0) / times.length;

    return { steps: {
      windows: table("一个通道的可学习时间窗口", ["窗口", "参考中心", "左界", "右界", "窗宽"],
        windows.map((window, index) => [
          patchName(index), window.center, window.left, window.right, window.width,
        ]),
        [{ label: "历史跨度", value: historySpan, unit: "小时" }, { label: "窗口数", value: windows.length }]),
      weights: table("每个原始观测在各软窗口中的权重", ["时刻（h）", "观测值", ...windows.map((_, index) => patchName(index))],
        observations.map(([time, value], index) => [String(time), value, ...weights.map(row => row[index])]),
        [{ label: "软窗温度", value: temperature, unit: "小时" }, { label: "时间嵌入维度", value: 2 }]),
      patches: table("从不等长历史得到固定数量的补丁向量",
        ["窗口", "权重和", "加权特征 − [值, 时间编码]", "投影表示"],
        representations.map((features, patch) => [patchName(patch), weightSums[patch], vector(averages[patch]), vector(features)]),
        [{ label: "形状 P × D", value: "3 × 2" }]),
      context: table("可学习查询在三个补丁上的分配", ["窗口", "加位置编码后的向量", "打分", "Softmax 权重"],
        positionAware.map((features, patch) => [patchName(patch), vector(features), scores[patch], attention[patch]]),
        [{ label: "通道查询", value: vector(query) }, { label: "历史摘要", value: vector(context) },
          { label: "归一化摘要", value: vector(normalized) }]),
      forecast: table("逐个未来查询时刻预测", ["未来时刻（h）", "MLP 输入", "预测值", "教学真值"],
        forecasts.map((forecast, index) => [String(times[index]), vector(forecast.input), forecast.value, targets[index]]),
        [{ label: "示例 MSE", value: mse }]),
    } };
  }

  window.reviewModel = {
    id: "apn",
    meeting: "组会6",
    title: "APN",
    paperTitle: "Rethinking Irregular Time Series Forecasting: A Simple Yet Effective Baseline",
    controls: [],
    steps: [
      {
        id: "windows", title: "TAPA 学习窗口边界",
        summary: "先给每个窗口一个等距参考位置，再让训练学到的偏移和窗宽决定实际时间范围。算例使用单通道合成数据和固定教学参数。",
        reference: "原文 §3.3 · 式（2）–（3）",
        equations: [
          {
            label: "式（2）–（3）窗口左右界",
            tex: "c_p=(p-0.5)\\frac{T_{\\mathrm{obs}}}{P},\\quad S_{\\mathrm{init}}=\\frac{T_{\\mathrm{obs}}}{P},\\quad t_p^{\\mathrm{left},n}=c_p-\\frac{S_{\\mathrm{init}}}{2}+\\delta_p^n,\\quad t_p^{\\mathrm{right},n}=t_p^{\\mathrm{left},n}+\\exp(\\lambda_p^n)",
            paperNote: "Tobs 是历史窗时长，P 是补丁数。通道 n 的偏移 δ 和对数窗宽 λ 随训练更新，指数保证窗宽始终为正。",
            note: "示例采用 8 小时历史窗和 3 个补丁，偏移及窗宽为固定演示值。",
          },
        ],
      },
      {
        id: "weights", title: "时间编码与双 Sigmoid 软窗",
        summary: "每次观测附上连续时间编码，并对每个窗口计算贡献权重。窗外的观测仍可有较小权重。",
        reference: "原文 §3.3 · 式（4）–（5）",
        equations: [
          {
            label: "式（4）增强观测",
            tex: "\\tilde v_i^n=\\operatorname{Concat}\\bigl(v_i^n,\\operatorname{TE}(t_i^n)\\bigr)",
            paperNote: "v 是原始观测值，t 是其时间戳。时间编码 TE 同时提供绝对位置和周期信息，再与原值拼接。",
            note: "教学时间编码固定为 [t/8, sin(2πt/8)]，单位为小时。",
          },
          {
            label: "式（5）软窗口",
            tex: "\\alpha_{i,p}^n=\\sigma\\!\\left(\\frac{t_p^{\\mathrm{right},n}-t_i^n}{\\operatorname{Softplus}(\\kappa_n)}\\right)\\sigma\\!\\left(\\frac{t_i^n-t_p^{\\mathrm{left},n}}{\\operatorname{Softplus}(\\kappa_n)}\\right)",
            paperNote: "两个 Sigmoid 分别描述右端衰减和左端上升。通道温度 Softplus(κ) 控制边界过渡的平缓程度。",
          },
        ],
      },
      {
        id: "patches", title: "归一化加权得到补丁",
        summary: "对增强后的原始观测直接做归一化加权平均，然后投影成固定维度的补丁表示。",
        reference: "原文 §3.3 · 式（6）",
        equations: [
          {
            label: "式（6）加权聚合与投影",
            tex: "\\bar h_p^n=\\frac{\\sum_{i=1}^{L_n}\\alpha_{i,p}^n\\tilde v_i^n}{\\sum_{i=1}^{L_n}\\alpha_{i,p}^n+\\epsilon},\\qquad h_p^n=\\operatorname{Linear}_D(\\bar h_p^n)",
            paperNote: "L_n 是该通道的观测数，求和遍历所有原始观测。分母的 ε 用于数值稳定，线性层将结果投影到统一隐藏维度 D。",
            note: "示例的线性投影保留加权观测值，并把两个加权时间编码按 0.35 和 0.65 合成第二维。",
          },
        ],
      },
      {
        id: "context", title: "通道查询汇总历史",
        summary: "补丁先加位置编码，再让单个通道查询为各补丁打分，把整段历史压缩为一个向量。",
        reference: "原文 §3.4 · 式（7）–（9）",
        equations: [
          {
            label: "式（7）–（9）查询聚合",
            tex: "H^n_{\\mathrm{pe}}=H^n+\\operatorname{PE},\\quad s_p^n=\\frac{q^n\\cdot(h_{\\mathrm{pe},p}^n)^\\top}{\\sqrt D},\\quad \\beta^n=\\operatorname{Softmax}(s^n),\\quad H_c^n=\\sum_{p=1}^P\\beta_p^n h_{\\mathrm{pe},p}^n",
            paperNote: "每个通道用一个可学习的 q 为它的补丁打分。权重沿补丁维归一化，汇总得到的历史表示再经层归一化供解码器使用。",
            note: "示例使用 2 维正弦位置编码和固定查询 [0.6, −0.3]。",
          },
        ],
      },
      {
        id: "forecast", title: "拼接未来时间并预测",
        summary: "把同一通道的历史摘要与每个未来查询的时间编码拼接，再分别给出预测值。",
        reference: "原文 §3.5 · 式（10）–（11）",
        equations: [
          {
            label: "式（10）两层 MLP 预测",
            tex: "\\hat v_k^n=\\operatorname{MLP}\\!\\left(\\operatorname{Concat}(H_c^n,\\operatorname{TE}(q_k^n))\\right)",
            paperNote: "q_k^n 是第 k 个未来查询时间。解码直接读取查询时刻和通道的历史摘要。",
            note: "表中的 MLP 输入使用层归一化后的摘要，输出由固定教学权重计算。",
          },
          {
            label: "式（11）训练目标",
            tex: "\\mathcal L=\\frac{\\sum_{n=1}^N\\sum_{k=1}^{Q_n}(\\hat v_k^n-v_k^n)^2}{\\sum_{n=1}^N Q_n}",
            paperNote: "训练时在各通道的查询点上汇总平方误差，并按实际查询总数取平均。",
          },
        ],
      },
    ],
    calculate,
  };
})();
