(() => {
  "use strict";

  const observations = [6.5, 7.8, 6.2, 8.4, 7.1];
  const history = observations.slice(-4);
  const times = ["t−3", "t−2", "t−1", "t"];
  const channels = ["原始风速", "VMD 模态 1", "VMD 模态 2", "VMD 模态 3", "原低频余量"];
  const sum = values => values.reduce((total, value) => total + value, 0);
  const mean = values => sum(values) / values.length;
  const sigmoid = value => 1 / (1 + Math.exp(-value));
  const metric = (label, value, unit) => ({ label, value, unit });
  const result = (caption, columns, rows, metrics) => ({ table: { caption, columns, rows }, metrics });

  function softmax(logits) {
    const peak = Math.max(...logits);
    const exp = logits.map(logit => Math.exp(logit - peak));
    const total = sum(exp);
    return exp.map(value => value / total);
  }

  const steps = [
    {
      id: "window",
      title: "定长滑动窗口",
      summary: "预测切点确定后，只在当前已观测的窗口内做分解。",
      reference: "§2.2 · 图 4",
      equations: [{
        label: "滑动窗口 · 图 4 记号示意",
        tex: String.raw`\boldsymbol{x}^{(t)}=(x_{t-w+1},\ldots,x_t),\qquad
          \boldsymbol{x}^{(t+1)}=(x_{t-w+2},\ldots,x_{t+1})`,
        paperNote: "w 是固定窗口长度。加入一个新的已观测点时移去最旧点，同样长度的窗口可保持分解配置一致，并限制可用信息。",
        note: "算例用合成风速，时间间隔 15 分钟。本次预测仅取最近 4 点，下一时刻没有参与分解。",
      }],
    },
    {
      id: "decomposition",
      title: "ICEEMDAN 和 VMD 两阶段分解",
      summary: "ICEEMDAN 分离不同变化尺度。只把首个高频分量交给 VMD 再分解。",
      reference: "§2.1 · §2.2.1–2.2.2 · 式 (1) · 图 3",
      equations: [
        {
          label: "初始余量与首个 IMF · §2.2.1",
          tex: String.raw` r_1=\left\langle M\!\left(x+\beta_0E_1(w^{(i)})\right)\right\rangle,\qquad
            \widetilde d_1=x-r_1`,
          paperNote: "M 是局部均值算子，E₁ 析出白噪声的首个 IMF，尖括号表示集合平均。残差从原始序列减去，得到高频分量 d̃₁。",
        },
        {
          label: "重构约束与最终分量数 · 式 (1)、§2.1",
          tex: String.raw`\textstyle\sum_{k=1}^{l}u_k=\widetilde d_1,\qquad K=l+m-1`,
          paperNote: "VMD 让 l 个模态集中到各自的中心频率，且相加重构首个 IMF。其余 m−1 个原始分量直接保留，最终共有 K 路分解输入。",
          note: "教学中用窗口内的三点局部均值代替 ICEEMDAN 集合筛分，用两个固定振荡投影和余项示范三路重构。实际论文以 ADMM 求解 VMD。",
        },
      ],
    },
    {
      id: "gates",
      title: "MI-LSTM 多路门控",
      summary: "原始风速控制所有输入门，各子序列进入自己的候选状态通路。",
      reference: "§2.3 · 式 (6)–(13) · 图 5",
      equations: [
        {
          label: "输入门和候选状态 · 式 (9)、(11)",
          tex: String.raw` i_{kt}=\sigma(w_{ik}[h_{t-1},x_t]+b_{ik}),\qquad
            \widetilde c_{kt}=\tanh(w_{ck}[h_{t-1},x_{kt}]+b_{ck})`,
          paperNote: "σ 为 sigmoid，hₜ₋₁ 是上一步隐藏状态。原始风速 xₜ 参与每一条输入门的计算，子序列值 xₖₜ 只参与自身候选状态。",
        },
        {
          label: "门控后进入支路注意力 · 式 (12)、(13)",
          tex: String.raw`I_t=\widetilde c_t\odot i_t,\qquad I_{kt}=\widetilde c_{kt}\odot i_{kt}`,
          paperNote: "每一路先把候选状态与同路输入门逐元素相乘。这样的门控既用于原始序列，也用于 K 条分解序列。",
          note: "算例按 8 m/s 缩放风速，使用一维隐藏状态和固定权重来展示门的计算。",
        },
      ],
    },
    {
      id: "channels",
      title: "分量注意力与状态更新",
      summary: "先在当前时刻对各路门控输入加权，再用合成输入更新记忆。",
      reference: "§2.3 · 式 (14)–(19)",
      equations: [
        {
          label: "支路评分与归一化 · 式 (14)–(17)",
          tex: String.raw`\mu_{kt}=\tanh(I_{kt}^{\top}w_{\alpha k}c_{t-1}+b_{\alpha k}),\qquad
            \boldsymbol{\alpha}_t=\operatorname{softmax}(\boldsymbol{\mu}_t),\quad
            L_t=\alpha_t I_t+\sum_{k=1}^{K}\alpha_{kt}I_{kt}`,
          paperNote: "支路评分同时看当前门控输入 Iₖₜ 和上一时刻记忆 cₜ₋₁。softmax 在原始分支与各分量之间分配权重。",
        },
        {
          label: "合并长期记忆 · 式 (18)、(19)",
          tex: String.raw`c_t=c_{t-1}\odot f_t+L_t,\qquad h_t=\tanh(c_t)\odot o_t`,
          paperNote: "fₜ 控制旧记忆保留，Lₜ 写入加权的多路信息。输出门 oₜ 决定从新记忆中读出多少信息。",
        },
      ],
    },
    {
      id: "forecast",
      title: "时间注意力与风速预测",
      summary: "在历史时刻之间再分配一次权重，把时间上下文映射为未来风速。",
      reference: "§2.3 · 式 (20)–(23) · 图 3",
      equations: [
        {
          label: "时间步评分和汇总 · 式 (20)–(22)",
          tex: String.raw` j_t=v_b^{\top}\tanh(W_by_t^{\top}+b_b),\qquad
            \boldsymbol{\beta}=\operatorname{softmax}([j_1,\ldots,j_T]^\top),\qquad
            y'=\boldsymbol{\beta}^{\top}y`,
          paperNote: "yₜ 是 MI-LSTM 在第 t 个时间点的输出。这里的 β 在时间轴上归一化，汇总整个历史上下文。",
        },
        {
          label: "全连接预测 · 式 (23)",
          tex: String.raw`\widehat y_{T+1}=\operatorname{Activation}(Wy'+b)`,
          paperNote: "全连接层把聚合后的 y′ 映射成下一时刻的风速。原文允许在预测头中加入多层。",
          note: "算例最后使用单层固定读出，展示由这 4 个历史点得到的一步预测。",
        },
      ],
    },
    {
      id: "tuning",
      title: "训练阶段的 TPE 调参",
      summary: "将分解配置和预测超参数放在同一个候选组合中，用验证评价共同筛选。",
      reference: "§2.4 · 图 3 · 表 2",
      equations: [{
        label: "挑选下一组超参数 · 图 3",
        tex: String.raw`\theta_{n+1}=\arg\max_{\theta}\alpha(\theta;D_n)`,
        paperNote: "θ 代表一组分解和预测的超参数，Dₙ 是已有试验记录，α 是选取下一次试验的采集函数。此过程属于训练选型。",
        note: "表中两组频率来自合成试验记录，评分用较好组频率除以其余组频率来示意候选排序。表中的候选隐藏节点数属于完整模型，前向算例仅展示一维状态。",
      }],
    },
  ];

  function calculate() {
    const trend = history.map((value, i) => mean([
      history[Math.max(0, i - 1)], value, history[Math.min(history.length - 1, i + 1)],
    ]));
    const fast = history.map((value, i) => value - trend[i]);
    const basis = [[1, -1, 1, -1], [1, 1, -1, -1]];
    const [first, second] = basis.map(vector => {
      const amplitude = mean(vector.map((component, i) => component * fast[i]));
      return vector.map(component => component * amplitude);
    });
    const third = fast.map((value, i) => value - first[i] - second[i]);
    const inputs = [history, first, second, third, trend];
    let memory = 0;
    let hidden = 0;
    const states = history.map((wind, t) => {
      const x = wind / 8;
      const gates = channels.map((_, k) => sigmoid((0.6 + 0.12 * k) * x + 0.15 * hidden - 0.2 * k));
      const candidates = inputs.map((input, k) => Math.tanh((0.6 + 0.12 * k) * input[t] / 8 + 0.24 * hidden));
      const gated = candidates.map((value, k) => value * gates[k]);
      const logits = gated.map((value, k) => Math.tanh(value * memory * (1 + 0.45 * k) + 0.06 * k));
      const weights = softmax(logits);
      const contributions = gated.map((value, k) => value * weights[k]);
      const write = sum(contributions);
      const forget = sigmoid(0.5 + 0.30 * x + 0.2 * hidden);
      const output = sigmoid(0.3 + 0.5 * x + 0.1 * hidden);
      memory = memory * forget + write;
      hidden = Math.tanh(memory) * output;
      return { gates, candidates, gated, weights, contributions, write, memory, hidden };
    });
    const last = states[states.length - 1];
    const timeWeights = softmax(states.map(state => 1.6 * Math.tanh(1.2 * state.hidden - 0.1)));
    const pooled = sum(states.map((state, t) => state.hidden * timeWeights[t]));
    const prediction = 6 + 4 * pooled;
    const trials = [
      { modes: 3, width: 8, better: 6, rest: 4 },
      { modes: 4, width: 16, better: 3, rest: 7 },
      { modes: 5, width: 32, better: 1, rest: 9 },
    ];
    const goodTotal = sum(trials.map(trial => trial.better));
    const restTotal = sum(trials.map(trial => trial.rest));
    const choices = trials.map(trial => ({
      ...trial, goodRate: trial.better / goodTotal, restRate: trial.rest / restTotal,
      score: (trial.better / goodTotal) / (trial.rest / restTotal),
    })).sort((left, right) => right.score - left.score);
    const best = choices[0];

    return { steps: {
      window: result("本次预测切点为 t", ["时刻", "风速 (m/s)", "当前窗口"], observations.map((value, i) => [
        i === 0 ? "t−4" : times[i - 1], value, i === 0 ? "已移出" : "参与计算",
      ]), [metric("窗口长度", history.length, "点"), metric("采样间隔", 15, "分钟")]),
      decomposition: result("两阶段分量仍可相加重构原始风速", ["时刻", "首个高频 IMF", "原低频余量", "VMD 1 / 2 / 3"], times.map((time, i) => [
        time, fast[i], trend[i], [first[i], second[i], third[i]].map(value => value.toFixed(3)).join(" / "),
      ]), [metric("总分解分量 K", inputs.length - 1)]),
      gates: result("切点 t 的多路门控标量", ["分支", "输入门", "候选状态", "点乘结果"], channels.map((channel, k) => [
        channel, last.gates[k], last.candidates[k], last.gated[k],
      ]), [metric("输入分支数", channels.length)]),
      channels: result("切点 t 的各分量对新记忆的贡献", ["分支", "门控输入", "注意力权重", "加权贡献"], channels.map((channel, k) => [
        channel, last.gated[k], last.weights[k], last.contributions[k],
      ]), [metric("写入量 Lₜ", last.write), metric("新记忆 cₜ", last.memory)]),
      forecast: result("将历史隐藏状态按时间权重聚合", ["时刻", "隐藏状态", "时间权重", "加权状态"], times.map((time, i) => [
        time, states[i].hidden, timeWeights[i], states[i].hidden * timeWeights[i],
      ]), [metric("下一时刻风速", prediction, "m/s")]),
      tuning: result("训练阶段的三组教学候选", ["VMD 模态数", "隐藏节点数", "较好组频率", "其余组频率", "教学评分"], choices.map(trial => [
        trial.modes, trial.width, trial.goodRate, trial.restRate, trial.score,
      ]), [metric("优先试验组合", best.modes + " 模态 · " + best.width + " 隐藏节点")]),
    } };
  }

  window.reviewModel = { id: "swtsd-mi-lstm-bo", name: "SWTSD-MI-LSTM-BO", controls: [], steps, calculate };
})();
