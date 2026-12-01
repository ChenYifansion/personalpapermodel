(() => {
  "use strict";

  const observations = [
    [[0.2, 1.8, 1], [1.6, 0, 0], [2.1, 2.2, 1], [6.2, 3, 1], [7.4, 2.8, 1]],
    [[0.6, 0.9, 1], [2.9, 1.3, 1], [4.8, 1.9, 1], [7.1, 0, 0]],
  ];
  const variableQueries = [[0.35, 0.18], [0.15, -0.3]];
  const patchQueries = [[[0.4, 0.1], [0.25, -0.25]], [[0.6, -0.1], [0.35, -0.15]]];
  const variableIdentity = [[0.25, 0.1], [0.05, -0.3]];
  const patchLimits = [[0, 4], [4, 8]];
  const targetTimes = [8.5, 9.4];
  const timeEmbedding = time => [0.08 * time, Math.sin(Math.PI * time / 4)];
  const variableName = index => index === 0 ? "变量 A" : "变量 B";
  const patchName = index => "窗 " + (index + 1);
  const dot = (a, b) => a.reduce((total, value, index) => total + value * b[index], 0);
  const rounded = value => Number(value.toFixed(4));
  const vector = contents => "[" + contents.map(rounded).join(", ") + "]";
  const relu = value => Math.max(value, 0);

  function readTokens(query, tokens, mask = tokens.map(() => 1)) {
    const scaled = tokens.map((key, index) => mask[index] ? dot(query, key) / Math.sqrt(query.length) : -Infinity);
    const max = Math.max(...scaled);
    const masses = scaled.map(score => Math.exp(score - max));
    const sum = masses.reduce((total, value) => total + value, 0);
    const weights = masses.map(mass => mass / sum);
    const value = query.map((_, dim) => dot(weights, tokens.map(token => token[dim])));
    return { value, weights };
  }

  function readPrefix(query, entries) {
    return readTokens(query, [query, ...entries.map(entry => entry.token)], [1, ...entries.map(entry => entry.mask)]);
  }

  function forecastHead(global, local) {
    const input = [...global, ...local];
    const first = [
      relu(dot(input, [0.22, 0.2, 0.5, -0.15]) + 0.1),
      relu(dot(input, [-0.1, 0.35, 0.45, 0.2]) + 0.3),
    ];
    const second = [relu(dot(first, [0.85, 0.15])), relu(dot(first, [0.25, 0.8]) + 0.1)];
    return dot(second, [0.75, 0.6]) + 0.15;
  }

  function table(caption, columns, rows, metrics = []) {
    return { table: { caption, columns, rows }, metrics };
  }

  function calculate() {
    const entries = observations.map(series => series.map(([time, value, mask]) => {
      const timeToken = timeEmbedding(time);
      const token = [value + timeToken[0], 0.45 * value + timeToken[1]];
      return { time, value, mask, token };
    }));
    const variableReads = entries.map((series, index) => readPrefix(variableQueries[index], series));
    const patchReads = patchLimits.map(([left, right], patch) => entries.map((series, variable) => {
      const members = series.filter(({ time }) => time >= left && time < right);
      return { members, ...readPrefix(patchQueries[patch][variable], members) };
    }));
    const temporal = entries.map((_, variable) => {
      const sequence = [variableIdentity[variable], ...patchReads.map(row => row[variable].value)];
      return sequence.map(token => readTokens(token, sequence).value);
    });
    const summaries = temporal.map(tokens => tokens[0]);
    const global = summaries.map(summary => readTokens(summary, summaries));
    const forecasts = entries.flatMap((_, variable) => targetTimes.map(time => {
      const query = timeEmbedding(time);
      const globalRead = readTokens(query, [global[variable].value]);
      const localRead = readTokens(query, temporal[variable].slice(1));
      return [variableName(variable), time, globalRead.weights[0], vector(localRead.weights),
        forecastHead(globalRead.value, localRead.value)];
    }));

    return { steps: {
      tokens: table("两个异步通道的同一个教学案例", ["变量", "时刻（h）", "值", "掩码", "观测令牌"],
        entries.flatMap((series, variable) => series.map(entry => [
          variableName(variable), entry.time, entry.mask ? entry.value : "—",
          entry.mask, entry.mask ? vector(entry.token) : "掩码排除",
        ])),
        [{ label: "历史截止时刻", value: 8, unit: "小时" }, { label: "令牌维度 D", value: 2 }]),
      variable: table("QuITE 变量级查询读取整段历史", ["变量", "查询令牌", "查询行的注意力权重", "汇总令牌"],
        variableReads.map(({ value, weights }, variable) => [
          variableName(variable), vector(variableQueries[variable]), vector(weights), vector(value),
        ]),
        [{ label: "权重顺序", value: "查询自身，然后是该变量的观测顺序" }, { label: "形状 N × D", value: "2 × 2" }]),
      patches: table("独立汇总每个时间窗与变量组合", ["时间窗", "变量", "有效观测数", "查询更新后"],
        patchReads.flatMap((row, patch) => row.map(({ members, value }, variable) => [
          patchName(patch) + " [" + patchLimits[patch].join(", ") + ")", variableName(variable),
          members.filter(member => member.mask).length, vector(value),
        ])),
        [{ label: "形状 M × N × D", value: "2 × 2 × 2" }]),
      temporal: table("同一变量内把全局令牌与各补丁一起更新",
        ["变量", "初始变量令牌", "时间块更新后", "窗 1 更新后", "窗 2 更新后"],
        temporal.map(([summary, first, second], variable) => [
          variableName(variable), vector(variableIdentity[variable]), vector(summary), vector(first), vector(second),
        ]),
        [{ label: "示例层数 L", value: 1 }]),
      intervariable: table("变量令牌交互，局部补丁留给解码",
        ["变量", "时间块输出", "读变量 A / B 的权重", "变量块输出"],
        global.map(({ value, weights }, variable) => [
          variableName(variable), vector(summaries[variable]), vector(weights), vector(value),
        ]),
        [{ label: "全局形状 N × D", value: "2 × 2" }, { label: "局部形状 M × N × D", value: "2 × 2 × 2" }]),
      forecast: table("每个未来时刻同时读取全局摘要和局部补丁",
        ["变量", "查询时刻（h）", "全局权重", "局部权重（窗 1 / 2）", "预测值"],
        forecasts,
        [{ label: "预测形状 Lpred × N", value: "2 × 2" }]),
    } };
  }

  window.reviewModel = {
    id: "quite",
    meeting: "组会5",
    title: "QuITE",
    paperTitle: "QuITE: Query-Based Irregular Time Series Embedding",
    controls: [],
    steps: [
      {
        id: "tokens", title: "观测令牌化",
        summary: "将每个观测的值向量与连续时间向量相加。用两个异步变量贯穿算例，输入与模型参数均为固定教学数据。",
        reference: "原文 §4.1 · 式（4）–（5）",
        equations: [
          {
            label: "式（4）–（5）观测令牌",
            tex: "\\phi(t)[k]=\\begin{cases}\\omega_0t+\\alpha_0&k=0\\\\\\sin(\\omega_kt+\\alpha_k)&k>0\\end{cases},\\qquad z_{n,i}=f_{\\mathrm{val}}(x_{n,i})+\\phi(t_{n,i})",
            paperNote: "时间嵌入首维是线性项，其余维用可学习频率和相位表示周期模式。掩码保留到注意力阶段用于排除缺测或填充位置。",
            note: "示例取 D=2，时间项为 [0.08t, sin(πt/4)]，值投影取 [x, 0.45x]。",
          },
        ],
      },
      {
        id: "variable", title: "QuITE 变量级汇总",
        summary: "每个变量的查询令牌读取该变量整段历史，这是 QuITE 接入已有多变量时序模型的一种方式。",
        reference: "原文 §4.2 · 式（6）–（9）",
        equations: [
          {
            label: "式（7）–（9）取自注意力首位",
            tex: "H_n=\\operatorname{SelfAttn}([q_n;Z_n],\\ A_n=[1\\mid m_n]),\\qquad e_n=H_n[0],\\quad E_{\\mathrm{var}}\\in\\mathbb R^{N\\times D}",
            paperNote: "对变量 n，把可学习查询 q_n 放在其观测令牌前。查询始终有效，掩码 m_n 屏蔽无效观测，更新后的首位令牌作为变量摘要。",
            note: "示例演算单头缩放点积，Q、K 和 V 取同一组输入向量。缺测处得到权重 0。",
          },
        ],
      },
      {
        id: "patches", title: "QuITE 局部补丁汇总",
        summary: "按时间窗分组，让每个窗与变量的组合拥有自己的查询。QuITE++ 使用这个分支作为输入。",
        reference: "原文 §4.2 · 式（10）–（13）",
        equations: [
          {
            label: "式（11）–（13）补丁级令牌",
            tex: "H_{m,n}=\\operatorname{SelfAttn}([q_{m,n};Z_{m,n}],\\ A_{m,n}=[1\\mid m_{m,n}]),\\quad e_{m,n}=H_{m,n}[0],\\quad E_{\\mathrm{patch}}\\in\\mathbb R^{M\\times N\\times D}",
            paperNote: "m 指窗口，n 指变量。每次查询仅读取对应窗口内该变量的有效观测，所有补丁输出堆叠成 M×N×D。",
            note: "示例沿用上一阶段的单头简化，并将历史划成 [0, 4) 与 [4, 8) 小时两个窗。",
          },
        ],
      },
      {
        id: "temporal", title: "QuITE++ 同变量跨补丁注意力",
        summary: "同一个变量内部，首位变量令牌和随后各补丁令牌彼此读取，获取跨时间窗的依赖。",
        reference: "原文 §5.1 · 式（14）–（17）",
        equations: [
          {
            label: "式（14）–（17）层次编码的第一个注意力块",
            tex: "c_n^{(0)}=v_n,\\quad S_n^{(\\ell)}=[c_n^{(\\ell-1)};e_{1,n}^{(\\ell-1)};\\ldots;e_{M,n}^{(\\ell-1)}],\\quad \\tilde S_n^{(\\ell)}=\\operatorname{SelfAttn}^{\\mathrm{patch}}_{\\ell}(S_n^{(\\ell)})",
            paperNote: "变量令牌从身份嵌入 v_n 初始化，补丁令牌从 Epatch 初始化。注意力输出的第 0 位更新变量令牌，第 m 位更新补丁令牌。",
            note: "示例展示一层、单头且投影为恒等的编码计算。",
          },
        ],
      },
      {
        id: "intervariable", title: "QuITE++ 跨变量注意力",
        summary: "在时间块之后，只让各变量的摘要令牌相互读取，以保留独立的局部补丁表示。",
        reference: "原文 §5.1 · 式（18）–（21）",
        equations: [
          {
            label: "式（18）–（21）变量交互与输出形状",
            tex: "C^{(\\ell)}=\\operatorname{SelfAttn}^{\\mathrm{var}}_{\\ell}([c_1^{(\\ell)},\\ldots,c_N^{(\\ell)}]),\\quad C=C^{(L)}\\in\\mathbb R^{N\\times D},\\quad E=\\{e_{m,n}^{(L)}\\}\\in\\mathbb R^{M\\times N\\times D}",
            paperNote: "第二个注意力块只更新变量令牌。堆叠 L 层后得到全局表示 C 和局部补丁表示 E，分别交给解码器。",
          },
        ],
      },
      {
        id: "forecast", title: "QuITE++ 双路解码预测",
        summary: "未来查询分别读取该变量的全局摘要和时间补丁，再拼接两路结果作预测。",
        reference: "原文 §5.2 · 式（22）–（26）",
        equations: [
          {
            label: "式（22）–（24）全局与局部上下文",
            tex: "u_j=\\phi(\\tau_j),\\quad G_n=\\operatorname{CrossAttn}(U,C_n,C_n),\\qquad R_n=\\operatorname{CrossAttn}(U,E_n,E_n)",
            paperNote: "U 堆叠未来时刻的时间嵌入。全局路用变量摘要 C_n 作为键和值，局部路用该变量的补丁序列 E_n。",
            note: "全局路只有一个摘要键，权重为 1。示例保留查询对局部补丁权重的影响。",
          },
          {
            label: "式（25）–（26）双路拼接回归",
            tex: "\\hat y_{j,n}=f_{\\mathrm{out}}([G_n[j];R_n[j]]),\\qquad \\hat Y\\in\\mathbb R^{L_{\\mathrm{pred}}\\times N}",
            paperNote: "三层前馈网络把两路上下文变成一个标量，所有未来查询和变量的结果组成预测矩阵。",
            note: "表中的回归值由固定的三层教学权重得到。",
          },
        ],
      },
    ],
    calculate,
  };
})();
