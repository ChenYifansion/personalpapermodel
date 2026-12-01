(() => {
  "use strict";

const hours = 24;
const center = 4;
const spacing = 100000;
const density = 1.2;
const means = [6, 180, 100000, 15, 0.010];
const scales = [2, 30, 20, 5, 0.002];
const embeddingWeights = [0.60, 0.03, 0.02, 0.03, 0.03];
const lags = ['低', '中', '高'];
const bellCenters = [0.10, 0.15, 0.20];

const controls = [
  { key: 'pressure', label: '东侧减西侧气压', min: 0, max: 34, step: 1, value: 20, unit: 'Pa' },
  { key: 'trend', label: '中心风速每小时增量', min: -0.10, max: 0.24, step: 0.01, value: 0.10, unit: 'm/s' },
  { key: 'hour', label: '查看历史时刻', min: 1, max: hours, step: 1, value: 12, unit: 'h' },
];

const range = (length, fn) => Array.from({ length }, (_, i) => fn(i));
const sum = values => values.reduce((total, value) => total + value, 0);
const mean = values => sum(values) / values.length;
const sigmoid = value => 1 / (1 + Math.exp(-value));
const metric = (label, value, unit) => ({ label, value, unit });
const table = (caption, columns, rows) => ({ caption, columns, rows });
const chart = (label, labels, series) => ({ label, labels, series });

function softmax(values) {
  const max = Math.max(...values);
  const exps = values.map(value => Math.exp(value - max));
  const normalizer = sum(exps);
  return exps.map(value => value / normalizer);
}

function buildHistory(sample, pressure, trend) {
  return range(hours, t => range(9, cell => [
    5 + sample + trend * t,
    180 + 10 * sample,
    100000 + (cell % 3 - 1) * pressure / 2,
    15 + sample + 0.05 * t,
    0.010 + 0.001 * sample,
  ]));
}

function physicalProxy(history) {
  const intervals = history.slice(0, -1).map((grid, t) => {
    const gx = (grid[5][2] - grid[3][2]) / (2 * spacing);
    const gy = (grid[1][2] - grid[7][2]) / (2 * spacing);
    const reference = Math.hypot(gx, gy) * 3600 / density;
    const observed = history[t + 1][center][0] - grid[center][0];
    return { gx, gy, reference, observed, gap: Math.abs(reference - observed) };
  });
  return { intervals, proxy: mean(intervals.map(interval => interval.gap)) };
}

function embed(grid) {
  return grid.map(point => Math.tanh(sum(point.map((value, i) =>
    embeddingWeights[i] * (value - means[i]) / scales[i],
  ))));
}

function runRecurrent(sequence, memberships, selectedHour) {
  const sharedWeights = [0.20, 0.15, 0.60, 0.20];
  const recurrenceWeights = [0.05, 0.04, 0.10, 0.05];
  const recurrenceBias = [0, 0.50, 0, 0];
  const cellState = Array(9).fill(0);
  const hiddenState = Array(9).fill(0);
  const history = [];
  let selected;
  const output = sequence.map((grid, t) => grid.map((x, j) => {
    const previous = cellState[j];
    const input = sharedWeights.map(weight => x * weight);
    const branches = memberships.map((_, k) => recurrenceWeights.map((weight, gate) =>
      hiddenState[j] * weight * (k + 1) + recurrenceBias[gate],
    ));
    const z = input.map((signal, gate) => signal +
      sum(branches.map((branch, k) => branch[gate] * memberships[k])),
    );
    const gates = [sigmoid(z[0]), sigmoid(z[1]), Math.tanh(z[2]), sigmoid(z[3])];
    const [i, f, candidate, o] = gates;
    const c = f * previous + i * candidate;
    const h = o * Math.tanh(c);
    cellState[j] = c;
    hiddenState[j] = h;
    if (j === center) {
      history.push({ c, h });
      if (t === selectedHour) selected = { previous, input, branches, z, gates, c, h };
    }
    return h;
  }));
  return { output, history, selected };
}

function addSequences(a, b) {
  return a.map((grid, t) => grid.map((value, cell) => value + b[t][cell]));
}

function forecast(history, memberships, selectedHour, mixture) {
  const e = history.map(embed);
  const first = runRecurrent(e, memberships, selectedHour);
  const second = runRecurrent(first.output, memberships, selectedHour);
  const r1 = addSequences(e, second.output);
  const third = runRecurrent(r1, memberships, selectedHour);
  const fourth = runRecurrent(third.output, memberships, selectedHour);
  const r2 = addSequences(r1, fourth.output);
  const f = r2.map(grid => grid.map(value => Math.tanh(0.8 * value)));
  const lft = [
    f.map(grid => grid.map(value => 0.9 * Math.tanh(0.8 * value))),
    f.map(grid => grid.map(value => Math.tanh(1.1 * value))),
  ];
  const z = f.map((grid, t) => grid.map((_, j) =>
    sum(mixture.map((weight, i) => weight * lft[i][t][j])),
  ));
  const zMean = mean(z.flat());
  const predictions = range(6, i => 6 + 0.1 * i + (0.8 + 0.05 * i) * zMean);
  return { e, first, second, r1, third, fourth, r2, f, lft, z, predictions };
}

const steps = [
  {
    id: 'proxy',
    title: '物理波动代理',
    summary: '从气压梯度得到每小时风速变化的物理参考，再与中心点实测变化比较。',
    reference: '论文 §2.1 · 式 (1)–(8)',
    equations: [
      {
        label: '气压梯度与加速度 · 式 (1)–(4)',
        tex: String.raw`\partial_x p\approx\frac{p_{\mathrm E}-p_{\mathrm W}}{2\Delta x},\quad\partial_y p\approx\frac{p_{\mathrm N}-p_{\mathrm S}}{2\Delta y},\quad\mathbf a_{\mathrm{pgf}}=-\frac{\nabla p}{\rho}`,
        paperNote: 'p_E、p_W、p_N、p_S 是中心格点东、西、北、南相邻格点的气压。Δx、Δy 是网格间距，ρ 是空气密度，负号表示加速度指向气压降低的方向。',
      },
      {
        label: '参考变化与观测变化 · 式 (5)–(7)',
        tex: String.raw`\Delta v_{\mathrm{predicted}}=\|\mathbf a_{\mathrm{pgf}}\|\Delta t,\quad\Delta v_{\mathrm{actual}}=v_{t+1}-v_t,\quad d_t=|\Delta v_{\mathrm{predicted}}-\Delta v_{\mathrm{actual}}|`,
        paperNote: 'Δt 为一小时，v_t 和 v_{t+1} 是中心格点相邻两小时的实测风速。d_t 越大，实际变化就越偏离仅由气压梯度给出的参考。',
      },
      {
        label: '窗口平均 · 式 (8)',
        tex: String.raw`V_{\mathrm{phys}}=\frac{1}{T}\sum_{t=1}^{T}d_t`,
        paperNote: '对输入窗口内的逐小时偏差 d_t 取平均，每个样本得到一个 V_phys。后续用这个值确定样本属于各波动状态的程度。',
        note: '原式以 T 记求和项数。算例只取 24 个历史观测之间的 23 个相邻间隔。',
      },
    ],
    explanation: [
      '滑动气压差和风速增量，观察两者的差值怎样改变波动代理。算例令南北气压差为零，网格间距为 100 km，空气密度取 1.2 kg/m³。',
      '参考变化采用加速度的模，实测变化保留正负号。差值衡量气压梯度参考与真实变化的不一致程度，并用于后续门控。',
    ],
  },
  {
    id: 'membership',
    title: '模糊隶属度',
    summary: '同一个波动代理同时对应低、中、高三个状态的隶属权重。',
    reference: '论文 §2.2 · 式 (9)',
    equations: [
      {
        label: '广义钟形函数 · 式 (9)',
        tex: String.raw`\mu_k(V_{\mathrm{phys}})=\frac{1}{1+\left|\frac{V_{\mathrm{phys}}-\gamma_k}{\alpha_k}\right|^{2\beta_k}},\quad k\in\{\mathrm{low,medium,high}\}`,
        paperNote: 'k 表示低、中、高三种波动状态。γ_k 决定钟形峰的位置，α_k 控制宽度，β_k 控制斜率。',
      },
      {
        label: '训练集定中心与宽度 · §2.2',
        tex: String.raw`\gamma=(\mu-\sigma,\mu,\mu+\sigma),\quad\alpha_k=\sigma,\quad\beta_k=2,\quad m_k=\frac{\exp(\mu_k)}{\sum_j\exp(\mu_j)}`,
        paperNote: 'μ 和 σ 是训练集 V_phys 的均值和标准差。三个钟形得分经 softmax 得到总和为 1 的 m_k，同一样本的各时刻和格点共用这组权重。',
      },
    ],
    explanation: [
      '论文用训练集的均值和标准差设定中心与宽度。算例取 μ = 0.15 m/s、σ = 0.05 m/s，固定后用于所有示例。',
      '同一样本的三个权重贯穿 24 个时刻和 3×3 网格。在递归中，它们加权三条分支的输出。',
    ],
  },
  {
    id: 'embedding',
    title: '3D 卷积嵌入',
    summary: '3×3 网格每小时记录 5 项气象变量，前端 3D 卷积将它们映射到特征通道。',
    reference: '论文 §2.3、§3.2 · 图 2',
    equations: [
      {
        label: '论文的输入形状 · §2.3',
        tex: String.raw`\mathbf X\in\mathbb R^{B\times T\times F\times3\times3},\qquad T=24,\quad F=5`,
        paperNote: 'B 是批大小，T 是历史小时数，F 是气象变量数。首个 3D 卷积从连续时刻和相邻格点提取局部时空特征。',
      },
      {
        label: '算例的中心格点 · 单输出通道',
        tex: String.raw`x'_{t,j}=(x_{t,j}-\mu_j)/\sigma_j,\qquad E_t=\tanh\!\left(\sum_{j=1}^{5}w_jx'_{t,j}\right)`,
        paperNote: '论文用训练集估计每项变量的标准化统计量，并在验证集和测试集沿用这些统计量。',
        note: '演示用 1×1×1 卷积、零偏置和 tanh。公式展示算例取值。',
      },
    ],
    explanation: [
      '标准化只使用训练期统计量。表中均值、标准差与卷积权重均为教学参数，气压梯度则始终用物理单位下的原始气压。',
      '演示保留 24 个时刻与原网格，把 5 个输入通道压到 1 个以便跟算。',
    ],
  },
  {
    id: 'recurrent',
    title: '隶属度门控循环',
    summary: '输入卷积共享，上一时刻的隐状态经过三条专用递归分支，再进入四段门控。',
    reference: '论文 §2.3.1 · 式 (11)–(19)',
    equations: [
      {
        label: '共享输入与三路递归 · 式 (11)–(14)',
        tex: String.raw`z_{\mathrm{in}}=\mathcal C(x_t,W_{\mathrm{in}}),\quad z_{\mathrm{rec},k}=\mathcal C(h_{t-1},W_{\mathrm{rec},k})+b_k,\quad z=z_{\mathrm{in}}+\sum_km_kz_{\mathrm{rec},k}`,
        paperNote: 'x_t 是当前输入，h_{t−1} 是上一时刻的隐状态。三个波动状态共用输入卷积，各自的递归卷积输出按 m_k 加权后再与输入信号相加。',
      },
      {
        label: '四段门控 · 式 (15)–(16)',
        tex: String.raw`i_t=\sigma(z_i),\quad f_t=\sigma(z_f),\quad c_c(t)=\tanh(z_c),\quad o_t=\sigma(z_o)`,
        paperNote: '合并信号 z 按通道分成四段。σ 把输入门、遗忘门和输出门的值限制在 0 到 1，tanh 生成候选记忆 c_c(t)。',
      },
      {
        label: '状态更新 · 式 (17)',
        tex: String.raw`c_t=f_t\odot c_{t-1}+i_t\odot c_c(t),\qquad h_t=o_t\odot\tanh(c_t)`,
        paperNote: 'c_t 将遗忘门保留的旧记忆和输入门写入的候选记忆相加。输出门再从 c_t 生成隐状态 h_t，⊙ 表示逐元素乘法。',
      },
    ],
    explanation: [
      '低、中、高隶属权重只加权递归分支。合并后按通道切成四段，输入门、遗忘门、候选记忆和输出门各自做激活。',
      '表格为第一个 MG-CRM 的中心格点轨迹。把时刻移到首小时，可看到初始隐状态和记忆为零的情况。训练时，固定隶属度也会缩放相应分支的梯度。',
    ],
  },
  {
    id: 'residual',
    title: '两组残差连接',
    summary: '四个 MG-CRM 串联，每两个模块后加回该组输入，再用 3D 卷积整理特征。',
    reference: '论文 §2.3 · 图 2',
    equations: [
      {
        label: '按图 2 拆开两次残差相加',
        tex: String.raw`R_1=E+\mathrm{MG}_2(\mathrm{MG}_1(E)),\qquad R_2=R_1+\mathrm{MG}_4(\mathrm{MG}_3(R_1))`,
        paperNote: 'E 是前端 3D 卷积生成的特征。论文每经过两个 MG-CRM，就把该组输入加回组末输出，为特征和梯度提供直接通路。',
      },
      {
        label: '算例的后置卷积',
        tex: String.raw`F=\tanh(0.8\,R_2)`,
        paperNote: '图 2 中，第二次残差相加的结果经过另一个 3D 卷积层，再交给 DEM 处理。',
        note: '原图为 3D CNN。算例使用单通道 1×1×1 卷积。',
      },
    ],
    explanation: [
      '两次相加都把该组输入与组末输出逐元素相加，使较早特征有直接通路。算例的各层保持 24×1×3×3 的形状。',
      '这里的残差是网络里的跳跃连接。气压梯度不一致程度在第一步定义，用来计算隶属权重。',
    ],
  },
  {
    id: 'mixture',
    title: 'DEM 特征混合',
    summary: '多个可学习特征变换并行处理同一张量，由全局 softmax 权重混成一个特征。',
    reference: '论文 §2.3.2 · 式 (20)–(22)',
    equations: [
      {
        label: '可学习变换与可微混合 · 式 (20)–(21)',
        tex: String.raw`U_i=\mathrm{LFT}_i(F,\theta_i),\qquad\alpha=\operatorname{softmax}\!\left((\phi-\max_j\phi_j)/\tau\right),\qquad Z_{\mathrm{dem}}=\sum_i\alpha_iU_i`,
        paperNote: '第 i 个 LFT 是卷积自编码器，输出 U_i 与输入 F 形状相同。φ 是可训练的混合打分，温度 τ 调节 softmax 权重的集中程度。',
      },
      {
        label: '验证时的种群适应度 · 式 (22)',
        tex: String.raw`L_{\mathrm{recon}}^{(i)}=\frac{1}{N_{\mathrm{val}}}\sum_n\|F^n-\mathrm{LFT}_i(F^n,\theta_i)\|_2^2,\qquad \mathrm{fitness}_i=\frac{1}{L_{\mathrm{recon}}^{(i)}+\epsilon}`,
        paperNote: 'N_val 是验证批次数，ε 防止分母为零。重建误差越小，适应度越高，论文据此在验证阶段筛选变换。',
      },
    ],
    explanation: [
      '算例用两个简化变换 U₁ = 0.9 tanh(0.8 F)、U₂ = tanh(1.1 F)，固定 φ = [ln 0.6, ln 0.4] 和 τ = 1。DEM 的 α 由全局可训练 logits 产生，和样本的波动隶属度 m 分属不同步骤。',
      '论文在任务训练时通过反向传播更新 logits 和 LFT 参数；验证阶段根据重建适应度执行精英选择、交叉和变异。此处演示冻结参数的前向混合。',
    ],
  },
  {
    id: 'prediction',
    title: '预测与训练损失',
    summary: '展平混合特征得到未来 6 小时风速；训练时按波动状态给三种误差分配权重。',
    reference: '论文图 2、§2.4 · 式 (23)–(31)',
    equations: [
      {
        label: '展平与全连接 · 图 2',
        tex: String.raw`\widehat{\mathbf y}=\operatorname{Dense}\!\left(\operatorname{Flatten}(Z_{\mathrm{dem}})\right)\in\mathbb R^{B\times6}`,
        paperNote: 'Z_dem 是 DEM 汇总的特征。展平后，全连接层直接输出中心格点未来 6 个小时的风速。',
      },
      {
        label: '波动权重 · 式 (24)–(28)',
        tex: String.raw`\widetilde m_k=\frac{m_k}{\sum_jm_j+\epsilon},\quad f=1+\widetilde m_\mathrm{high}-\widetilde m_\mathrm{low},\quad(w_\mathrm{low},w_\mathrm{medium},w_\mathrm{high})=\left(\frac{\widetilde m_\mathrm{low}}{\max(f,0.5)},\widetilde m_\mathrm{medium},f\widetilde m_\mathrm{high}\right)`,
        paperNote: 'f 由归一化后的高、低波动隶属度之差决定。高波动隶属度越占优，高波动权重越大，低波动权重越小，中波动权重保持为归一化后的隶属度。',
      },
      {
        label: 'VAH 损失 · 式 (23)、(29)–(31)',
        tex: String.raw`\mathcal L=\sum_{i=1}^{H}\left[w_\mathrm{low}\,\mathrm{MAE}_i+w_\mathrm{medium}\,\mathrm{RMSE}_i+\frac{w_\mathrm{high}}{\beta}\,\mathrm{MSE}_i\right],\qquad\beta=1\ \mathrm{m/s}`,
        paperNote: 'H 是预测步数，每步按低、中、高波动权重分别组合 MAE、RMSE、MSE。β 统一三项的量纲，高波动下的 MSE 项更重罚大误差。',
      },
    ],
    explanation: [
      '表格用两条共享波动权重的合成样本展示训练损失。同一预测小时先在样本之间算 MAE、RMSE、MSE，再逐小时累加损失。',
      '增大高波动权重会更强调大误差。预报时读取全连接层输出，训练计算才需要未来风速真值。',
    ],
  },
];

function calculate(params = {}) {
  const pressure = params.pressure ?? 20;
  const trend = params.trend ?? 0.10;
  const selectedHour = Math.max(0, Math.min(hours - 1, Math.round(params.hour ?? 12) - 1));
  const history = buildHistory(0, pressure, trend);
  const physical = physicalProxy(history);
  const interval = physical.intervals[Math.min(selectedHour, hours - 2)];
  const bells = bellCenters.map(value => 1 / (1 + ((physical.proxy - value) / 0.05) ** 4));
  const memberships = softmax(bells);
  const mixture = softmax([Math.log(0.60), Math.log(0.40)]);
  const run = forecast(history, memberships, selectedHour, mixture);
  const secondSample = forecast(buildHistory(1, pressure, trend), memberships, selectedHour, mixture);
  const traces = run.first.selected;
  const pressureGrid = history[selectedHour].map(grid => grid[2]);
  const point = history[selectedHour][center];
  const sample = sequence => sequence[selectedHour][center];
  const timeLabels = range(hours, i => `${i + 1} h`);
  const horizonLabels = range(6, i => `+${i + 1} h`);

  const normalized = memberships.map(value => value / (sum(memberships) + 1e-12));
  const focus = 1 + normalized[2] - normalized[0];
  const weights = [normalized[0] / Math.max(focus, 0.5), normalized[1], normalized[2] * focus];
  const targets = [range(6, i => 7.4 + 0.1 * i), range(6, i => 8.4 + 0.1 * i)];
  const predictions = [run.predictions, secondSample.predictions];
  const losses = horizonLabels.map((_, i) => {
    const errors = predictions.map((prediction, b) => prediction[i] - targets[b][i]);
    const mae = mean(errors.map(Math.abs));
    const mse = mean(errors.map(value => value ** 2));
    return weights[0] * mae + weights[1] * Math.sqrt(mse) + weights[2] * mse;
  });

  return {
    steps: {
      proxy: {
        metrics: [
          metric('气压梯度参考变化', interval.reference, 'm/s'),
          metric('实测变化', interval.observed, 'm/s'),
          metric('Vphys', physical.proxy, 'm/s'),
        ],
        table: table(`第 ${selectedHour + 1} 小时的气压网格（Pa）`, ['纬向位置', '西侧', '中心', '东侧'],
          ['北', '中心', '南'].map((label, row) => [label, ...pressureGrid.slice(row * 3, row * 3 + 3)])),
        chart: chart('过去 23 个间隔的参考、实测和绝对差值', range(23, i => `${i + 1}→${i + 2}`), [
          { label: '参考变化', values: physical.intervals.map(value => value.reference) },
          { label: '实测变化', values: physical.intervals.map(value => value.observed) },
          { label: '绝对差值', values: physical.intervals.map(value => value.gap) },
        ]),
      },
      membership: {
        metrics: lags.map((label, k) => metric(`${label}波动`, memberships[k])),
        table: table('从广义钟形响应到分支权重', ['状态', '中心（m/s）', '钟形响应 μₖ', '权重 mₖ'],
          lags.map((label, k) => [label, bellCenters[k], bells[k], memberships[k]])),
      },
      embedding: {
        metrics: [
          metric('单样本输入', '24×5×3×3'),
          metric('算例嵌入', '24×1×3×3'),
          metric('中心嵌入 E', sample(run.e)),
        ],
        table: table(`第 ${selectedHour + 1} 小时的中心气象变量`, ['变量', '原值', '标准化', '卷积权重'],
          ['风速（m/s）', '风向（°）', '气压（Pa）', '温度（°C）', '比湿（kg/kg）'].map((label, i) =>
            [label, point[i], (point[i] - means[i]) / scales[i], embeddingWeights[i]])),
      },
      recurrent: {
        metrics: [
          metric('历史时刻', selectedHour + 1, 'h'),
          metric('上一记忆 cₜ₋₁', traces.previous),
          metric('当前记忆 cₜ', traces.c),
          metric('当前隐状态 hₜ', traces.h),
        ],
        table: table('第一层 MG-CRM 中心格点的四段门控', ['门控', '共享输入', '低递归', '中递归', '高递归', '合并 z', '激活'],
          ['输入门 i', '遗忘门 f', '候选 c', '输出门 o'].map((label, i) =>
            [label, traces.input[i], ...traces.branches.map(branch => branch[i]), traces.z[i], traces.gates[i]])),
        chart: chart('第一层 MG-CRM 中心格点的时间轨迹', timeLabels, [
          { label: '记忆 c', values: run.first.history.map(value => value.c) },
          { label: '隐状态 h', values: run.first.history.map(value => value.h) },
        ]),
      },
      residual: {
        metrics: [metric('第一组 R₁', sample(run.r1)), metric('第二组 R₂', sample(run.r2)), metric('后置特征 F', sample(run.f))],
        table: table('中心格点在两组残差块间的传递', ['组', '组输入', '第一层', '第二层', '相加结果'], [
          ['第一组', sample(run.e), sample(run.first.output), sample(run.second.output), sample(run.r1)],
          ['第二组', sample(run.r1), sample(run.third.output), sample(run.fourth.output), sample(run.r2)],
        ]),
      },
      mixture: {
        metrics: [metric('输入 F', sample(run.f)), metric('混合输出 Z', sample(run.z))],
        table: table('中心格点的两种特征变换', ['变换', '输出 Uᵢ', '权重 αᵢ', '贡献 αᵢUᵢ'],
          run.lft.map((lf, i) => [`LFT ${i + 1}`, sample(lf), mixture[i], mixture[i] * sample(lf)])),
        chart: chart('后置卷积与 DEM 混合结果', timeLabels, [
          { label: '后置特征 F', values: run.f.map(grid => grid[center]) },
          { label: '混合特征 Z', values: run.z.map(grid => grid[center]) },
        ]),
      },
      prediction: {
        metrics: [
          metric('VAH 总损失', sum(losses), 'm/s'),
          metric('MAE 权重', weights[0]),
          metric('RMSE 权重', weights[1]),
          metric('MSE 权重', weights[2]),
        ],
        table: table('两条合成样本的六小时预报与损失', ['提前量', '预测 A', '目标 A', '预测 B', '目标 B', 'VAH 损失'],
          horizonLabels.map((label, i) => [label, predictions[0][i], targets[0][i], predictions[1][i], targets[1][i], losses[i]])),
        chart: chart('样本 A 的逐小时风速', horizonLabels, [
          { label: '预测（m/s）', values: predictions[0] },
          { label: '示例目标（m/s）', values: targets[0] },
        ]),
      },
    },
    prediction: metric('样本 A · 1 小时后中心风速', run.predictions[0], 'm/s'),
  };
}

window.reviewModel = {
  id: 'vortex',
  meeting: '组会2',
  title: 'VORTEX',
  paperTitle: 'Physics-informed multi-gated convolutional recurrent network for extreme wind speed prediction',
  reference: { label: 'Aslam 等 · Applied Energy (2026)', url: 'https://doi.org/10.1016/j.apenergy.2026.128094' },
  subtitle: '用物理波动权重选择递归动态，预测中心格点未来 6 小时风速。',
  scenario: '从 24 小时、3×3 网格、5 项气象变量出发。滑动气压差和每小时增量，沿七步跟踪同一条样本。计算使用固定的教学参数与合成输入。',
  controls,
  steps,
  calculate,
};

})();
