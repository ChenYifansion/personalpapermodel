(() => {
  "use strict";

  const history = [
    [7.8, 9.3, 8.3, 6.9, 6.1, 5.2, 6.4, 7.3],
    [8.1, 9.8, 8.1, 7.0, 6.3, 5.1, 6.3, 7.5],
    [8.6, 10.2, 8.5, 7.1, 6.1, 5.0, 6.8, 7.8],
  ];
  const pressure = [1.1, 0.9, 0.4, 0.2, 0.3, 0.6, 1.0, 1.3];
  const target = [8.7, 10.7, 8.8, 7.0, 6.2, 4.8, 6.7, 8.1];
  const size = pressure.length;
  const nu = 0.10;
  const rho = 1.20;
  const dt = 0.08;
  const lambda = 0.05;
  const round = value => Number(value.toFixed(4));
  const sum = numbers => numbers.reduce((total, number) => total + number, 0);
  const add = (first, second) => first.map((value, index) => value + second[index]);
  const mean = numbers => sum(numbers) / numbers.length;
  const grid = pressure.map((_, index) => "格点 " + (index + 1));
  const at = (values, index) => values[(index + size) % size];

  function splitField(field) {
    const spectrum = field.map((_, mode) => {
      const angle = index => 2 * Math.PI * mode * index / size;
      return [
        sum(field.map((value, index) => value * Math.cos(angle(index)))),
        -sum(field.map((value, index) => value * Math.sin(angle(index)))),
      ];
    });
    const low = field.map((_, index) => sum(spectrum.map(([real, imag], mode) => {
      if (Math.min(mode, size - mode) > 1) return 0;
      const angle = 2 * Math.PI * mode * index / size;
      return real * Math.cos(angle) - imag * Math.sin(angle);
    })) / size);
    return { low, high: field.map((value, index) => value - low[index]) };
  }

  function attention(fields, gain) {
    const squeezed = fields.map(field => mean(field.map(Math.abs)));
    const scores = squeezed.map((value, index) => gain * value + 0.2 * index);
    const expScores = scores.map(score => Math.exp(score - Math.max(...scores)));
    const weights = expScores.map(score => score / sum(expScores));
    const field = pressure.map((_, point) => sum(fields.map((values, time) => values[point] * weights[time])));
    return { squeezed, weights, field };
  }

  function difference(values, point) {
    return (at(values, point + 1) - at(values, point - 1)) / 2;
  }

  function updateBand(state, carrier, forcingPressure, high) {
    return state.map((value, point) => {
      const advection = -carrier[point] * difference(state, point);
      const viscosity = nu * (at(state, point + 1) + at(state, point - 1) - 2 * value);
      const pressureForce = -difference(forcingPressure, point) / rho;
      const bodyForce = high ? 0.04 * value : 0.02;
      const next = value + dt * (advection + viscosity + pressureForce + bodyForce);
      return { advection, viscosity, pressureForce, bodyForce, next };
    });
  }

  function result(caption, columns, rows, metrics = []) {
    return { table: { caption, columns, rows }, metrics };
  }

  function calculate() {
    const fields = history.map(splitField);
    const pressureBands = splitField(pressure);
    const latest = fields[2];
    const lowAttention = attention([fields[0].low, fields[2].low], 0.18);
    const highAttention = attention(fields.map(field => field.high), 2);
    const carrier = add(lowAttention.field, highAttention.field);
    const lowUpdate = updateBand(lowAttention.field, carrier, pressureBands.low, false);
    const highUpdate = updateBand(highAttention.field, carrier, pressureBands.high, true);
    const low = lowUpdate.map(point => point.next);
    const high = highUpdate.map(point => point.next);
    const prediction = add(low, high);
    const residuals = prediction.map((value, point) => value - target[point]);
    const mse = mean(residuals.map(error => error ** 2));
    const gradPredicted = prediction.map((_, point) => difference(prediction, point) ** 2);
    const gradTarget = target.map((_, point) => difference(target, point) ** 2);
    const matching = Math.abs(sum(gradPredicted) - sum(gradTarget));

    return {
      steps: {
        filter: result("最新历史帧在空间上的频谱拆分",
          ["位置", "输入风速", "低频 uL", "高频 uH"],
          grid.map((name, point) => [name, history[2][point], round(latest.low[point]), round(latest.high[point])]),
          [{ label: "合成示例", value: "8 个周期格点 · 单个风速分量" }]),
        temporal: result("由 Squeeze 得分产生两条时序权重",
          ["历史时刻", "低频摘要", "低频权重", "高频摘要", "高频权重"],
          fields.map((_, time) => [
            ["t−2", "t−1", "t"][time],
            time === 1 ? "—" : round(lowAttention.squeezed[time / 2]),
            time === 1 ? "未采样" : round(lowAttention.weights[time / 2]),
            round(highAttention.squeezed[time]),
            round(highAttention.weights[time]),
          ]),
          [
            { label: "格点 2 的低频聚合", value: round(lowAttention.field[1]) },
            { label: "高频聚合", value: round(highAttention.field[1]) },
          ]),
        ns: result("格点 2 的各项空间算子与推进结果",
          ["频带", "平流", "黏性", "压力梯度力", "体力", "推进后"],
          [[lowUpdate[1], "低频"], [highUpdate[1], "高频"]].map(([point, band]) => [
            band, round(point.advection), round(point.viscosity), round(point.pressureForce),
            round(point.bodyForce), round(point.next),
          ]),
          [{ label: "示例时间步长", value: dt }, { label: "格点间距", value: 1 }]),
        forecast: result("把分频预测还原成格点风速",
          ["位置", "低频预测", "高频预测", "最终预测"],
          grid.map((name, point) => [name, round(low[point]), round(high[point]), round(prediction[point])]),
          [{ label: "预测最大值", value: round(Math.max(...prediction)) }]),
        loss: result("用合成真值计算训练目标",
          ["训练量", "合成预测", "合成真值", "差异或贡献"],
          [
            ["风速幅值（最大值）", round(Math.max(...prediction)), Math.max(...target), "峰值对照"],
            ["梯度平方全场和", round(sum(gradPredicted)), round(sum(gradTarget)), round(matching)],
            ["逐点 MSE", "—", "—", round(mse)],
            ["λ × 梯度惩罚", "—", "—", round(lambda * matching)],
            ["总损失", "—", "—", round(mse + lambda * matching)],
          ],
          [{ label: "梯度惩罚系数 λ", value: lambda }]),
      },
    };
  }

  window.reviewModel = {
    controls: [],
    steps: [
      {
        id: "filter",
        title: "傅里叶分频",
        summary: "按空间频谱把每个历史风场拆成低频趋势和高频变化，下面展示最新一帧。",
        reference: "Xu 等（ICLR 2026）图 1、§3.4 Fourier Filter",
        equations: [{
          label: "频带掩码与逆变换",
          tex: "\\widehat u_f(k)=\\widehat u(k)M_f(k),\\qquad u_f=\\mathcal F^{-1}(\\widehat u_f),\\quad f\\in\\{L,H\\}",
          paperNote: "k 是空间频率，M_f 是对应频带的掩码。低频保留大范围结构，高频保留变化较快的局部结构。",
          note: "算例用三帧合成输入和八个周期格点演示。取 0 和 ±1 模态为低频，其余为高频。论文对二维风场进行分频。",
        }],
      },
      {
        id: "temporal",
        title: "分频时间注意力",
        summary: "低频用较疏的历史采样，高频保留较密的采样，分别计算各时刻的重要性。",
        reference: "图 1、§3.4 Frequency-Based Temporal Attention",
        equations: [{
          label: "Squeeze 与 Excitation（按正文整理）",
          tex: "s_t^f=\\operatorname{Squeeze}(u_t^f),\\qquad a^f=\\operatorname{Excitation}(s^f)",
          paperNote: "Squeeze 将每个时刻的场压成一个值。Excitation 给这些时刻分配权重，高频和低频使用不同的时间分辨率。",
          note: "算例用平均绝对值压缩，并用固定时序打分和 softmax 求权重。表中权重由这些示例系数计算。",
        }],
      },
      {
        id: "ns",
        title: "物理嵌入 NS Operator",
        summary: "两个频带的表征进入同一类物理算子。压力场参与压力梯度项，神经网络补足未明确建模的体力。",
        reference: "式（2）、图 1、§3.3 Physics-Embedded Structure",
        equations: [{
          label: "Navier–Stokes 物理项",
          tex: "\\partial_t\\mathbf u=-(\\mathbf u\\cdot\\nabla)\\mathbf u-\\frac{1}{\\rho}\\nabla P+\\nu\\nabla^2\\mathbf u+\\mathbf F",
          paperNote: "四项依次处理平流、压力梯度、黏性扩散和体力。ρ 表示密度，ν 表示运动黏性系数。模型用可学习模块表示难以显式描述的体力。",
          note: "算例使用归一化的一维格距、周期中心差分和一步显式推进。两条路径用固定系数表达体力，并让压力梯度按频带分配。",
        }],
      },
      {
        id: "forecast",
        title: "低高频预测合并",
        summary: "将推进后的两个频带合并，得到下一时刻的格点预测。",
        reference: "式（1）、图 1、§3.4",
        equations: [{
          label: "频带重组（图 1 的流程表达）",
          tex: "\\widetilde u_{t_{N+1}}=\\operatorname{Combine}(\\widetilde u_{t_{N+1}}^L,\\widetilde u_{t_{N+1}}^H)",
          paperNote: "两条支路分别预测大尺度背景和局部变化，最终输出待预测时刻的完整空间场。",
          note: "算例在互补频带上做逐点加和。表格中央的数值来自前一阶段的两条固定算子支路。",
        }],
      },
      {
        id: "loss",
        title: "梯度惩罚（训练）",
        summary: "训练时用合成真值计算逐点误差和全场梯度强度差。推理流程在场重组时结束。",
        reference: "式（7）、式（13）、§3.1–3.2、图 1",
        equations: [{
          label: "梯度惩罚损失",
          tex: "\\mathcal L_{\\rm gp}(\\widetilde u,u)=\\operatorname{MSE}(\\widetilde u,u)+\\lambda\\left|\\lVert\\nabla\\widetilde u\\rVert^2-\\lVert\\nabla u\\rVert^2\\right|",
          paperNote: "梯度项比较两张场的整体梯度能量，λ 决定其权重。这个量鼓励模型保留容易被逐点误差压低的尖峰和局部梯度。",
          note: "图 1 另示真实场参与确定预测损失权重。算例按式（7）采用固定 λ，并用周期中心差分累加全场梯度平方。",
        }],
      },
    ],
    calculate,
  };
})();
