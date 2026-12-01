(() => {
  "use strict";

  const model = window.reviewModel;
  if (!model) return;

  const get = id => document.getElementById(id);
  const format = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 5 });
  const inputs = Object.fromEntries(model.controls.map(control => [control.key, control.value]));
  const select = get("model-step");

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function display(value, unit) {
    const text = typeof value === "number" ? format.format(value) : String(value ?? "—");
    return unit ? text + " " + unit : text;
  }

  function renderTable(table) {
    const container = get("result-table");
    const wide = table.columns.length > 4;
    const node = element("table", undefined, wide ? "wide-table" : "");
    const caption = element("caption", table.caption, "sr-only");
    node.append(caption);
    const headings = node.createTHead().insertRow();
    for (const column of table.columns) {
      const cell = element("th", column);
      cell.scope = "col";
      headings.append(cell);
    }
    const body = node.createTBody();
    for (const row of table.rows) {
      const rowElement = body.insertRow();
      row.forEach((value, index) => {
        const cell = element(index === 0 ? "th" : "td", display(value));
        if (index === 0) cell.scope = "row";
        rowElement.append(cell);
      });
    }
    if (wide) {
      container.tabIndex = 0;
      container.setAttribute("aria-label", table.caption);
    } else {
      container.removeAttribute("tabindex");
      container.removeAttribute("aria-label");
    }
    container.replaceChildren(node);
  }

  function renderEquations(step) {
    get("formula-reference").textContent = step.reference;
    const equations = step.equations.map(equation => {
      const entry = element("div", undefined, "equation");
      const body = element("div", undefined, "equation-body");
      const formula = element("div", undefined, "equation-math");
      formula.setAttribute("aria-label", equation.label);
      formula.tabIndex = 0;
      body.append(element("span", equation.label, "equation-label"), formula);
      entry.append(body);
      try {
        window.katex.render(equation.tex, formula, { output: "mathml", displayMode: true, strict: "ignore" });
      } catch {
        formula.append(element("code", equation.tex));
      }
      if (equation.paperNote) entry.append(element("p", equation.paperNote, "paper-note"));
      if (equation.note) entry.append(element("p", equation.note, "equation-note"));
      return entry;
    });
    get("equations").replaceChildren(...equations);
  }

  function renderStep() {
    const step = model.steps[select.selectedIndex];
    get("step-summary").textContent = step.summary;
    const result = model.calculate(inputs).steps[step.id];
    renderTable(result.table);
    const notes = get("step-metrics");
    const metrics = result.metrics.flatMap((metric, index) => {
      const item = element("span", metric.label + " ");
      item.append(element("strong", display(metric.value, metric.unit)));
      return index === 0 ? [item] : [document.createTextNode(" · "), item];
    });
    notes.replaceChildren(...metrics);
    notes.hidden = metrics.length === 0;
    renderEquations(step);
  }

  function applyHash() {
    const selected = model.steps.find(step => "#" + encodeURIComponent(step.id) === location.hash);
    select.value = (selected ?? model.steps[0]).id;
    renderStep();
  }

  model.steps.forEach((step, index) => {
    const option = element("option", (index + 1) + ". " + step.title);
    option.value = step.id;
    select.append(option);
  });
  applyHash();
  select.addEventListener("change", () => {
    if (location.protocol !== "file:") history.replaceState(null, "", "#" + encodeURIComponent(select.value));
    renderStep();
  });
  window.addEventListener("hashchange", applyHash);
})();
