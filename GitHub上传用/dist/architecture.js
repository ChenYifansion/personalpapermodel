(() => {
  "use strict";

  const figure = document.querySelector(".architecture");
  const diagram = window.reviewArchitecture;
  if (!figure || !diagram) return;

  const scroll = figure.querySelector(".architecture-scroll");
  const status = figure.querySelector(".architecture-status");
  const ns = "http://www.w3.org/2000/svg";
  const markerId = "architecture-arrowhead";
  const svg = (tag, attributes = {}, content) => {
    const element = document.createElementNS(ns, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (content !== undefined) element.textContent = content;
    return element;
  };

  const chart = svg("svg", {
    class: "architecture-map",
    viewBox: "0 0 720 " + diagram.height,
    width: 720,
    height: diagram.height,
    role: "img",
    "aria-labelledby": "architecture-name architecture-description",
  });
  chart.append(
    svg("title", { id: "architecture-name" }, diagram.name + " 模型结构"),
    svg("desc", { id: "architecture-description" }, diagram.description),
  );

  const definitions = svg("defs");
  const marker = svg("marker", {
    id: markerId, viewBox: "0 0 8 8", markerWidth: 7, markerHeight: 7,
    refX: 7.5, refY: 4, orient: "auto", markerUnits: "userSpaceOnUse",
  });
  marker.append(svg("path", { d: "M 0 0.5 L 8 4 L 0 7.5 Z", class: "arch-arrowhead" }));
  definitions.append(marker);
  chart.append(definitions);

  for (const route of diagram.paths) {
    const path = svg("path", { d: route.d, class: "arch-edge arch-" + (route.kind ?? "flow") });
    if (route.arrow !== false) path.setAttribute("marker-end", "url(#" + markerId + ")");
    chart.append(path);
  }
  for (const label of diagram.labels ?? []) {
    chart.append(svg("text", {
      x: label.x, y: label.y, "text-anchor": label.anchor ?? "middle", class: "arch-edge-label",
    }, label.text));
  }

  const groups = diagram.nodes.map(node => {
    const element = svg("g", {
      class: "arch-node arch-" + node.kind,
      "data-module-id": node.id,
    });
    element.append(svg("rect", {
      x: node.x, y: node.y, width: node.w, height: node.h, rx: 10, class: "arch-box",
    }));
    const center = node.y + node.h / 2;
    const x = node.x + node.w / 2;
    const twoLines = node.lines.length === 2;
    element.append(svg("text", {
      x, y: center - (twoLines ? 9 : 0), class: "arch-node-title",
    }, node.lines[0]));
    if (twoLines) {
      element.append(svg("text", { x, y: center + 11, class: "arch-node-note" }, node.lines[1]));
    }
    chart.append(element);
    return { node, element };
  });
  scroll.append(chart);
  figure.querySelector("figcaption").textContent = diagram.source;
  figure.hidden = false;

  function revealCurrent(current) {
    if (scroll.scrollWidth <= scroll.clientWidth) return;
    const viewport = scroll.getBoundingClientRect();
    const positions = current.map(({ element }) => element.getBoundingClientRect());
    const left = Math.min(...positions.map(box => box.left));
    const right = Math.max(...positions.map(box => box.right));
    if (left >= viewport.left + 8 && right <= viewport.right - 8) return;
    const center = right - left <= scroll.clientWidth - 16
      ? (left + right) / 2
      : (positions[0].left + positions[0].right) / 2;
    scroll.scrollLeft += center - (viewport.left + viewport.right) / 2;
  }

  function markStage(stage, reveal = true) {
    const current = groups.filter(({ node }) => node.stages.includes(stage));
    if (!current.length) return;
    figure.dataset.activeStage = stage;
    for (const { node, element } of groups) {
      element.classList.toggle("is-current", node.stages.includes(stage));
    }
    const names = new Set(current.map(({ node }) => node.lines[0]));
    status.textContent = "已框出 " + Array.from(names).join("、");
    if (reveal) revealCurrent(current);
  }

  const select = document.getElementById("model-step");
  if (select) {
    const sync = () => markStage(select.value);
    select.addEventListener("change", sync);
    window.addEventListener("hashchange", sync);
    sync();
  } else {
    const frame = document.getElementById("codex-visualization");
    markStage("0", false);
    window.addEventListener("message", event => {
      if (event.source !== frame.contentWindow || event.data?.type !== "review:tpatch-stage") return;
      if (typeof event.data.stage === "string") markStage(event.data.stage);
    });
  }
})();
