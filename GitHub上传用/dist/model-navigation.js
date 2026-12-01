(() => {
  "use strict";

  const navigation = document.querySelector(".model-nav");
  if (!navigation) return;
  const links = [...navigation.querySelectorAll("a[href]")];
  const menu = document.createElement("select");
  menu.className = "stage-select model-jump";
  menu.setAttribute("aria-label", "选择研究模型");
  for (const link of links) {
    const option = document.createElement("option");
    option.value = link.getAttribute("href");
    option.textContent = link.textContent.trim();
    option.selected = link.getAttribute("aria-current") === "page";
    menu.append(option);
  }
  menu.addEventListener("change", () => location.assign(menu.value));
  navigation.append(menu);
  navigation.classList.add("has-model-menu");
})();
