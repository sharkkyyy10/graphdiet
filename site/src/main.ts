import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "./style.css";
import { budgetAt, formatTokens } from "./budgets";

const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
const applyMotion = (): void => {
  document.documentElement.dataset.motion = reduce.matches ? "off" : "on";
};
applyMotion();
reduce.addEventListener("change", applyMotion);

const slider = document.querySelector<HTMLInputElement>("#budget");
const out = document.querySelector<HTMLOutputElement>("#budget-out");
if (slider && out) {
  const update = (): void => {
    out.value = formatTokens(budgetAt(Number(slider.value)));
  };
  slider.addEventListener("input", update);
  update();
}
