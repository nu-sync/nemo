export const title = "Nemo draft preview"

export function state(vars) {
  return {
    Session: vars.phase,
    "While speaking": vars.show ? "Live draft" : "Meter only",
    "Next position": vars.choice.edge,
    "Next shape": vars.choice.shape,
  }
}

export function step(action, from, to) {
  if (action === "Leave") {
    return to.phase === "Recovery" ? "Show hint" : "Cancel or finish"
  }
  return {
    FirstInput: "First input",
    ToggleDraft: "Change now",
    ChooseEdge: "Move",
    ChooseShape: "Reshape",
  }[action] || action
}
