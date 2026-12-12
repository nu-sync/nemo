export const title = "Nemo draft preview"

export function state(vars) {
  return {
    Session: vars.phase,
    "While speaking": vars.show ? "Live draft" : "Meter only",
    Position: vars.choice.edge,
    Color: vars.choice.color,
    Shape: vars.choice.shape,
    Waveform: vars.choice.wave,
  }
}

export function step(action, from, to) {
  if (action === "ChoosePreset") return null // one click can change three regions
  if (action === "Leave") {
    return to.phase === "Recovery" ? "Show hint" : "Cancel or finish"
  }
  return {
    FirstInput: "First input",
    ToggleDraft: "Change now",
    ChooseEdge: "Move",
    ChooseColor: "Recolor",
    ChooseShape: "Reshape",
    ChooseWave: "Switch trace",
  }[action] || action
}
