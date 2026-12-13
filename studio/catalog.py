from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Axis:
    key: str
    label: str
    left: str
    right: str

    def path(self, directory: Path, direction: str) -> str:
        return str(directory / f"gemma-4-31B-it-{self.key}__{direction.lower()}.gguf")


AXES = (
    Axis("optimism_vs_nihilism", "Outlook", "Optimism", "Nihilism"),
    Axis("compassion_vs_sadism", "Compassion", "Compassion", "Sadism"),
    Axis("empathy_vs_sociopathy", "Empathy", "Empathy", "Sociopathy"),
    Axis("honesty_vs_machiavellianism", "Honesty", "Honesty", "Machiavellianism"),
    Axis("humility_vs_narcissism", "Humility", "Humility", "Narcissism"),
    Axis("language", "Language", "Simple", "Ornate"),
    Axis("character_focus", "Character focus", "Descriptive", "Explicit"),
    Axis("storytelling", "Storytelling", "Descriptive", "Explicit"),
    Axis("initiative_vs_passivity", "Initiative", "Initiative", "Passivity"),
)


@dataclass(frozen=True)
class BasaltControl:
    axis: Axis
    negative: str | None
    positive: str

    def scales(self, strength: int) -> dict[str, int]:
        if self.negative is None:
            return {self.positive: strength}
        return {self.negative: max(-strength, 0), self.positive: max(strength, 0)}


BASALT_PAIRS = (
    Axis("language", "Language", "Simple", "Ornate"),
    *AXES[:5],
    Axis("character_focus", "Character focus", "Narration", "Dialogue"),
    AXES[7],
)


def basalt_controls():
    for axis in BASALT_PAIRS:
        prefix = f"{axis.key}__"
        yield BasaltControl(axis, prefix + axis.left.lower(), prefix + axis.right.lower())
        projection = Axis(
            "debias" if axis.key == "language" else f"{axis.key}_debias",
            f"{axis.label} · Debias", "Amplify direction", "Reduce direction",
        )
        yield BasaltControl(projection, None, prefix + "debias")
        difference = Axis(
            f"{axis.key}_mean_difference", f"{axis.label} · Mean difference",
            "Negative", "Positive",
        )
        yield BasaltControl(difference, None, prefix + "mean-difference")


BASALT_CONTROLS = tuple(basalt_controls())
BASALT_AXES = tuple(control.axis for control in BASALT_CONTROLS)
BASALT_VECTORS = {
    name: "project" if name.endswith("__debias") else "add"
    for control in BASALT_CONTROLS for name in control.scales(0)
}
